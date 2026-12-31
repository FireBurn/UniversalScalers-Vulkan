/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Unified Vulkan super-resolution upscaler context owning FSR 3.1.6,
 * FSR 4.1.2, XeSS 2.0.2 (DP4a U-Net & spatial), DLSS 4 (model K &
 * emulated backends), Qualcomm SGSR2, and NVIDIA Image Scaling v1.0.3.
 */

#include "usvk_upscaler.h"
#include "internal/usvk_vk.h"
#include "usvk_neural_render.h"
#include "internal/usvk_backend_common.h"
#include "internal/usvk_loader_folder.h"
#include "internal/usvk_dlss.h"
#include "internal/usvk_dlss4.h"
#include "internal/usvk_dlss45.h"
#include "internal/usvk_fsr3_bridge.h"
#include "internal/usvk_nis.h"
#include "internal/usvk_spatial.h"
#include "internal/usvk_asr.h"
#include "internal/usvk_sgsr2.h"
#include "internal/usvk_xess.h"
#include "internal/usvk_xess_recovered.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define USVK_FSR3_MAX_INFLIGHT_FRAMES 8u
#define USVK_FSR3_MAX_IMPORTS_PER_FRAME 7u

typedef struct Fsr3OwnedImage {
    VkImage image;
    VkDeviceMemory memory;
    VkFormat format;
    uint32_t width;
    uint32_t height;
    FfxVkFsr3_3_1_5Resource resource;
} Fsr3OwnedImage;

typedef struct Fsr3RetainedFrame {
    bool inUse;
    uint64_t frameIndex;
    uint32_t count;
    FfxVkFsr3_3_1_5Resource imports[USVK_FSR3_MAX_IMPORTS_PER_FRAME];
} Fsr3RetainedFrame;

typedef struct Fsr3BackendState {
    FfxVkFsr3_3_1_5UpscalerContext *ctx;
    FfxVkFsr3_3_1_5Bridge *bridge;
    VkDevice device;
    Fsr3OwnedImage dilatedDepth;
    Fsr3OwnedImage dilatedMotion;
    Fsr3OwnedImage prevNearestDepth;
    bool sharedLayoutsInitialized;
    Fsr3RetainedFrame retained[USVK_FSR3_MAX_INFLIGHT_FRAMES];
} Fsr3BackendState;

typedef struct XessBackendState {
    bool usingRecovered;
    FfxVkXeSSRecoveredContext *recovered;
    uint8_t *recoveredBlob;
    size_t recoveredBlobSize;
    FfxVkXeSSReplayExtent replayExtent;
    float prevJitterX;
    float prevJitterY;
    bool hasPrevJitter;
    FfxVkXessPipeline spatialPipeline;
} XessBackendState;

typedef struct DlssBackendState {
    bool initialized;
    FfxVkDlssPipeline pipeline;
    UsVkDlss4Context *native;
    UsVkDlss45Context *native45;
} DlssBackendState;

struct UsVkUpscalerContext {
    UsVkFunctions functions;
    UsVkUpscalerCreateInfo info;
    UsVkGpuCapabilities caps;
    UsVkInstalledAssets assets;
    UsVkScalerId activeScaler;
    UsVkScalerId dispatchBackend;
    UsVkFsr4Variant resolvedFsr4Variant;
    UsVkXessVariant resolvedXessVariant;
    UsVkDlssBackend resolvedDlssBackend;
    bool usedFallback;
    char reason[160];

    Fsr3BackendState fsr3;
    UsVkFsr4Context *fsr4;
    XessBackendState xess;
    DlssBackendState dlss;
    FfxVkSgsr2Context *sgsr2;
    FfxVkNisContext *nis;
    UsVkSpatialContext *spatial;
    UsVkAsrContext *asr;
    UsVkNrContext *nr;
    UsVkSettings settings;
};

static float halton_seq(int base, int index)
{
    float f = 1.0f;
    float r = 0.0f;
    int i = index;
    while (i > 0) {
        f /= (float)base;
        r += f * (float)(i % base);
        i /= base;
    }
    return r;
}

static FfxVkPortableDeviceInfo make_portable_device(const UsVkUpscalerCreateInfo *info)
{
    FfxVkPortableDeviceInfo d;
    memset(&d, 0, sizeof(d));
    d.structSize = sizeof(d);
    d.instance = info->instance;
    d.physicalDevice = info->physicalDevice;
    d.device = info->device;
    d.graphicsQueue = info->graphicsQueue;
    d.graphicsQueueFamilyIndex = info->queueFamilyIndex;
    d.getDeviceProcAddr = info->getDeviceProcAddr;
    return d;
}

static FfxVkPortableImage make_portable_image(
    const UsVkImage *img,
    bool isOutput,
    uint32_t fallbackW,
    uint32_t fallbackH)
{
    FfxVkPortableImage out;
    memset(&out, 0, sizeof(out));
    out.structSize = sizeof(out);
    if (!img)
        return out;
    out.image = img->image;
    out.view = img->view;
    out.layout = usvkImageLayoutToVkLayout(img->layout);
    out.format = img->vkFormat != VK_FORMAT_UNDEFINED
        ? img->vkFormat
        : usvkSurfaceFormatToVkFormat(img->format);
    out.extent.width = img->extent.width ? img->extent.width : fallbackW;
    out.extent.height = img->extent.height ? img->extent.height : fallbackH;
    out.usage = isOutput
        ? (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        : (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
    if (img->layout == USVK_IMAGE_LAYOUT_UNDEFINED) {
        out.state = FFX_VK_PORTABLE_RESOURCE_STATE_UNDEFINED;
    } else if (isOutput) {
        out.state = FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS;
    } else {
        out.state = FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ;
    }
    return out;
}

static UsVkResult create_fsr3_shared_image(
    VkPhysicalDevice phys,
    VkDevice dev,
    FfxVkFsr3_3_1_5Bridge *bridge,
    const FfxVkFsr3_3_1_5SharedResourceDescription *desc,
    Fsr3OwnedImage *out)
{
    if (!desc || desc->format == VK_FORMAT_UNDEFINED || !desc->width || !desc->height)
        return USVK_ERROR_INVALID_ARGUMENT;

    VkImageCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = desc->format;
    ci.extent.width = desc->width;
    ci.extent.height = desc->height;
    ci.extent.depth = 1u;
    ci.mipLevels = desc->mipCount ? desc->mipCount : 1u;
    ci.arrayLayers = 1u;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(dev, &ci, NULL, &out->image) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, out->image, &req);
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    UsVkMemorySelectionInput sel = {
        req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, VK_FALSE, NULL
    };
    uint32_t memIdx = usvkSelectMemoryTypeIndex(&memProps, &sel);
    if (memIdx == UINT32_MAX) {
        vkDestroyImage(dev, out->image, NULL);
        out->image = VK_NULL_HANDLE;
        return USVK_ERROR_OUT_OF_MEMORY;
    }

    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof(ai));
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memIdx;
    if (vkAllocateMemory(dev, &ai, NULL, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(dev, out->image, out->memory, 0) != VK_SUCCESS) {
        if (out->memory) vkFreeMemory(dev, out->memory, NULL);
        vkDestroyImage(dev, out->image, NULL);
        out->image = VK_NULL_HANDLE;
        out->memory = VK_NULL_HANDLE;
        return USVK_ERROR_OUT_OF_MEMORY;
    }

    out->format = desc->format;
    out->width = desc->width;
    out->height = desc->height;

    FfxVkFsr3_3_1_5ImportedImageDescription imp;
    memset(&imp, 0, sizeof(imp));
    imp.image = out->image;
    imp.format = out->format;
    imp.width = out->width;
    imp.height = out->height;
    imp.mipCount = ci.mipLevels;
    imp.arrayLayers = 1u;
    imp.layout = VK_IMAGE_LAYOUT_GENERAL;
    imp.state = FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS;
    imp.usage = ci.usage;
    out->resource = ffxVkFsr3_3_1_5BridgeImportImage(bridge, &imp);
    if (!out->resource.resource) {
        vkFreeMemory(dev, out->memory, NULL);
        vkDestroyImage(dev, out->image, NULL);
        out->image = VK_NULL_HANDLE;
        out->memory = VK_NULL_HANDLE;
        return USVK_ERROR_OUT_OF_MEMORY;
    }
    return USVK_OK;
}

static void destroy_fsr3_shared_image(VkDevice dev, FfxVkFsr3_3_1_5Bridge *bridge, Fsr3OwnedImage *img)
{
    if (!img)
        return;
    if (bridge && img->resource.resource)
        ffxVkFsr3_3_1_5BridgeReleaseImportedImage(bridge, img->resource);
    if (dev && img->image)
        vkDestroyImage(dev, img->image, NULL);
    if (dev && img->memory)
        vkFreeMemory(dev, img->memory, NULL);
    memset(img, 0, sizeof(*img));
}

static void release_fsr3_retained(Fsr3BackendState *fsr3, uint64_t upToFrame, bool releaseAll)
{
    for (uint32_t i = 0u; i < USVK_FSR3_MAX_INFLIGHT_FRAMES; ++i) {
        Fsr3RetainedFrame *slot = &fsr3->retained[i];
        if (!slot->inUse)
            continue;
        if (!releaseAll && slot->frameIndex > upToFrame)
            continue;
        for (uint32_t j = 0u; j < slot->count; ++j)
            ffxVkFsr3_3_1_5BridgeReleaseImportedImage(fsr3->bridge, slot->imports[j]);
        memset(slot, 0, sizeof(*slot));
    }
}

static void destroy_fsr3_backend(Fsr3BackendState *fsr3)
{
    if (!fsr3)
        return;
    if (fsr3->bridge)
        release_fsr3_retained(fsr3, UINT64_MAX, true);
    destroy_fsr3_shared_image(fsr3->device, fsr3->bridge, &fsr3->dilatedDepth);
    destroy_fsr3_shared_image(fsr3->device, fsr3->bridge, &fsr3->dilatedMotion);
    destroy_fsr3_shared_image(fsr3->device, fsr3->bridge, &fsr3->prevNearestDepth);
    if (fsr3->ctx)
        ffxVkFsr3_3_1_5UpscalerContextDestroy(fsr3->ctx);
    memset(fsr3, 0, sizeof(*fsr3));
}

static UsVkResult fsr3_result(FfxVkFsr3_3_1_5Result result)
{
    switch (result) {
    case FFX_VK_FSR3_3_1_5_OK: return USVK_OK;
    case FFX_VK_FSR3_3_1_5_ERROR_INVALID_ARGUMENT: return USVK_ERROR_INVALID_ARGUMENT;
    case FFX_VK_FSR3_3_1_5_ERROR_OUT_OF_MEMORY: return USVK_ERROR_OUT_OF_MEMORY;
    default: return USVK_ERROR_VULKAN;
    }
}

static UsVkResult init_fsr3_backend(const UsVkUpscalerCreateInfo *info, Fsr3BackendState *out, char *why, size_t whySize)
{
    memset(out, 0, sizeof(*out));
    out->device = info->device;

    FfxVkFsr3_3_1_5UpscalerCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.physicalDevice = info->physicalDevice;
    ci.device = info->device;
    ci.maxRenderWidth = info->maxRenderExtent.width;
    ci.maxRenderHeight = info->maxRenderExtent.height;
    ci.maxUpscaleWidth = info->maxOutputExtent.width;
    ci.maxUpscaleHeight = info->maxOutputExtent.height;
    ci.hdrColorInput = (info->flags & USVK_UPSCALER_FLAG_HDR_INPUT) ? VK_TRUE : VK_FALSE;
    ci.autoExposure = (info->flags & USVK_UPSCALER_FLAG_AUTO_EXPOSURE) ? VK_TRUE : VK_FALSE;
    ci.depthInverted = (info->flags & USVK_UPSCALER_FLAG_INVERTED_DEPTH) ? VK_TRUE : VK_FALSE;
    ci.depthInfinite = (info->flags & USVK_UPSCALER_FLAG_INFINITE_DEPTH) ? VK_TRUE : VK_FALSE;

    ci.errorText = why;
    ci.errorTextSize = (uint32_t)whySize;

    const UsVkResult created = fsr3_result(ffxVkFsr3_3_1_5UpscalerContextCreate(&ci, &out->ctx));
    if (created != USVK_OK)
        return created;

    out->bridge = ffxVkFsr3_3_1_5UpscalerContextGetBridge(out->ctx);
    FfxVkFsr3_3_1_5SharedResourceDescriptions shared;
    memset(&shared, 0, sizeof(shared));
    if (ffxVkFsr3_3_1_5UpscalerContextGetSharedResourceDescriptions(out->ctx, &shared) != FFX_VK_FSR3_3_1_5_OK) {
        destroy_fsr3_backend(out);
        return USVK_ERROR_VULKAN;
    }

    if (create_fsr3_shared_image(info->physicalDevice, info->device, out->bridge, &shared.dilatedDepth, &out->dilatedDepth) != USVK_OK ||
        create_fsr3_shared_image(info->physicalDevice, info->device, out->bridge, &shared.dilatedMotionVectors, &out->dilatedMotion) != USVK_OK ||
        create_fsr3_shared_image(info->physicalDevice, info->device, out->bridge, &shared.reconstructedPrevNearestDepth, &out->prevNearestDepth) != USVK_OK) {
        const char *reason = ffxVkFsr3_3_1_5BridgeGetError(out->bridge);
        snprintf(why, whySize, "FSR 3: %s", reason[0] ? reason : "could not allocate its images");
        destroy_fsr3_backend(out);
        return USVK_ERROR_OUT_OF_MEMORY;
    }

    return USVK_OK;
}

static FfxVkFsr3_3_1_5Resource import_fsr3_image(
    FfxVkFsr3_3_1_5Bridge *bridge,
    const UsVkImage *img,
    bool isOutput,
    uint32_t fallbackW,
    uint32_t fallbackH,
    Fsr3RetainedFrame *slot)
{
    FfxVkFsr3_3_1_5Resource empty = { NULL };
    if (!img || !img->image)
        return empty;

    VkFormat fmt = img->vkFormat != VK_FORMAT_UNDEFINED
        ? img->vkFormat : usvkSurfaceFormatToVkFormat(img->format);
    if (fmt == VK_FORMAT_UNDEFINED)
        fmt = isOutput ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;

    FfxVkFsr3_3_1_5ImportedImageDescription imp;
    memset(&imp, 0, sizeof(imp));
    imp.image = img->image;
    imp.format = fmt;
    imp.width = img->extent.width ? img->extent.width : fallbackW;
    imp.height = img->extent.height ? img->extent.height : fallbackH;
    imp.mipCount = img->mipLevels ? img->mipLevels : 1u;
    imp.arrayLayers = 1u;
    imp.layout = usvkImageLayoutToVkLayout(img->layout);
    imp.state = isOutput
        ? FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS
        : FFX_VK_FSR3_3_1_5_RESOURCE_STATE_COMPUTE_READ;
    imp.usage = isOutput
        ? (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        : VK_IMAGE_USAGE_SAMPLED_BIT;

    FfxVkFsr3_3_1_5Resource r = ffxVkFsr3_3_1_5BridgeImportImage(bridge, &imp);
    if (r.resource && slot && slot->count < USVK_FSR3_MAX_IMPORTS_PER_FRAME)
        slot->imports[slot->count++] = r;
    return r;
}

static UsVkResult dispatch_fsr3_backend(Fsr3BackendState *fsr3, const UsVkUpscalerCreateInfo *info,
    const UsVkUpscalerDispatchDesc *d, char *why, size_t whySize)
{
    ffxVkFsr3_3_1_5BridgeClearError(fsr3->bridge);
    if (!fsr3->sharedLayoutsInitialized) {
        VkImageMemoryBarrier b[3];
        const VkImage imgs[3] = { fsr3->dilatedDepth.image, fsr3->dilatedMotion.image, fsr3->prevNearestDepth.image };
        memset(b, 0, sizeof(b));
        for (int i = 0; i < 3; ++i) {
            b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b[i].image = imgs[i];
            b[i].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            b[i].subresourceRange.levelCount = 1u;
            b[i].subresourceRange.layerCount = 1u;
        }
        vkCmdPipelineBarrier(d->commandBuffer,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0u, 0u, NULL, 0u, NULL, 3u, b);
        fsr3->sharedLayoutsInitialized = true;
    }

    /* Find or reclaim oldest frame slot if ring fills without explicit RetireFrame. */
    Fsr3RetainedFrame *slot = NULL;
    for (uint32_t i = 0u; i < USVK_FSR3_MAX_INFLIGHT_FRAMES; ++i) {
        if (!fsr3->retained[i].inUse) {
            slot = &fsr3->retained[i];
            break;
        }
    }
    if (!slot) {
        uint64_t oldest = UINT64_MAX;
        uint32_t oldestIdx = 0u;
        for (uint32_t i = 0u; i < USVK_FSR3_MAX_INFLIGHT_FRAMES; ++i) {
            if (fsr3->retained[i].frameIndex < oldest) {
                oldest = fsr3->retained[i].frameIndex;
                oldestIdx = i;
            }
        }
        release_fsr3_retained(fsr3, oldest, false);
        slot = &fsr3->retained[oldestIdx];
    }
    memset(slot, 0, sizeof(*slot));
    slot->inUse = true;
    slot->frameIndex = d->frameIndex;

    const uint32_t rw = d->renderSize.width;
    const uint32_t rh = d->renderSize.height;
    const uint32_t dw = d->outputSize.width;
    const uint32_t dh = d->outputSize.height;

    FfxVkFsr3_3_1_5UpscalerDispatchInfo dsp;
    memset(&dsp, 0, sizeof(dsp));
    dsp.commandBuffer = d->commandBuffer;
    dsp.frameId = d->frameIndex;
    const struct { const char *name; const UsVkImage *image; FfxVkFsr3_3_1_5Resource *resource; bool output; } needed[4] = {
        { "color", &d->color, &dsp.color, false },
        { "depth", &d->depth, &dsp.depth, false },
        { "motion vectors", &d->motionVectors, &dsp.motionVectors, false },
        { "output", &d->output, &dsp.output, true }
    };
    for (uint32_t i = 0u; i < 4u; ++i) {
        *needed[i].resource = import_fsr3_image(fsr3->bridge, needed[i].image, needed[i].output,
            needed[i].output ? dw : rw, needed[i].output ? dh : rh, slot);
        if (!needed[i].resource->resource) {
            snprintf(why, whySize, "%s: %s", needed[i].name, ffxVkFsr3_3_1_5BridgeGetError(fsr3->bridge));
            return USVK_ERROR_INVALID_ARGUMENT;
        }
    }
    dsp.exposure = import_fsr3_image(fsr3->bridge, &d->exposure, false, 1u, 1u, slot);
    if (info->useReactiveMask)
        dsp.reactive = import_fsr3_image(fsr3->bridge, &d->reactiveMask, false, rw, rh, slot);
    dsp.transparencyAndComposition = import_fsr3_image(fsr3->bridge, &d->transparencyAndComposition, false, rw, rh, slot);
    dsp.dilatedDepth = fsr3->dilatedDepth.resource;
    dsp.dilatedMotionVectors = fsr3->dilatedMotion.resource;
    dsp.reconstructedPrevNearestDepth = fsr3->prevNearestDepth.resource;

    dsp.jitterOffsetX = d->jitterOffset.x;
    dsp.jitterOffsetY = d->jitterOffset.y;
    dsp.motionVectorScaleX = d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x : (float)rw;
    dsp.motionVectorScaleY = d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y : (float)rh;
    dsp.renderWidth = rw;
    dsp.renderHeight = rh;
    dsp.upscaleWidth = dw;
    dsp.upscaleHeight = dh;
    dsp.enableSharpening = ((info->flags & USVK_UPSCALER_FLAG_ENABLE_SHARPENING) != 0u && d->sharpness > 0.0f) ? VK_TRUE : VK_FALSE;
    dsp.sharpness = d->sharpness;
    dsp.frameTimeMilliseconds = d->frameTimeMilliseconds > 0.0f ? d->frameTimeMilliseconds : 16.667f;
    dsp.preExposure = d->preExposure > 0.0f ? d->preExposure : 1.0f;
    dsp.reset = d->reset ? VK_TRUE : VK_FALSE;
    dsp.cameraNear = d->cameraNear > 0.0f ? d->cameraNear : 0.1f;
    dsp.cameraFar = d->cameraFar > dsp.cameraNear ? d->cameraFar : 1000.0f;
    dsp.cameraVerticalFovRadians = d->cameraFovVerticalRadians > 0.0f ? d->cameraFovVerticalRadians : 1.0f;
    dsp.viewSpaceToMeters = d->viewSpaceToMeters > 0.0f ? d->viewSpaceToMeters : 1.0f;

    ffxVkFsr3_3_1_5BridgeClearError(fsr3->bridge);
    const UsVkResult result = fsr3_result(ffxVkFsr3_3_1_5UpscalerContextRecordDispatch(fsr3->ctx, &dsp));
    if (result != USVK_OK)
        snprintf(why, whySize, "%s", ffxVkFsr3_3_1_5BridgeGetError(fsr3->bridge));
    return result;
}

static void destroy_xess_backend(VkDevice dev, XessBackendState *xess, const UsVkAssetLoader *loader)
{
    if (!xess)
        return;
    if (xess->recovered)
        ffxVkXeSSRecoveredDestroy(xess->recovered);
    if (xess->recoveredBlob)
        usvkAssetLoaderFreeBinary(loader, xess->recoveredBlob);
    if (xess->spatialPipeline.pipeline)
        ffxVkXessDestroyPipeline(dev, &xess->spatialPipeline);
    memset(xess, 0, sizeof(*xess));
}

static UsVkResult init_xess_backend(
    UsVkUpscalerContext *ctx,
    UsVkXessVariant requestedVariant,
    const UsVkUpscalerCreateInfo *info)
{
    UsVkXessVariant resolved = requestedVariant;
    if (resolved == USVK_XESS_VARIANT_AUTO)
        resolved = usvkSelectBestXessVariant(&ctx->caps, info->assetLoader ? &ctx->assets : NULL);

    if (resolved == USVK_XESS_VARIANT_DP4A_UNET) {
        const char *why = NULL;
        if (!usvkCheckXessVariantSupport(&ctx->caps, info->assetLoader ? &ctx->assets : NULL,
                                         USVK_XESS_VARIANT_DP4A_UNET, &why)) {
            if (requestedVariant == USVK_XESS_VARIANT_DP4A_UNET) {
                snprintf(ctx->reason, sizeof(ctx->reason), "%s", why ? why : "XeSS DP4a unsupported");
                return ctx->caps.supportsXessDp4a ? USVK_ERROR_MISSING_ASSETS : USVK_ERROR_INCOMPATIBLE_DEVICE;
            }
            resolved = USVK_XESS_VARIANT_SPATIAL;
            ctx->usedFallback = true;
            snprintf(ctx->reason, sizeof(ctx->reason), "XeSS DP4a unavailable (%s); using spatial fallback",
                     why ? why : "unsupported");
        } else {
            FfxVkXeSSReplayExtent replayExtent;
            replayExtent.inputWidth = info->maxRenderExtent.width;
            replayExtent.inputHeight = info->maxRenderExtent.height;
            replayExtent.outputWidth = info->maxOutputExtent.width;
            replayExtent.outputHeight = info->maxOutputExtent.height;
            const bool supportedExtent = ffxVkXeSSReplayExtentSupported(&replayExtent) != 0;
            uint8_t *blob = NULL;
            size_t blobSize = 0u;
            FfxVkXeSSRecoveredModel model;
            if (!supportedExtent || !info->assetLoader ||
                !usvkAssetLoaderReadBinary(info->assetLoader, "xess/xess-quality-1.xessvk", &blob, &blobSize) ||
                ffxVkXeSSRecoveredModelFromBlob(blob, blobSize, &model, ctx->reason, sizeof(ctx->reason)) != VK_SUCCESS) {
                if (blob)
                    usvkAssetLoaderFreeBinary(info->assetLoader, blob);
                if (requestedVariant == USVK_XESS_VARIANT_DP4A_UNET) {
                    if (!supportedExtent)
                        snprintf(ctx->reason, sizeof(ctx->reason), "XeSS DP4a U-Net cannot run at this size");
                    return !info->assetLoader ? USVK_ERROR_MISSING_ASSETS : USVK_ERROR_UNSUPPORTED;
                }
                resolved = USVK_XESS_VARIANT_SPATIAL;
                ctx->usedFallback = true;
                snprintf(ctx->reason, sizeof(ctx->reason), "Using XeSS spatial prototype for current resolution/assets");
            } else {
                FfxVkXeSSRecoveredCreateInfo rci;
                memset(&rci, 0, sizeof(rci));
                rci.structSize = sizeof(rci);
                rci.abiVersion = FFX_VK_XESS_RECOVERED_ABI_VERSION;
                rci.physicalDevice = info->physicalDevice;
                rci.device = info->device;
                rci.extent = replayExtent;
                rci.frameSlots = info->frameSlots ? (info->frameSlots > USVK_MAX_FRAME_SLOTS ? USVK_MAX_FRAME_SLOTS : info->frameSlots) : 3u;
                rci.model = &model;
                if (ffxVkXeSSRecoveredCreate(&rci, &ctx->xess.recovered, ctx->reason, sizeof(ctx->reason)) == VK_SUCCESS) {
                    ctx->xess.usingRecovered = true;
                    ctx->xess.recoveredBlob = blob;
                    ctx->xess.recoveredBlobSize = blobSize;
                    ctx->xess.replayExtent = replayExtent;
                    ctx->resolvedXessVariant = USVK_XESS_VARIANT_DP4A_UNET;
                    if (!ctx->reason[0])
                        snprintf(ctx->reason, sizeof(ctx->reason), "XeSS 2.0.2 DP4a U-Net active");
                    return USVK_OK;
                }
                usvkAssetLoaderFreeBinary(info->assetLoader, blob);
                if (requestedVariant == USVK_XESS_VARIANT_DP4A_UNET)
                    return USVK_ERROR_VULKAN;
                resolved = USVK_XESS_VARIANT_SPATIAL;
                ctx->usedFallback = true;
            }
        }
    }

    if (ffxVkXessCreatePipeline(info->device, &ctx->xess.spatialPipeline) != FFX_VK_PORTABLE_OK)
        return USVK_ERROR_VULKAN;

    ctx->xess.usingRecovered = false;
    ctx->resolvedXessVariant = USVK_XESS_VARIANT_SPATIAL;
    if (!ctx->reason[0])
        snprintf(ctx->reason, sizeof(ctx->reason), "XeSS spatial reconstruction pipeline active");
    return USVK_OK;
}

static UsVkResult dispatch_xess_backend(UsVkUpscalerContext *ctx, const UsVkUpscalerDispatchDesc *d)
{
    if (ctx->xess.usingRecovered) {
        const uint32_t slot = d->frameSlot % ffxVkXeSSRecoveredFrameSlotCount(ctx->xess.recovered);
        const uint32_t bindW = d->renderSize.width, bindH = d->renderSize.height;
        char diag[256] = {0};
        if ((bindW != ctx->xess.replayExtent.inputWidth || bindH != ctx->xess.replayExtent.inputHeight) &&
            ffxVkXeSSRecoveredSetInputExtent(ctx->xess.recovered, (VkExtent2D){ bindW, bindH }, diag, sizeof(diag)) != VK_SUCCESS) {
            snprintf(ctx->reason, sizeof(ctx->reason), "%s", diag);
            return USVK_ERROR_VULKAN;
        }
        ctx->xess.replayExtent.inputWidth = bindW;
        ctx->xess.replayExtent.inputHeight = bindH;

        FfxVkXeSSRecoveredImages imgs;
        memset(&imgs, 0, sizeof(imgs));
        imgs.structSize = sizeof(imgs);
        imgs.color = (FfxVkXeSSRecoveredImage){
            d->color.image, d->color.view,
            {bindW, bindH},
            d->color.vkFormat != VK_FORMAT_UNDEFINED ? d->color.vkFormat : VK_FORMAT_R16G16B16A16_SFLOAT
        };
        imgs.motion = (FfxVkXeSSRecoveredImage){
            d->motionVectors.image, d->motionVectors.view,
            {bindW, bindH},
            d->motionVectors.vkFormat != VK_FORMAT_UNDEFINED ? d->motionVectors.vkFormat : VK_FORMAT_R16G16_SFLOAT
        };
        imgs.depth = (FfxVkXeSSRecoveredImage){
            d->depth.image, d->depth.view,
            {bindW, bindH},
            d->depth.vkFormat != VK_FORMAT_UNDEFINED ? d->depth.vkFormat : VK_FORMAT_R32_SFLOAT
        };
        imgs.output = (FfxVkXeSSRecoveredImage){
            d->output.image, d->output.view,
            {d->outputSize.width, d->outputSize.height},
            d->output.vkFormat != VK_FORMAT_UNDEFINED ? d->output.vkFormat : VK_FORMAT_R16G16B16A16_SFLOAT
        };

        FfxVkXeSSRecoveredConversion conv;
        memset(&conv, 0, sizeof(conv));
        conv.structSize = sizeof(conv);
        const float preExp = d->preExposure > 0.0f ? d->preExposure : 1.0f;
        conv.colorScale = 1.0f / preExp;
        conv.outputScale = preExp;
        conv.motionScaleX = d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x : (float)bindW;
        conv.motionScaleY = d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y : (float)bindH;

        if (d->reset) {
            ffxVkXeSSRecoveredDiscardHistory(ctx->xess.recovered);
            ctx->xess.hasPrevJitter = false;
        }
        if (ffxVkXeSSRecoveredBindConverted(ctx->xess.recovered, slot, &imgs, &conv, diag, sizeof(diag)) != VK_SUCCESS) {
            if (diag[0])
                snprintf(ctx->reason, sizeof(ctx->reason), "%s", diag);
            return USVK_ERROR_VULKAN;
        }

        FfxVkXeSSReplayFrame frame;
        memset(&frame, 0, sizeof(frame));
        frame.jitterX = d->jitterOffset.x;
        frame.jitterY = d->jitterOffset.y;
        frame.previousJitterX = ctx->xess.hasPrevJitter ? ctx->xess.prevJitterX : d->jitterOffset.x;
        frame.previousJitterY = ctx->xess.hasPrevJitter ? ctx->xess.prevJitterY : d->jitterOffset.y;
        frame.reset = d->reset ? 1u : 0u;
        ctx->xess.prevJitterX = d->jitterOffset.x;
        ctx->xess.prevJitterY = d->jitterOffset.y;
        ctx->xess.hasPrevJitter = true;

        if (ffxVkXeSSRecoveredRecord(ctx->xess.recovered, d->commandBuffer, &frame, slot, diag, sizeof(diag)) != VK_SUCCESS) {
            if (diag[0])
                snprintf(ctx->reason, sizeof(ctx->reason), "%s", diag);
            return USVK_ERROR_VULKAN;
        }
        return USVK_OK;
    }

    FfxVkXessDispatchInfo xDsp;
    memset(&xDsp, 0, sizeof(xDsp));
    xDsp.structSize = sizeof(xDsp);
    xDsp.contractVersion = FFX_VK_XESS_CONTRACT_VERSION;
    xDsp.commandBuffer = d->commandBuffer;
    xDsp.colorIn = make_portable_image(&d->color, false, d->renderSize.width, d->renderSize.height);
    xDsp.velocity = make_portable_image(&d->motionVectors, false, d->renderSize.width, d->renderSize.height);
    xDsp.depth = make_portable_image(&d->depth, false, d->renderSize.width, d->renderSize.height);
    xDsp.colorOut = make_portable_image(&d->output, true, d->outputSize.width, d->outputSize.height);
    xDsp.inputExtent = (VkExtent2D){d->renderSize.width, d->renderSize.height};
    xDsp.outputExtent = (VkExtent2D){d->outputSize.width, d->outputSize.height};
    xDsp.jitterOffsetX = d->jitterOffset.x;
    xDsp.jitterOffsetY = d->jitterOffset.y;
    xDsp.sharpness = d->sharpness;
    xDsp.resetHistory = d->reset;

    return ffxVkXessExecuteDispatch(d->commandBuffer, &ctx->xess.spatialPipeline, &xDsp) == FFX_VK_PORTABLE_OK
        ? USVK_OK : USVK_ERROR_VULKAN;
}

static UsVkResult init_fsr4_backend(UsVkUpscalerContext *ctx, const UsVkUpscalerCreateInfo *info)
{
    UsVkFsr4CreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.instance = info->instance;
    fci.physicalDevice = info->physicalDevice;
    fci.device = info->device;
    fci.variant = info->fsr4Variant;
    fci.quality = info->quality;
    fci.maxRenderSize = info->maxRenderExtent;
    fci.maxOutputSize = info->maxOutputExtent;
    fci.hdrInput = (info->flags & USVK_UPSCALER_FLAG_HDR_INPUT) != 0u;
    fci.depthInverted = (info->flags & USVK_UPSCALER_FLAG_INVERTED_DEPTH) != 0u;
    fci.depthInfinite = (info->flags & USVK_UPSCALER_FLAG_INFINITE_DEPTH) != 0u;
    fci.autoExposure = (info->flags & USVK_UPSCALER_FLAG_AUTO_EXPOSURE) != 0u;
    fci.enableSharpening = (info->flags & USVK_UPSCALER_FLAG_ENABLE_SHARPENING) != 0u;
    fci.assetLoader = info->assetLoader;

    if (fci.variant != USVK_FSR4_VARIANT_AUTO && info->scaler == USVK_SCALER_AUTO &&
        !usvkCheckFsr4VariantSupport(&ctx->caps, info->assetLoader ? &ctx->assets : NULL, fci.variant, NULL)) {
        fci.variant = USVK_FSR4_VARIANT_AUTO;
    }
    /* A driver may crash on shaders its card cannot run. */
    if (fci.variant != USVK_FSR4_VARIANT_AUTO) {
        const char *why = NULL;
        if (!usvkCheckFsr4VariantSupport(&ctx->caps, NULL, fci.variant, &why)) {
            snprintf(ctx->reason, sizeof(ctx->reason), "%s", why ? why : "This card cannot run that FSR 4 version");
            return USVK_ERROR_INCOMPATIBLE_DEVICE;
        }
    }

    if (fci.variant == USVK_FSR4_VARIANT_AUTO) {
        bool found = false;
        fci.variant = usvkSelectBestFsr4Variant(&ctx->caps, info->assetLoader ? &ctx->assets : NULL, &found);
        if (!found) {
            const char *why = NULL;
            usvkCheckFsr4VariantSupport(&ctx->caps, info->assetLoader ? &ctx->assets : NULL, USVK_FSR4_VARIANT_AUTO, &why);
            snprintf(ctx->reason, sizeof(ctx->reason), "%s", why ? why : "No compatible FSR 4.1.2 variant");
            return info->assetLoader && !ctx->assets.fsr4VariantMask ? USVK_ERROR_MISSING_ASSETS : USVK_ERROR_INCOMPATIBLE_DEVICE;
        }
    }

    UsVkResult r = usvkFsr4Create(&fci, &ctx->fsr4);
    if (r == USVK_OK) {
        ctx->resolvedFsr4Variant = fci.variant;
        snprintf(ctx->reason, sizeof(ctx->reason), "%s active", usvkFsr4GetVariantDisplayName(fci.variant));
    }
    return r;
}

bool usvkUpscalerGetExactRenderExtent(
    UsVkScalerId scaler,
    UsVkQualityPreset quality,
    float customScale,
    UsVkExtent2D outputExtent,
    UsVkExtent2D *outRenderExtent)
{
    if (!outRenderExtent || !outputExtent.width || !outputExtent.height)
        return false;

    if (scaler == USVK_SCALER_OFF || scaler == USVK_SCALER_DLSS5) {
        *outRenderExtent = outputExtent;
        return true;
    }

    if (scaler == USVK_SCALER_XESS && quality != USVK_QUALITY_CUSTOM) {
        FfxVkXeSSReplayExtent xe;
        if (ffxVkXeSSReplayExtentForOutputAndQuality(outputExtent.width, outputExtent.height, (int)quality, &xe)) {
            /* Even, like every other scaler: a host that rounds up by itself must report what it rendered. */
            outRenderExtent->width = (xe.inputWidth + 1u) & ~1u;
            outRenderExtent->height = (xe.inputHeight + 1u) & ~1u;
            return true;
        }
    }

    float factor = (quality == USVK_QUALITY_CUSTOM && customScale > 0.0f)
        ? customScale : usvkQualityPresetGetUpscaleFactor(quality);
    if (factor < 1.0f)
        factor = 1.0f;

    uint32_t rw = (uint32_t)ceilf((float)outputExtent.width / factor);
    uint32_t rh = (uint32_t)ceilf((float)outputExtent.height / factor);
    if (rw & 1u) rw += 1u;
    if (rh & 1u) rh += 1u;
    if (rw > outputExtent.width) rw = outputExtent.width;
    if (rh > outputExtent.height) rh = outputExtent.height;
    if (rw < 32u) rw = 32u;
    if (rh < 32u) rh = 32u;

    outRenderExtent->width = rw;
    outRenderExtent->height = rh;
    return true;
}

/* These work from one frame, so they take no jitter, depth or motion. */
static bool is_spatial(UsVkScalerId scaler)
{
    const UsVkScalerDescriptor *d = usvkScalerGetDescriptor(scaler);
    return d && d->family == USVK_FAMILY_SPATIAL;
}

int32_t usvkUpscalerGetJitterPhaseCount(
    UsVkScalerId scaler,
    uint32_t renderWidth,
    uint32_t outputWidth)
{
    if (!renderWidth || !outputWidth || scaler == USVK_SCALER_OFF || is_spatial(scaler))
        return 1;
    float ratio = (float)outputWidth / (float)renderWidth;
    int32_t count = (int32_t)ceilf(8.0f * ratio * ratio);
    if (count < 1) count = 1;
    if (count > 256) count = 256;
    return count;
}

UsVkResult usvkUpscalerGetJitterOffset(
    int32_t index,
    int32_t phaseCount,
    float *outX,
    float *outY)
{
    if (!outX || !outY || phaseCount <= 0)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (phaseCount == 1) {
        *outX = 0.0f;
        *outY = 0.0f;
        return USVK_OK;
    }
    int32_t mod = index % phaseCount;
    if (mod < 0)
        mod += phaseCount;
    const int seqIdx = mod + 1;
    *outX = halton_seq(2, seqIdx) - 0.5f;
    *outY = halton_seq(3, seqIdx) - 0.5f;
    return USVK_OK;
}

float usvkCalculateDrsScale(
    float currentFrameTimeMs,
    float targetFrameTimeMs,
    float currentScale,
    float minScale,
    float maxScale)
{
    if (targetFrameTimeMs <= 0.0f || currentFrameTimeMs <= 0.0f)
        return currentScale;
    if (minScale > maxScale) {
        float tmp = minScale;
        minScale = maxScale;
        maxScale = tmp;
    }
    const float error = 1.0f - (currentFrameTimeMs / targetFrameTimeMs);
    if (fabsf(error) < 0.02f) {
        if (currentScale < minScale) return minScale;
        if (currentScale > maxScale) return maxScale;
        return currentScale;
    }
    float step = error * 0.10f * currentScale;
    if (step < 0.0f)
        step *= 1.25f;
    float next = currentScale + step;
    if (next < minScale) next = minScale;
    if (next > maxScale) next = maxScale;
    return next;
}

/* Puts info->settings into the members that the backends read. */
static void take_settings(UsVkUpscalerContext *ctx, char *note, size_t noteSize)
{
    UsVkUpscalerCreateInfo *info = &ctx->info;
    note[0] = '\0';
    if (!info->settings) {
        usvkSettingsInit(&ctx->settings, usvkScalerGetKey(info->scaler));
        return;
    }
    ctx->settings = *info->settings;
    info->settings = NULL;
    info->scaler = ctx->settings.scaler;

    static const UsVkScalerOptionId kChecked[] = {
        USVK_OPTION_FSR4_VARIANT, USVK_OPTION_XESS_VARIANT, USVK_OPTION_DLSS_BACKEND,
        USVK_OPTION_DLSS5_MODEL, USVK_OPTION_DLSS5_TIER
    };
    for (size_t i = 0; i < sizeof(kChecked) / sizeof(kChecked[0]); ++i) {
        const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(kChecked[i]);
        float *value = &ctx->settings.values[kChecked[i]];
        UsVkChoiceAvailability avail[USVK_MAX_OPTIONS];
        const uint32_t count = usvkEvaluateOption(&ctx->caps, info->assetLoader ? &ctx->assets : NULL, kChecked[i],
            avail, USVK_MAX_OPTIONS);
        if (!usvkScalerHasOption(info->scaler, kChecked[i]) || *value == o->defaultValue)
            continue;
        for (uint32_t c = 0; c < count; ++c) {
            if (*value == (float)o->choices[c].value && !avail[c].available) {
                snprintf(note, noteSize, "not %s: %s", o->choices[c].label, avail[c].reason);
                *value = o->defaultValue;
                break;
            }
        }
    }
    info->quality = (UsVkQualityPreset)ctx->settings.values[USVK_OPTION_QUALITY];
    info->fsr4Variant = (UsVkFsr4Variant)ctx->settings.values[USVK_OPTION_FSR4_VARIANT];
    info->xessVariant = (UsVkXessVariant)ctx->settings.values[USVK_OPTION_XESS_VARIANT];
    info->dlssBackend = (UsVkDlssBackend)ctx->settings.values[USVK_OPTION_DLSS_BACKEND];
    info->dlssPreset = (UsVkDlssPreset)ctx->settings.values[USVK_OPTION_DLSS_PRESET];
    info->useReactiveMask = ctx->settings.values[USVK_OPTION_REACTIVE_MASK] != 0.0f;
}

static UsVkResult init_neural_backend(UsVkUpscalerContext *ctx, const UsVkUpscalerCreateInfo *info)
{
    const char *why = "";
    if (!usvkCheckScalerSupport(&ctx->caps, &ctx->assets, USVK_SCALER_DLSS5, &why)) {
        snprintf(ctx->reason, sizeof(ctx->reason), "%s", why);
        return ctx->caps.supportsDlssNrWave32 ? USVK_ERROR_MISSING_ASSETS : USVK_ERROR_INCOMPATIBLE_DEVICE;
    }
    char models[1024], shaders[1024], error[256] = "";
    const bool hasShaders = usvkLoaderGetFolder(info->assetLoader, "dlssnr_shaders", shaders, sizeof(shaders));
    if (!usvkLoaderGetFolder(info->assetLoader, "dlss_models", models, sizeof(models))) {
        snprintf(ctx->reason, sizeof(ctx->reason), "DLSS 5's weights must be in a folder, not inside a pack");
        return USVK_ERROR_MISSING_ASSETS;
    }

    UsVkNrCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.instance = info->instance;
    ci.physicalDevice = info->physicalDevice;
    ci.device = info->device;
    ci.queue = info->graphicsQueue;
    ci.queueFamilyIndex = info->queueFamilyIndex;
    ci.displayWidth = info->maxOutputExtent.width;
    ci.displayHeight = info->maxOutputExtent.height;
    ci.modelDir = models;
    ci.shaderDir = hasShaders ? shaders : NULL;
    ci.model = (UsVkNrModeId)ctx->settings.values[USVK_OPTION_DLSS5_MODEL];
    ci.modelScale = ctx->settings.values[USVK_OPTION_DLSS5_SCALE];
    ci.enableTemporal = ctx->settings.values[USVK_OPTION_DLSS5_TEMPORAL] != 0.0f;
    /* The device may have been created with less than the GPU can do. */
    ci.preferredTier = (UsVkNrTier)ctx->settings.values[USVK_OPTION_DLSS5_TIER];
    if (ci.preferredTier == USVK_NR_TIER_AUTO)
        ci.preferredTier = usvkSelectBestNrTier(&ctx->caps, &ctx->assets);
    ci.enableBufferDeviceAddress = ctx->caps.supportsBufferDeviceAddress;

    const UsVkResult r = usvkNrCreate(&ci, &ctx->nr, error, sizeof(error));
    if (r != USVK_OK) {
        snprintf(ctx->reason, sizeof(ctx->reason), "%s", error);
        return r;
    }
    uint32_t w = 0u, h = 0u;
    usvkNrGetModelExtent(ctx->nr, &w, &h);
    snprintf(ctx->reason, sizeof(ctx->reason), "DLSS 5 active: %s, %s network, %ux%u%s",
             usvkNrGetTierName(usvkNrGetActiveTier(ctx->nr)), ci.model == USVK_NR_SMALL_FP8 ? "small" : "full",
             w, h, ci.enableTemporal ? "" : ", single frames");
    return USVK_OK;
}

static UsVkResult dispatch_neural_backend(UsVkUpscalerContext *ctx, const UsVkUpscalerDispatchDesc *d)
{
    const UsVkSettings *s = d->settings ? d->settings : &ctx->settings;
    const UsVkImage *motion = &d->motionVectors;
    UsVkNrDispatchDesc nd;
    memset(&nd, 0, sizeof(nd));
    nd.commandBuffer = d->commandBuffer;
    nd.colorInput = d->color.image;
    nd.colorInputView = d->color.view;
    nd.inputLayout = usvkImageLayoutToVkLayout(d->color.layout);
    nd.colorOutput = d->output.image;
    nd.colorOutputView = d->output.view;
    nd.outputLayout = usvkImageLayoutToVkLayout(d->output.layout);
    nd.inputIsLinear = !(ctx->info.flags & USVK_UPSCALER_FLAG_ENCODED_COLOR);
    nd.whiteLevel = d->whiteLevel;
    nd.useTemporal = ctx->settings.values[USVK_OPTION_DLSS5_TEMPORAL] != 0.0f;
    if (nd.useTemporal) {
        nd.motionImage = motion->image;
        nd.motionFormat = motion->vkFormat != VK_FORMAT_UNDEFINED ? motion->vkFormat : usvkSurfaceFormatToVkFormat(motion->format);
        nd.motionLayout = usvkImageLayoutToVkLayout(motion->layout);
        nd.motionWidth = d->renderSize.width;
        nd.motionHeight = d->renderSize.height;
        nd.motionTextureWidth = motion->extent.width;
        nd.motionTextureHeight = motion->extent.height;
        /* Here in screen widths and heights, not pixels. */
        nd.motionScaleX = d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x / (float)d->renderSize.width : 1.0f;
        nd.motionScaleY = d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y / (float)d->renderSize.height : 1.0f;
    }
    nd.intensity = s->values[USVK_OPTION_DLSS5_INTENSITY];
    nd.style = (UsVkNrStyle)s->values[USVK_OPTION_DLSS5_STYLE];
    nd.reset = d->reset;
    return usvkNrDispatch(ctx->nr, &nd);
}

static uint32_t get_traits(const UsVkUpscalerContext *ctx)
{
    if (ctx->nr)
        return ctx->settings.values[USVK_OPTION_DLSS5_TEMPORAL] != 0.0f ? USVK_TRAIT_MOTION_VECTORS : 0u;
    if (is_spatial(ctx->dispatchBackend))
        return 0u;
    uint32_t traits = USVK_TRAIT_MOTION_VECTORS;
    if (!ctx->dlss.initialized)
        traits |= USVK_TRAIT_JITTER;
    if (ctx->dispatchBackend == USVK_SCALER_FSR4)
        traits |= USVK_TRAIT_VIEW_DEPTH |
            (ctx->info.quality == USVK_QUALITY_CUSTOM ? USVK_TRAIT_KEEPS_HISTORY_ON_RESIZE : 0u);
    else
        traits |= USVK_TRAIT_DEVICE_DEPTH;
    if (ctx->info.useReactiveMask && (ctx->dispatchBackend == USVK_SCALER_FSR3 ||
        ctx->dispatchBackend == USVK_SCALER_FSR4 || ctx->dispatchBackend == USVK_SCALER_ASR))
        traits |= USVK_TRAIT_REACTIVE_MASKS;
    return traits;
}

/* The functions that the context was made with. */
const UsVkFunctions *usvkUpscalerGetFunctions(const UsVkUpscalerContext *context)
{
    return context ? &context->functions : NULL;
}

UsVkResult usvkUpscalerCreate(
    const UsVkUpscalerCreateInfo *info,
    UsVkUpscalerContext **outContext)
{
    if (outContext)
        *outContext = NULL;
    if (info && info->errorText && info->errorTextSize)
        info->errorText[0] = '\0';
    if (!info || !outContext || !info->physicalDevice || !info->device ||
        !info->maxRenderExtent.width || !info->maxRenderExtent.height ||
        !info->maxOutputExtent.width || !info->maxOutputExtent.height)
        return USVK_ERROR_INVALID_ARGUMENT;
    const UsVkScalerId requested = info->settings ? info->settings->scaler : info->scaler;
    if (requested == USVK_SCALER_OFF || (int)requested >= USVK_SCALER_COUNT)
        return USVK_ERROR_INVALID_ARGUMENT;

    UsVkUpscalerContext *ctx = (UsVkUpscalerContext *)calloc(1, sizeof(*ctx));
    if (!ctx)
        return USVK_ERROR_OUT_OF_MEMORY;
    ctx->functions = *usvkVk;
    ctx->info = *info;

    if (info->capabilities) {
        ctx->caps = *info->capabilities;
    } else if (!usvkQueryDeviceCapabilities(info->physicalDevice, &ctx->caps)) {
        free(ctx);
        return USVK_ERROR_VULKAN;
    }
    if (info->assetLoader)
        usvkProbeInstalledAssets(info->assetLoader, &ctx->assets);
    char note[160];
    take_settings(ctx, note, sizeof(note));
    info = &ctx->info;

    UsVkScalerId target = info->scaler;
    if (target == USVK_SCALER_AUTO) {
        target = usvkResolveAutoScaler(&ctx->caps, info->assetLoader ? &ctx->assets : NULL);
    }

    UsVkResult r = USVK_ERROR_UNSUPPORTED;
    ctx->activeScaler = target;
    ctx->dispatchBackend = target;

    switch (target) {
    case USVK_SCALER_FSR3:
        r = init_fsr3_backend(info, &ctx->fsr3, ctx->reason, sizeof(ctx->reason));
        if (r == USVK_OK && !ctx->reason[0])
            snprintf(ctx->reason, sizeof(ctx->reason), "AMD FSR 3.1.6 native Vulkan active");
        break;
    case USVK_SCALER_FSR4:
        r = init_fsr4_backend(ctx, info);
        if (r != USVK_OK && info->scaler == USVK_SCALER_AUTO) {
            r = init_fsr3_backend(info, &ctx->fsr3, ctx->reason, sizeof(ctx->reason));
            if (r == USVK_OK) {
                ctx->activeScaler = USVK_SCALER_FSR3;
                ctx->dispatchBackend = USVK_SCALER_FSR3;
                ctx->usedFallback = true;
                snprintf(ctx->reason, sizeof(ctx->reason), "FSR 4 unavailable; Auto selected FSR 3.1.6");
            }
        }
        break;
    case USVK_SCALER_XESS:
        r = init_xess_backend(ctx, (info->scaler == USVK_SCALER_AUTO) ? USVK_XESS_VARIANT_AUTO : info->xessVariant, info);
        break;
    case USVK_SCALER_DLSS: {
        UsVkDlssBackend backend = info->dlssBackend;
        if (backend == USVK_DLSS_BACKEND_AUTO)
            backend = usvkSelectBestDlssBackend(&ctx->caps, info->assetLoader ? &ctx->assets : NULL);
        ctx->resolvedDlssBackend = backend;
        if (backend == USVK_DLSS_BACKEND_FSR4_EMULATED) {
            r = init_fsr4_backend(ctx, info);
            if (r == USVK_OK) {
                ctx->dispatchBackend = USVK_SCALER_FSR4;
                snprintf(ctx->reason, sizeof(ctx->reason), "DLSS via FSR 4.1.2 emulation");
                break;
            }
            if (info->dlssBackend != USVK_DLSS_BACKEND_AUTO)
                break;
            backend = USVK_DLSS_BACKEND_SWIN_DFN;
            ctx->resolvedDlssBackend = backend;
            ctx->usedFallback = true;
        }
        if (backend == USVK_DLSS_BACKEND_XESS_EMULATED) {
            r = init_xess_backend(ctx, USVK_XESS_VARIANT_DP4A_UNET, info);
            if (r == USVK_OK) {
                ctx->dispatchBackend = USVK_SCALER_XESS;
                snprintf(ctx->reason, sizeof(ctx->reason), "DLSS via XeSS DP4a emulation");
                break;
            }
            if (info->dlssBackend != USVK_DLSS_BACKEND_AUTO)
                break;
            backend = USVK_DLSS_BACKEND_SWIN_DFN;
            ctx->resolvedDlssBackend = backend;
            ctx->usedFallback = true;
        }
        if (backend == USVK_DLSS_BACKEND_FSR3_EMULATED) {
            r = init_fsr3_backend(info, &ctx->fsr3, ctx->reason, sizeof(ctx->reason));
            if (r == USVK_OK) {
                ctx->dispatchBackend = USVK_SCALER_FSR3;
                snprintf(ctx->reason, sizeof(ctx->reason), "DLSS via FSR 3.1.6 emulation");
            }
            break;
        }
        if (backend == USVK_DLSS_BACKEND_DLSS4_K) {
            r = usvkDlss4Create(info, &ctx->caps, &ctx->dlss.native, ctx->reason, sizeof(ctx->reason));
            if (r == USVK_OK) {
                ctx->dispatchBackend = USVK_SCALER_DLSS;
                break;
            }
            if (info->dlssBackend == USVK_DLSS_BACKEND_DLSS4_K)
                break;
            ctx->resolvedDlssBackend = USVK_DLSS_BACKEND_SWIN_DFN;
            ctx->usedFallback = true;
        }
        if (backend == USVK_DLSS_BACKEND_DLSS45_M || backend == USVK_DLSS_BACKEND_DLSS45_L) {
            r = usvkDlss45Create(info, &ctx->caps,
                backend == USVK_DLSS_BACKEND_DLSS45_M ? USVK_DLSS45_M : USVK_DLSS45_L,
                &ctx->dlss.native45, ctx->reason, sizeof(ctx->reason));
            if (r == USVK_OK) {
                ctx->dispatchBackend = USVK_SCALER_DLSS;
                break;
            }
            if (info->dlssBackend != USVK_DLSS_BACKEND_AUTO)
                break;
            ctx->resolvedDlssBackend = USVK_DLSS_BACKEND_SWIN_DFN;
            ctx->usedFallback = true;
        }
        if (ffxVkDlssCreatePipeline(info->device, &ctx->dlss.pipeline) != FFX_VK_PORTABLE_OK) {
            r = USVK_ERROR_VULKAN;
            break;
        }
        ctx->dlss.initialized = true;
        snprintf(ctx->reason, sizeof(ctx->reason), "Approximate reconstruction active (not NVIDIA's network)");
        ctx->dispatchBackend = USVK_SCALER_DLSS;
        r = USVK_OK;
        break;
    }
    case USVK_SCALER_DLSS5:
        r = init_neural_backend(ctx, info);
        break;
    case USVK_SCALER_SGSR2: {
        FfxVkSgsr2CreateInfo sci;
        memset(&sci, 0, sizeof(sci));
        sci.structSize = sizeof(sci);
        sci.deviceInfo = make_portable_device(info);
        sci.maxRenderSize = (FfxVkPortableExtent2D){info->maxRenderExtent.width, info->maxRenderExtent.height};
        sci.maxDisplaySize = (FfxVkPortableExtent2D){info->maxOutputExtent.width, info->maxOutputExtent.height};
        sci.depthInverted = (info->flags & USVK_UPSCALER_FLAG_INVERTED_DEPTH) ? VK_TRUE : VK_FALSE;
        if (ffxVkSgsr2Create(&sci, &ctx->sgsr2) == FFX_VK_PORTABLE_OK) {
            snprintf(ctx->reason, sizeof(ctx->reason), "Qualcomm SGSR 2 temporal compute active");
            r = USVK_OK;
        } else {
            r = USVK_ERROR_VULKAN;
        }
        break;
    }
    case USVK_SCALER_NIS: {
        FfxVkNisCreateInfo nci;
        memset(&nci, 0, sizeof(nci));
        nci.structSize = sizeof(nci);
        nci.deviceInfo = make_portable_device(info);
        nci.maxRenderSize = (FfxVkPortableExtent2D){info->maxRenderExtent.width, info->maxRenderExtent.height};
        nci.maxDisplaySize = (FfxVkPortableExtent2D){info->maxOutputExtent.width, info->maxOutputExtent.height};
        nci.hdrLinear = (info->flags & USVK_UPSCALER_FLAG_HDR_INPUT) ? VK_TRUE : VK_FALSE;
        if (ffxVkNisCreate(&nci, &ctx->nis) == FFX_VK_PORTABLE_OK) {
            snprintf(ctx->reason, sizeof(ctx->reason), "NVIDIA Image Scaling v1.0.3 spatial compute active");
            r = USVK_OK;
        } else {
            r = USVK_ERROR_VULKAN;
        }
        break;
    }
    case USVK_SCALER_FSR1:
    case USVK_SCALER_SGSR1:
        r = usvkSpatialCreate(info, &ctx->spatial);
        if (r == USVK_OK)
            snprintf(ctx->reason, sizeof(ctx->reason), "%s",
                     info->scaler == USVK_SCALER_FSR1 ? "AMD FSR 1 active" : "Qualcomm SGSR 1 active");
        break;
    case USVK_SCALER_ASR:
        r = usvkAsrCreate(info, &ctx->asr);
        if (r == USVK_OK)
            snprintf(ctx->reason, sizeof(ctx->reason), "Arm ASR active");
        break;
    default:
        r = USVK_ERROR_INVALID_ARGUMENT;
        break;
    }

    if (r != USVK_OK) {
        if (info->errorText && info->errorTextSize) {
            const char *why = "";
            if (!ctx->reason[0] && usvkCheckScalerSupport(&ctx->caps, info->assetLoader ? &ctx->assets : NULL, target, &why))
                why = "it could not be set up";
            snprintf(info->errorText, info->errorTextSize, "%s (%s)", ctx->reason[0] ? ctx->reason : why, usvkResultToString(r));
        }
        usvkUpscalerDestroy(ctx);
        return r;
    }
    if (note[0]) {
        const size_t used = strlen(ctx->reason);
        snprintf(ctx->reason + used, sizeof(ctx->reason) - used, "; %s", note);
    }
    *outContext = ctx;
    return USVK_OK;
}

static const char *missing_input(const UsVkUpscalerContext *ctx, const UsVkUpscalerDispatchDesc *d)
{
    const uint32_t traits = get_traits(ctx);
    if (!d->commandBuffer)
        return "there is no command buffer";
    if (!d->renderSize.width || !d->renderSize.height || !d->outputSize.width || !d->outputSize.height)
        return "renderSize or outputSize is zero";
    if (!d->color.image || !d->color.view)
        return "there is no color image or view";
    if (!d->output.image || !d->output.view)
        return "there is no output image or view";
    if ((traits & (USVK_TRAIT_DEVICE_DEPTH | USVK_TRAIT_VIEW_DEPTH)) && (!d->depth.image || !d->depth.view))
        return "this scaler needs a depth image and view";
    if ((traits & USVK_TRAIT_MOTION_VECTORS) && (!d->motionVectors.image || !d->motionVectors.view))
        return "this scaler needs a motion vector image and view";
    return NULL;
}

static UsVkResult dispatch_upscaler(UsVkUpscalerContext *ctx, const UsVkUpscalerDispatchDesc *d, char *why, size_t whySize)
{
    const char *missing = missing_input(ctx, d);
    if (missing) {
        snprintf(why, whySize, "%s", missing);
        return USVK_ERROR_INVALID_ARGUMENT;
    }

    UsVkUpscalerDispatchDesc withSettings;
    if (d->settings) {
        withSettings = *d;
        withSettings.sharpness = d->settings->values[USVK_OPTION_SHARPNESS];
        d = &withSettings;
    }

    const float preExp = d->preExposure > 0.0f ? d->preExposure : 1.0f;
    const float nearZ = d->cameraNear > 0.0f ? d->cameraNear : 0.1f;
    const float farZ = d->cameraFar > nearZ ? d->cameraFar : 1000.0f;
    const float fovY = d->cameraFovVerticalRadians > 0.0f ? d->cameraFovVerticalRadians : 1.0f;
    const FfxVkPortableFloat2 mvScale = {
        d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x : (float)d->renderSize.width,
        d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y : (float)d->renderSize.height
    };

    switch (ctx->dispatchBackend) {
    case USVK_SCALER_FSR3:
        return dispatch_fsr3_backend(&ctx->fsr3, &ctx->info, d, why, whySize);
    case USVK_SCALER_FSR4: {
        UsVkFsr4DispatchDesc fd;
        memset(&fd, 0, sizeof(fd));
        fd.commandBuffer = d->commandBuffer;
        fd.color = d->color;
        fd.depth = d->depth;
        fd.motionVectors = d->motionVectors;
        fd.reactiveMask = d->reactiveMask;
        fd.transparencyAndComposition = d->transparencyAndComposition;
        fd.exposure = d->exposure;
        fd.output = d->output;
        fd.renderSize = d->renderSize;
        fd.outputSize = d->outputSize;
        fd.jitterOffset = d->jitterOffset;
        fd.motionVectorScale = d->motionVectorScale;
        fd.cameraNear = nearZ;
        fd.cameraFar = farZ;
        fd.cameraFovVerticalRadians = fovY;
        fd.viewSpaceToMeters = d->viewSpaceToMeters > 0.0f ? d->viewSpaceToMeters : 1.0f;
        fd.frameTimeMilliseconds = d->frameTimeMilliseconds > 0.0f ? d->frameTimeMilliseconds : 16.667f;
        fd.preExposure = preExp;
        fd.sharpness = d->sharpness;
        fd.reset = d->reset;
        fd.frameIndex = d->frameIndex;
        return usvkFsr4Dispatch(ctx->fsr4, &fd);
    }
    case USVK_SCALER_XESS:
        return dispatch_xess_backend(ctx, d);
    case USVK_SCALER_DLSS: {
        if (ctx->dlss.native)
            return usvkDlss4Dispatch(ctx->dlss.native, d);
        if (ctx->dlss.native45)
            return usvkDlss45Dispatch(ctx->dlss.native45, d);
        FfxVkDlssPreset preset = FFX_VK_DLSS_PRESET_PERFORMANCE;
        switch (ctx->info.quality) {
        case USVK_QUALITY_NATIVE_AA:         preset = FFX_VK_DLSS_PRESET_DLAA; break;
        case USVK_QUALITY_QUALITY:           preset = FFX_VK_DLSS_PRESET_QUALITY; break;
        case USVK_QUALITY_BALANCED:          preset = FFX_VK_DLSS_PRESET_BALANCED; break;
        case USVK_QUALITY_ULTRA_PERFORMANCE: preset = FFX_VK_DLSS_PRESET_ULTRA_PERFORMANCE; break;
        default:                             preset = FFX_VK_DLSS_PRESET_PERFORMANCE; break;
        }
        FfxVkDlssModel model = FFX_VK_DLSS_MODEL_4_SWIN_K;
        if (ctx->info.dlssPreset == USVK_DLSS_PRESET_CNN_BALANCED)
            model = FFX_VK_DLSS_MODEL_3_CNN_E;
        else if (ctx->info.dlssPreset == USVK_DLSS_PRESET_TRANSFORMER_SHARP)
            model = FFX_VK_DLSS_MODEL_4_5_TRANSFORMER_M;
        ffxVkDlssPipelineSetActiveModel(&ctx->dlss.pipeline, model);

        FfxVkDlssDispatchInfo dd;
        memset(&dd, 0, sizeof(dd));
        dd.structSize = sizeof(dd);
        dd.contractVersion = FFX_VK_DLSS_CONTRACT_VERSION;
        dd.renderSize = (FfxVkPortableExtent2D){d->renderSize.width, d->renderSize.height};
        dd.color = make_portable_image(&d->color, false, d->renderSize.width, d->renderSize.height);
        dd.depth = make_portable_image(&d->depth, false, d->renderSize.width, d->renderSize.height);
        dd.motionVectors = make_portable_image(&d->motionVectors, false, d->renderSize.width, d->renderSize.height);
        dd.output = make_portable_image(&d->output, true, d->outputSize.width, d->outputSize.height);
        dd.jitterOffset = (FfxVkPortableFloat2){d->jitterOffset.x, d->jitterOffset.y};
        dd.motionVectorScale = mvScale;
        dd.verticalFov = fovY;
        dd.nearZ = nearZ;
        dd.farZ = farZ;
        dd.preExposure = 1.0f; /* it blends neighbours, so any scale of the color is right as it is */
        dd.frameReset = d->reset ? VK_TRUE : VK_FALSE;
        (void)preset;
        return ffxVkDlssExecuteDispatch(d->commandBuffer, &ctx->dlss.pipeline, &dd) == FFX_VK_PORTABLE_OK
            ? USVK_OK : USVK_ERROR_VULKAN;
    }
    case USVK_SCALER_DLSS5:
        return dispatch_neural_backend(ctx, d);
    case USVK_SCALER_SGSR2: {
        FfxVkSgsr2DispatchInfo sd;
        memset(&sd, 0, sizeof(sd));
        sd.structSize = sizeof(sd);
        sd.commandBuffer = d->commandBuffer;
        sd.color = make_portable_image(&d->color, false, d->renderSize.width, d->renderSize.height);
        sd.depth = make_portable_image(&d->depth, false, d->renderSize.width, d->renderSize.height);
        sd.motionVectors = make_portable_image(&d->motionVectors, false, d->renderSize.width, d->renderSize.height);
        sd.output = make_portable_image(&d->output, true, d->outputSize.width, d->outputSize.height);
        sd.renderSize = (FfxVkPortableExtent2D){d->renderSize.width, d->renderSize.height};
        sd.displaySize = (FfxVkPortableExtent2D){d->outputSize.width, d->outputSize.height};
        sd.jitterOffset = (FfxVkPortableFloat2){d->jitterOffset.x, d->jitterOffset.y};
        sd.motionVectorScale = mvScale;
        sd.preExposure = preExp;
        sd.cameraNear = nearZ;
        sd.cameraFar = farZ;
        sd.cameraFovHorizontalRadians = 2.0f * atanf(tanf(0.5f * fovY) *
            (float)d->renderSize.width / (float)d->renderSize.height);
        sd.reset = d->reset ? VK_TRUE : VK_FALSE;
        /* sameCameraFrame stays off: with it a still picture comes out softer, not sharper. */
        return ffxVkSgsr2Dispatch(ctx->sgsr2, &sd) == FFX_VK_PORTABLE_OK
            ? USVK_OK : USVK_ERROR_VULKAN;
    }
    case USVK_SCALER_NIS: {
        FfxVkNisDispatchInfo nd;
        memset(&nd, 0, sizeof(nd));
        nd.structSize = sizeof(nd);
        nd.commandBuffer = d->commandBuffer;
        nd.color = make_portable_image(&d->color, false, d->renderSize.width, d->renderSize.height);
        nd.output = make_portable_image(&d->output, true, d->outputSize.width, d->outputSize.height);
        nd.renderSize = (FfxVkPortableExtent2D){d->renderSize.width, d->renderSize.height};
        nd.displaySize = (FfxVkPortableExtent2D){d->outputSize.width, d->outputSize.height};
        nd.sharpness = d->sharpness;
        nd.preExposure = preExp;
        return ffxVkNisDispatch(ctx->nis, &nd) == FFX_VK_PORTABLE_OK
            ? USVK_OK : USVK_ERROR_VULKAN;
    }
    case USVK_SCALER_FSR1:
    case USVK_SCALER_SGSR1:
        return usvkSpatialDispatch(ctx->spatial, d);
    case USVK_SCALER_ASR:
        return usvkAsrDispatch(ctx->asr, d);
    default:
        return USVK_ERROR_UNSUPPORTED;
    }
}

UsVkResult usvkUpscalerDispatch(
    UsVkUpscalerContext *ctx,
    const UsVkUpscalerDispatchDesc *d)
{
    char why[160] = "";
    if (!d)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (!ctx)
        snprintf(why, sizeof(why), "there is no upscaler");
    const UsVkResult result = ctx ? dispatch_upscaler(ctx, d, why, sizeof(why)) : USVK_ERROR_INVALID_ARGUMENT;
    if (d->errorText && d->errorTextSize) {
        if (result == USVK_OK)
            d->errorText[0] = '\0';
        else
            snprintf(d->errorText, d->errorTextSize, "%s (%s)", why[0] ? why : "the scaler could not record its work",
                     usvkResultToString(result));
    }
    return result;
}

UsVkResult usvkUpscalerRetireFrame(
    UsVkUpscalerContext *ctx,
    uint64_t completedFrameIndex)
{
    if (!ctx)
        return USVK_ERROR_INVALID_ARGUMENT;

    if (ctx->dispatchBackend == USVK_SCALER_FSR3 && ctx->fsr3.ctx) {
        release_fsr3_retained(&ctx->fsr3, completedFrameIndex, false);
        ffxVkFsr3_3_1_5UpscalerContextRetireFrame(ctx->fsr3.ctx, completedFrameIndex);
        return USVK_OK;
    }
    if (ctx->dispatchBackend == USVK_SCALER_FSR4 && ctx->fsr4)
        return usvkFsr4RetireFrame(ctx->fsr4, completedFrameIndex);
    return USVK_OK;
}

UsVkResult usvkUpscalerGetStatus(
    const UsVkUpscalerContext *ctx,
    UsVkUpscalerStatus *outStatus)
{
    if (!ctx || !outStatus)
        return USVK_ERROR_INVALID_ARGUMENT;

    memset(outStatus, 0, sizeof(*outStatus));
    outStatus->requestedScaler = ctx->info.scaler;
    outStatus->activeScaler = ctx->activeScaler;
    outStatus->resolvedFsr4Variant = ctx->resolvedFsr4Variant;
    outStatus->resolvedXessVariant = ctx->resolvedXessVariant;
    outStatus->resolvedDlssBackend = ctx->resolvedDlssBackend;
    outStatus->ready = true;
    outStatus->usedFallback = ctx->usedFallback;
    outStatus->traits = get_traits(ctx);
    snprintf(outStatus->reason, sizeof(outStatus->reason), "%s", ctx->reason);
    return USVK_OK;
}

UsVkResult usvkUpscalerGetMemoryUsage(
    const UsVkUpscalerContext *ctx,
    uint64_t *outDeviceBytes,
    uint64_t *outHostBytes)
{
    if (outDeviceBytes) *outDeviceBytes = 0u;
    if (outHostBytes) *outHostBytes = 0u;
    if (!ctx)
        return USVK_ERROR_INVALID_ARGUMENT;

    if (ctx->dispatchBackend == USVK_SCALER_FSR3 && ctx->fsr3.ctx) {
        FfxVkFsr3_3_1_5MemoryUsage usage;
        memset(&usage, 0, sizeof(usage));
        if (ffxVkFsr3_3_1_5UpscalerContextGetMemoryUsage(ctx->fsr3.ctx, &usage) != FFX_VK_FSR3_3_1_5_OK)
            return USVK_ERROR_VULKAN;
        if (outDeviceBytes) *outDeviceBytes = usage.totalUsageInBytes;
        if (outHostBytes) *outHostBytes = sizeof(*ctx);
        return USVK_OK;
    }
    if (ctx->dispatchBackend == USVK_SCALER_FSR4 && ctx->fsr4)
        return usvkFsr4GetMemoryUsage(ctx->fsr4, outDeviceBytes, outHostBytes);
    if (ctx->dlss.native && outDeviceBytes)
        *outDeviceBytes = usvkDlss4GetDeviceBytes(ctx->dlss.native);
    if (ctx->dlss.native45 && outDeviceBytes)
        *outDeviceBytes = usvkDlss45GetDeviceBytes(ctx->dlss.native45);
    if (ctx->spatial && outDeviceBytes)
        *outDeviceBytes = usvkSpatialGetDeviceBytes(ctx->spatial);
    if (ctx->asr && outDeviceBytes)
        *outDeviceBytes = usvkAsrGetDeviceBytes(ctx->asr);

    if (outHostBytes) *outHostBytes = sizeof(*ctx);
    return USVK_OK;
}

void usvkUpscalerDestroy(UsVkUpscalerContext *ctx)
{
    if (!ctx)
        return;
    destroy_fsr3_backend(&ctx->fsr3);
    if (ctx->fsr4)
        usvkFsr4Destroy(ctx->fsr4);
    destroy_xess_backend(ctx->info.device, &ctx->xess, ctx->info.assetLoader);
    if (ctx->dlss.initialized)
        ffxVkDlssDestroyPipeline(ctx->info.device, &ctx->dlss.pipeline);
    usvkDlss4Destroy(ctx->dlss.native);
    usvkDlss45Destroy(ctx->dlss.native45);
    if (ctx->sgsr2)
        ffxVkSgsr2Destroy(ctx->sgsr2);
    if (ctx->nis)
        ffxVkNisDestroy(ctx->nis);
    usvkSpatialDestroy(ctx->spatial);
    usvkAsrDestroy(ctx->asr);
    usvkNrDestroy(ctx->nr);
    free(ctx);
}

void usvkDescribeColor(VkFormat format, VkColorSpaceKHR colorSpace, UsVkColorDescription *out)
{
    if (!out)
        return;
    memset(out, 0, sizeof(*out));
    switch (colorSpace) {
    case VK_COLOR_SPACE_HDR10_ST2084_EXT:
        out->hdr = true;
        out->transferFunction = USVK_FRAMEGEN_TRANSFER_PQ;
        break;
    case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
        out->hdr = out->linear = true;
        out->transferFunction = USVK_FRAMEGEN_TRANSFER_SCRGB;
        break;
    default:
        out->linear = format == VK_FORMAT_R8G8B8A8_SRGB || format == VK_FORMAT_B8G8R8A8_SRGB;
        out->transferFunction = USVK_FRAMEGEN_TRANSFER_SRGB;
        break;
    }
    out->upscalerFlags = out->linear ? (out->hdr ? USVK_UPSCALER_FLAG_HDR_INPUT : 0u) : USVK_UPSCALER_FLAG_ENCODED_COLOR;
    out->frameGenFlags = out->hdr && out->linear ? USVK_FRAMEGEN_FLAG_LINEAR_COLOR : 0u;
    out->maxLuminance = out->hdr ? 1000.0f : 1.0f;
}
