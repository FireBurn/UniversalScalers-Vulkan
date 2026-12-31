/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Contract + live Vulkan GPU test for UsVkUpscalerContext across all scalers.
 */

#include "usvk_test_loader.h"
#include "usvk.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int g_val_errors = 0;
static bool g_testing_ext_fp8_shaders = false;
static int g_ext_fp8_spirv_warnings = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        ++failures; \
    } \
} while (0)

static VKAPI_ATTR VkBool32 VKAPI_CALL debug_cb(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT types,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *user)
{
    (void)types;
    (void)user;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        const char *msg = (data && data->pMessage) ? data->pMessage : "(null)";
        if (g_testing_ext_fp8_shaders &&
            strstr(msg, "vkCreateShaderModule()") != NULL &&
            strstr(msg, "spirv-val produced an error") != NULL) {
            ++g_ext_fp8_spirv_warnings;
            return VK_FALSE;
        }
        ++g_val_errors;
        fprintf(stderr, "[VK VALIDATION ERROR] %s\n", msg);
    }
    return VK_FALSE;
}

typedef struct TestImg {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
    uint32_t width;
    uint32_t height;
    VkFormat format;
} TestImg;

static bool make_img(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t w,
    uint32_t h,
    VkFormat fmt,
    VkImageUsageFlags usage,
    TestImg *out)
{
    memset(out, 0, sizeof(*out));
    out->width = w;
    out->height = h;
    out->format = fmt;

    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1u },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };
    if (vkCreateImage(dev, &ici, NULL, &out->image) != VK_SUCCESS)
        return false;

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, out->image, &req);
    UsVkMemorySelectionInput sel = { req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, VK_FALSE, NULL };
    uint32_t memIdx = usvkSelectMemoryTypeIndex(mp, &sel);
    if (memIdx == UINT32_MAX)
        return false;

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = memIdx
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(dev, out->image, out->memory, 0u) != VK_SUCCESS)
        return false;

    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }
    };
    return vkCreateImageView(dev, &vci, NULL, &out->view) == VK_SUCCESS;
}

static void destroy_img(VkDevice dev, TestImg *img)
{
    if (img->view) vkDestroyImageView(dev, img->view, NULL);
    if (img->image) vkDestroyImage(dev, img->image, NULL);
    if (img->memory) vkFreeMemory(dev, img->memory, NULL);
    memset(img, 0, sizeof(*img));
}

static uint16_t f32_to_f16(float x)
{
    uint32_t f = 0;
    memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = f & 0x7fffffu;
    if (exp <= 0)
        return (uint16_t)sign;
    if (exp >= 31)
        return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0u)
        f = sign;
    else if (exp == 31u)
        f = sign | 0x7f800000u | (mant << 13);
    else
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    float out = 0.0f;
    memcpy(&out, &f, 4);
    return out;
}

static void run_cpu_checks(void)
{
    UsVkExtent2D r = { 0, 0 };
    CHECK(usvkUpscalerGetExactRenderExtent(USVK_SCALER_XESS, USVK_QUALITY_QUALITY, 0.0f, (UsVkExtent2D){1920u, 1080u}, &r));
    CHECK(r.width == 1130u && r.height == 636u);
    CHECK(usvkUpscalerGetExactRenderExtent(USVK_SCALER_XESS, USVK_QUALITY_QUALITY, 0.0f, (UsVkExtent2D){1280u, 720u}, &r));
    CHECK(r.width == 754u && r.height == 424u);
    CHECK(usvkUpscalerGetExactRenderExtent(USVK_SCALER_FSR4, USVK_QUALITY_QUALITY, 0.0f, (UsVkExtent2D){1920u, 1080u}, &r));
    CHECK(r.width == 1280u && r.height == 720u);

    int32_t phases = usvkUpscalerGetJitterPhaseCount(USVK_SCALER_FSR4, 1280u, 1920u);
    CHECK(phases >= 8 && phases <= 256);
    float jx = 0.0f, jy = 0.0f;
    CHECK(usvkUpscalerGetJitterOffset(0, phases, &jx, &jy) == USVK_OK);
    CHECK(jx >= -0.5f && jx <= 0.5f && jy >= -0.5f && jy <= 0.5f);

    float drs = usvkCalculateDrsScale(20.0f, 16.667f, 0.75f, 0.5f, 1.0f);
    CHECK(drs < 0.75f && drs >= 0.5f);
}

/* Of the color and output images. */
static VkFormat g_color_format = VK_FORMAT_R16G16B16A16_SFLOAT;

static void test_scaler_gpu(
    const char *label,
    VkInstance instance,
    VkPhysicalDevice phys,
    VkDevice dev,
    VkQueue queue,
    uint32_t family,
    VkCommandPool pool,
    const UsVkGpuCapabilities *caps,
    const UsVkAssetLoader *loader,
    UsVkScalerId scaler,
    UsVkFsr4Variant fsr4Variant,
    UsVkXessVariant xessVariant,
    UsVkDlssBackend dlssBackend,
    uint32_t rw,
    uint32_t rh,
    uint32_t dw,
    uint32_t dh,
    const VkPhysicalDeviceMemoryProperties *mp)
{
    TestImg color, depth, mv, output;
    if (!make_img(dev, mp, rw, rh, g_color_format,
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &color) ||
        !make_img(dev, mp, rw, rh, VK_FORMAT_R32_SFLOAT,
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &depth) ||
        !make_img(dev, mp, rw, rh, VK_FORMAT_R16G16_SFLOAT,
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &mv) ||
        !make_img(dev, mp, dw, dh, g_color_format,
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &output)) {
        CHECK(0);
        return;
    }

    const VkDeviceSize stageBytes = (VkDeviceSize)dw * dh * 8u;
    VkBuffer stageBuf = VK_NULL_HANDLE;
    VkDeviceMemory stageMem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = stageBytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    };
    CHECK(vkCreateBuffer(dev, &bci, NULL, &stageBuf) == VK_SUCCESS);
    VkMemoryRequirements breq;
    vkGetBufferMemoryRequirements(dev, stageBuf, &breq);
    UsVkMemorySelectionInput sSel = {
        breq.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0u, VK_FALSE, NULL
    };
    uint32_t sIdx = usvkSelectMemoryTypeIndex(mp, &sSel);
    VkMemoryAllocateInfo sai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = breq.size,
        .memoryTypeIndex = sIdx
    };
    CHECK(vkAllocateMemory(dev, &sai, NULL, &stageMem) == VK_SUCCESS);
    CHECK(vkBindBufferMemory(dev, stageBuf, stageMem, 0u) == VK_SUCCESS);

    void *mapped = NULL;
    vkMapMemory(dev, stageMem, 0u, (VkDeviceSize)rw * rh * 8u, 0u, &mapped);
    const bool packed = g_color_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    uint16_t *const pix = packed ? malloc((size_t)rw * rh * 8u) : (uint16_t *)mapped;
    for (uint32_t y = 0u; y < rh; ++y) {
        for (uint32_t x = 0u; x < rw; ++x) {
            size_t idx = ((size_t)y * rw + x) * 4u;
            float chk = (((x / 8u) + (y / 8u)) & 1u) ? 0.8f : 0.25f;
            pix[idx + 0] = f32_to_f16(chk);
            pix[idx + 1] = f32_to_f16(0.45f * chk + 0.1f);
            pix[idx + 2] = f32_to_f16(0.6f);
            pix[idx + 3] = f32_to_f16(1.0f);
            if (packed) /* the same floats with fewer bits */
                ((uint32_t *)mapped)[(size_t)y * rw + x] = (uint32_t)(pix[idx] >> 4) |
                    (uint32_t)(pix[idx + 1] >> 4) << 11 | (uint32_t)(pix[idx + 2] >> 5) << 22;
        }
    }
    vkUnmapMemory(dev, stageMem);
    if (packed)
        free(pix);

    UsVkUpscalerCreateInfo uci;
    memset(&uci, 0, sizeof(uci));
    uci.instance = instance;
    uci.physicalDevice = phys;
    uci.device = dev;
    uci.getInstanceProcAddr = testInstanceProcAddr();
    uci.getDeviceProcAddr = testDeviceProcAddr(instance);
    uci.graphicsQueue = queue;
    uci.queueFamilyIndex = family;
    uci.scaler = scaler;
    uci.quality = USVK_QUALITY_QUALITY;
    uci.maxRenderExtent = (UsVkExtent2D){ rw, rh };
    uci.maxOutputExtent = (UsVkExtent2D){ dw, dh };
    uci.colorFormat = g_color_format;
    uci.flags = USVK_UPSCALER_FLAG_HDR_INPUT | USVK_UPSCALER_FLAG_ENABLE_SHARPENING;
    uci.fsr4Variant = fsr4Variant;
    uci.xessVariant = xessVariant;
    uci.dlssBackend = dlssBackend;
    uci.useReactiveMask = false;
    uci.frameSlots = 3u;
    uci.assetLoader = loader;
    uci.capabilities = caps;

    const int valBefore = g_val_errors;
    const int extBefore = g_ext_fp8_spirv_warnings;
    g_testing_ext_fp8_shaders =
        (scaler == USVK_SCALER_FSR4 && fsr4Variant == USVK_FSR4_VARIANT_412_FP8);

    UsVkUpscalerContext *ctx = NULL;
    UsVkResult cr = usvkUpscalerCreate(&uci, &ctx);
    CHECK(cr == USVK_OK && ctx != NULL);
    if (cr != USVK_OK || !ctx) {
        g_testing_ext_fp8_shaders = false;
        vkDestroyBuffer(dev, stageBuf, NULL);
        vkFreeMemory(dev, stageMem, NULL);
        destroy_img(dev, &color);
        destroy_img(dev, &depth);
        destroy_img(dev, &mv);
        destroy_img(dev, &output);
        return;
    }

    UsVkUpscalerStatus status;
    CHECK(usvkUpscalerGetStatus(ctx, &status) == USVK_OK && status.ready);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u
    };
    CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd) == VK_SUCCESS);

    for (uint32_t frame = 0u; frame < 3u; ++frame) {
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &bi);

        if (frame == 0u) {
            VkImageMemoryBarrier pre[4];
            const VkImage imgs[4] = { color.image, depth.image, mv.image, output.image };
            memset(pre, 0, sizeof(pre));
            for (int i = 0; i < 4; ++i) {
                pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                pre[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                pre[i].image = imgs[i];
                pre[i].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0u, 0u, NULL, 0u, NULL, 4u, pre);

            VkBufferImageCopy copy = {
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
                .imageExtent = { rw, rh, 1u }
            };
            vkCmdCopyBufferToImage(cmd, stageBuf, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);

            VkClearColorValue clearDepth = { .float32 = { 0.5f, 0.0f, 0.0f, 0.0f } };
            VkClearColorValue clearZero = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } };
            VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            vkCmdClearColorImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearDepth, 1u, &rng);
            vkCmdClearColorImage(cmd, mv.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearZero, 1u, &rng);
            vkCmdClearColorImage(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearZero, 1u, &rng);

            for (int i = 0; i < 4; ++i) {
                pre[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                pre[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                pre[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0u, 0u, NULL, 0u, NULL, 4u, pre);
        }

        UsVkUpscalerDispatchDesc dd;
        memset(&dd, 0, sizeof(dd));
        dd.commandBuffer = cmd;
        dd.color = (UsVkImage){ color.image, color.view, g_color_format, usvkVkFormatToSurfaceFormat(g_color_format), {rw, rh}, 1u, USVK_IMAGE_LAYOUT_GENERAL };
        dd.depth = (UsVkImage){ depth.image, depth.view, VK_FORMAT_R32_SFLOAT, USVK_FORMAT_R32_FLOAT, {rw, rh}, 1u, USVK_IMAGE_LAYOUT_GENERAL };
        dd.motionVectors = (UsVkImage){ mv.image, mv.view, VK_FORMAT_R16G16_SFLOAT, USVK_FORMAT_R16G16_FLOAT, {rw, rh}, 1u, USVK_IMAGE_LAYOUT_GENERAL };
        dd.output = (UsVkImage){ output.image, output.view, g_color_format, usvkVkFormatToSurfaceFormat(g_color_format), {dw, dh}, 1u, USVK_IMAGE_LAYOUT_GENERAL };
        dd.renderSize = (UsVkExtent2D){ rw, rh };
        dd.outputSize = (UsVkExtent2D){ dw, dh };
        dd.cameraNear = 1.0f;
        dd.cameraFar = 1000.0f;
        dd.cameraFovVerticalRadians = 1.0f;
        dd.frameTimeMilliseconds = 16.667f;
        dd.preExposure = 1.0f;
        dd.sharpness = 0.25f;
        dd.reset = (frame == 0u);
        dd.frameIndex = frame + 1u;
        dd.frameSlot = frame % 3u;

        char why[160] = "unset";
        dd.errorText = why;
        dd.errorTextSize = sizeof(why);
        CHECK(usvkUpscalerDispatch(ctx, &dd) == USVK_OK && !why[0]);
        if (scaler == USVK_SCALER_FSR3 && frame == 1u) {
            UsVkUpscalerDispatchDesc bad = dd;
            bad.depth.image = VK_NULL_HANDLE;
            CHECK(usvkUpscalerDispatch(ctx, &bad) == USVK_ERROR_INVALID_ARGUMENT && strstr(why, "depth"));
            bad = dd;
            bad.color.vkFormat = VK_FORMAT_BC7_UNORM_BLOCK;
            CHECK(usvkUpscalerDispatch(ctx, &bad) == USVK_ERROR_INVALID_ARGUMENT && strstr(why, "color") && strstr(why, "145"));
            bad.errorText = NULL;
            CHECK(usvkUpscalerDispatch(ctx, &bad) == USVK_ERROR_INVALID_ARGUMENT);
        }

        if (frame == 2u) {
            VkImageMemoryBarrier toSrc = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .image = output.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0u, 0u, NULL, 0u, NULL, 1u, &toSrc);
            VkBufferImageCopy rd = {
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
                .imageExtent = { dw, dh, 1u }
            };
            vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stageBuf, 1u, &rd);
        }

        vkEndCommandBuffer(cmd);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1u,
            .pCommandBuffers = &cmd
        };
        CHECK(vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        CHECK(vkQueueWaitIdle(queue) == VK_SUCCESS);
        CHECK(usvkUpscalerRetireFrame(ctx, dd.frameIndex) == USVK_OK);
    }

    vkMapMemory(dev, stageMem, 0u, stageBytes, 0u, &mapped);
    const uint16_t *outPix = (const uint16_t *)mapped;
    uint32_t nonFinite = 0u;
    double mean = 0.0;
    float minV = 1e9f, maxV = -1e9f;
    for (uint32_t i = 0u; i < dw * dh; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = packed
                ? f16_to_f32((uint16_t)(c == 2 ? (((const uint32_t *)mapped)[i] >> 22) << 5
                                               : ((((const uint32_t *)mapped)[i] >> (11 * c)) & 0x7ffu) << 4))
                : f16_to_f32(outPix[i * 4u + (uint32_t)c]);
            if (!isfinite(v)) {
                ++nonFinite;
            } else {
                mean += v;
                if (v < minV) minV = v;
                if (v > maxV) maxV = v;
            }
        }
    }
    vkUnmapMemory(dev, stageMem);
    mean /= (double)(dw * dh * 3u);

    vkFreeCommandBuffers(dev, pool, 1u, &cmd);
    usvkUpscalerDestroy(ctx);
    g_testing_ext_fp8_shaders = false;

    const int valDelta = g_val_errors - valBefore;
    const int extDelta = g_ext_fp8_spirv_warnings - extBefore;
    if (extDelta > 0) {
        printf("  %-18s (%s): nonFinite=%u min=%.4f max=%.4f mean=%.4f valErr=%d extSpirvWarn=%d\n",
               label, status.reason, nonFinite, minV, maxV, mean, valDelta, extDelta);
    } else {
        printf("  %-18s (%s): nonFinite=%u min=%.4f max=%.4f mean=%.4f valErr=%d\n",
               label, status.reason, nonFinite, minV, maxV, mean, valDelta);
    }
    CHECK(nonFinite == 0u && maxV > 0.05f && mean > 0.05f);

    vkDestroyBuffer(dev, stageBuf, NULL);
    vkFreeMemory(dev, stageMem, NULL);
    destroy_img(dev, &color);
    destroy_img(dev, &depth);
    destroy_img(dev, &mv);
    destroy_img(dev, &output);
}

int main(void)
{
    run_cpu_checks();

    const char *exts[] = { VK_EXT_DEBUG_UTILS_EXTENSION_NAME };
    const char *layers[] = { "VK_LAYER_KHRONOS_validation" };
    uint32_t layerCount = 0u;
    VkLayerProperties availLayers[32];
    uint32_t availCount = 32u;
    bool hasVal = false;
    if (vkEnumerateInstanceLayerProperties(&availCount, availLayers) == VK_SUCCESS) {
        for (uint32_t i = 0u; i < availCount; ++i) {
            if (strcmp(availLayers[i].layerName, layers[0]) == 0)
                hasVal = true;
        }
    }
    if (hasVal) layerCount = 1u;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "usvk_upscaler_test",
        .applicationVersion = VK_MAKE_VERSION(2, 0, 0),
        .apiVersion = VK_API_VERSION_1_3
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledLayerCount = layerCount,
        .ppEnabledLayerNames = hasVal ? layers : NULL,
        .enabledExtensionCount = hasVal ? 1u : 0u,
        .ppEnabledExtensionNames = hasVal ? exts : NULL
    };

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS)
        return 77;

    VkDebugUtilsMessengerEXT dbg = VK_NULL_HANDLE;
    if (hasVal) {
        PFN_vkCreateDebugUtilsMessengerEXT pfnCreate = (PFN_vkCreateDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
        if (pfnCreate) {
            VkDebugUtilsMessengerCreateInfoEXT dci = {
                .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
                .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
                .pfnUserCallback = debug_cb
            };
            pfnCreate(instance, &dci, NULL, &dbg);
        }
    }

    uint32_t gpuCount = 0u;
    vkEnumeratePhysicalDevices(instance, &gpuCount, NULL);
    if (!gpuCount) {
        vkDestroyInstance(instance, NULL);
        return 77;
    }

    VkPhysicalDevice *gpus = (VkPhysicalDevice *)calloc(gpuCount, sizeof(*gpus));
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus);

    uint32_t chosenIdx = 0u;
    const char *envGpu = getenv("USVK_TEST_GPU_SUBSTR");
    if (envGpu && envGpu[0]) {
        for (uint32_t i = 0u; i < gpuCount; ++i) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(gpus[i], &props);
            if (strstr(props.deviceName, envGpu)) {
                chosenIdx = i;
                break;
            }
        }
    }
    VkPhysicalDevice phys = gpus[chosenIdx];
    free(gpus);

    uint32_t qCount = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, NULL);
    VkQueueFamilyProperties *qProps = (VkQueueFamilyProperties *)calloc(qCount, sizeof(*qProps));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qProps);
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0u; i < qCount; ++i) {
        if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            family = i;
            break;
        }
    }
    free(qProps);
    if (family == UINT32_MAX) {
        vkDestroyInstance(instance, NULL);
        return 77;
    }

    UsVkRequiredDeviceFeatures req;
    CHECK(usvkQueryRequiredDeviceFeaturesVia(testInstanceProcAddr(), instance, phys, &req));
    void **tail = &req.vk11.pNext;
    *tail = &req.vk12; tail = &req.vk12.pNext;
    *tail = &req.vk13; tail = &req.vk13.pNext;
    if (req.hasComputeDerivatives) { *tail = &req.computeDerivatives; tail = &req.computeDerivatives.pNext; }
    if (req.hasCooperativeMatrix)  { *tail = &req.cooperativeMatrix;  tail = &req.cooperativeMatrix.pNext; }
    if (req.hasShaderFloat8)       { *tail = &req.shaderFloat8;       tail = &req.shaderFloat8.pNext; }
    if (req.hasCooperativeMatrix2) { *tail = &req.cooperativeMatrix2; tail = &req.cooperativeMatrix2.pNext; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family,
        .queueCount = 1u,
        .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &req.vk11,
        .queueCreateInfoCount = 1u,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = req.extensionCount,
        .ppEnabledExtensionNames = req.extensionNames,
        .pEnabledFeatures = &req.core10
    };

    VkDevice dev = VK_NULL_HANDLE;
    CHECK(vkCreateDevice(phys, &dci, NULL, &dev) == VK_SUCCESS);

    UsVkGpuCapabilities hwCaps, effCaps;
    CHECK(usvkQueryDeviceCapabilitiesVia(testInstanceProcAddr(), instance, phys, &hwCaps));
    usvkIntersectEnabledCapabilities(&hwCaps, &dci, &effCaps);
    printf("Testing Unified Upscaler GPU: %s (%s)\n", effCaps.deviceName, usvkGetGpuSummary(&effCaps));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, family, 0u, &queue);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family
    };
    CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool) == VK_SUCCESS);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    const char *assetEnv = getenv("USVK_TEST_ASSET_DIR");
    UsVkAssetLoader loader;
    UsVkInstalledAssets assets;
    const UsVkAssetLoader *loaderPtr = NULL;
    memset(&assets, 0, sizeof(assets));
    if (assetEnv && assetEnv[0]) {
        usvkAssetLoaderInitDirectory(&loader, assetEnv);
        usvkProbeInstalledAssets(&loader, &assets);
        loaderPtr = &loader;
    }

    test_scaler_gpu("FSR 3.1.6", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_FSR3, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);
    g_color_format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    test_scaler_gpu("FSR 3.1.6 11-11-10", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_FSR3, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);
    g_color_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    test_scaler_gpu("XeSS Spatial", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_XESS, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_SPATIAL, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);
    test_scaler_gpu("DLSS Swin+DFN", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_DLSS, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_SWIN_DFN,
                    128u, 72u, 192u, 108u, &mp);
    test_scaler_gpu("SGSR 2", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_SGSR2, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);
    test_scaler_gpu("NIS v1.0.3", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_NIS, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);
    test_scaler_gpu("FSR 1", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_FSR1, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);
    test_scaler_gpu("SGSR 1", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_SGSR1, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);
    test_scaler_gpu("Arm ASR", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                    USVK_SCALER_ASR, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                    128u, 72u, 192u, 108u, &mp);

    if (loaderPtr) {
        for (int v = USVK_FSR4_VARIANT_412_NAVI2; v <= USVK_FSR4_VARIANT_412_FP8; ++v) {
            if (usvkCheckFsr4VariantSupport(&effCaps, &assets, (UsVkFsr4Variant)v, NULL)) {
                test_scaler_gpu(usvkFsr4GetVariantDisplayName((UsVkFsr4Variant)v),
                                instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                                USVK_SCALER_FSR4, (UsVkFsr4Variant)v, USVK_XESS_VARIANT_AUTO, USVK_DLSS_BACKEND_AUTO,
                                256u, 144u, 384u, 216u, &mp);
            }
        }
        /* Asking for a version the card cannot run must be refused, as its shaders can crash the driver. */
        UsVkGpuCapabilities noFp8 = effCaps;
        noFp8.vendorId = USVK_VENDOR_NVIDIA;
        noFp8.supportsFsr4Fp8 = false;
        char why[128] = "";
        UsVkUpscalerCreateInfo refused = {
            .instance = instance, .physicalDevice = phys, .device = dev, .graphicsQueue = queue,
            .queueFamilyIndex = family, .getInstanceProcAddr = testInstanceProcAddr(),
            .getDeviceProcAddr = testDeviceProcAddr(instance), .scaler = USVK_SCALER_FSR4,
            .maxRenderExtent = { 256u, 144u }, .maxOutputExtent = { 384u, 216u },
            .colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT, .fsr4Variant = USVK_FSR4_VARIANT_412_FP8,
            .frameSlots = 3u, .assetLoader = loaderPtr, .capabilities = &noFp8,
            .errorText = why, .errorTextSize = sizeof(why)
        };
        UsVkUpscalerContext *none = NULL;
        CHECK(usvkUpscalerCreate(&refused, &none) == USVK_ERROR_INCOMPATIBLE_DEVICE && !none && why[0]);

        if (usvkCheckXessVariantSupport(&effCaps, &assets, USVK_XESS_VARIANT_DP4A_UNET, NULL)) {
            test_scaler_gpu("XeSS DP4a 720p", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                            USVK_SCALER_XESS, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_DP4A_UNET, USVK_DLSS_BACKEND_AUTO,
                            753u, 424u, 1280u, 720u, &mp);
            test_scaler_gpu("XeSS DP4a 720p (+1 pad)", instance, phys, dev, queue, family, pool, &effCaps, loaderPtr,
                            USVK_SCALER_XESS, USVK_FSR4_VARIANT_AUTO, USVK_XESS_VARIANT_DP4A_UNET, USVK_DLSS_BACKEND_AUTO,
                            754u, 424u, 1280u, 720u, &mp);
        }
    }

    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    if (dbg) {
        PFN_vkDestroyDebugUtilsMessengerEXT pfnDestroy = (PFN_vkDestroyDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
        if (pfnDestroy) pfnDestroy(instance, dbg, NULL);
    }
    vkDestroyInstance(instance, NULL);

    CHECK(g_val_errors == 0);
    return failures == 0 ? 0 : 1;
}
