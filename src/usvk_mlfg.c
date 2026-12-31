/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * AMD FSR 4.0.2 ML Frame Generation native Vulkan compute provider.
 * Implements the FidelityFX SDK v2.4.0 191-pass FP8 neural optical-flow +
 * frame-synthesis pipeline with Stage A/C helper shaders (CsDilate,
 * CsAMDSplatting64, CsComputeFwdMVUsingMat) using direct Vulkan 1.3 calls.
 */

#include "usvk_mlfg.h"
#include "internal/usvk_vk.h"
#include "internal/usvk_framegen_error.h"
#include "usvk_mlfg_schedule.h"
#include "usvk_capabilities.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define USVK_MLFG_RING_SLOTS 4u
#define USVK_MLFG_GENERATED_SLOTS (USVK_MLFG_RING_SLOTS * (USVK_FRAMEGEN_MAX_SLOTS - 1u))
#define USVK_MLFG_UBO_STRIDE 4096u /* Covers all per-frame CBs aligned to 256 B */
/* Depth, motion, color and the outputs. */
#define USVK_MLFG_MAX_EXT_VIEWS (USVK_MLFG_RING_SLOTS * (USVK_FRAMEGEN_MAX_SLOTS + 2u))

typedef struct UsVkMlfgBuffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize size;
    void *mapped;
} UsVkMlfgBuffer;

typedef struct UsVkMlfgImage {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
    VkImageView altView; /* R32G32_UINT view on R64_UINT mutable splatted images */
    VkFormat format;
    uint32_t width;
    uint32_t height;
    VkDeviceSize allocSize;
} UsVkMlfgImage;

typedef struct UsVkMlfgExtView {
    VkImage image;
    VkFormat format;
    VkImageView view;
    uint32_t frame;
} UsVkMlfgExtView;

typedef struct UsVkMlfgDilateCB {
    float motionVectorJitterCancellation[2];
    int32_t renderSize[2];
    int32_t displaySize[2];
    int32_t dispatchSize[2];
    float motionVectorScale[2];
    float generationRectMinUV[2];
    float generationRectMaxUV[2];
    uint32_t depthInverted;
    uint32_t pad1;
    float colorRectMinUV[2];
    float colorRectMaxUV[2];
} UsVkMlfgDilateCB; /* 80 bytes */

typedef struct UsVkMlfgSplattingCB {
    int32_t dstSize[2];
    int32_t renderSize[2];
    float projAmount;
    int32_t flowIsUv;
    float generationRectMinUV[2];
    float generationRectMaxUV[2];
    uint32_t depthInverted;
    uint32_t pad;
} UsVkMlfgSplattingCB; /* 48 bytes */

typedef struct UsVkMlfgFwdMvCB {
    float matNextFromCurr[16]; /* M0: RowMajor clip_curr -> clip_next */
    float matPrevFromCurr[16]; /* M1: RowMajor clip_curr -> clip_prev */
    uint32_t displaySize[2];
    uint32_t pad[2];
} UsVkMlfgFwdMvCB; /* 144 bytes */

typedef struct UsVkMlfgFrameInterpCB {
    uint32_t renderSize[2];
    uint32_t displaySize[2];
    int32_t reset;
    uint32_t backBufferTransferFunction;
    int32_t hudlessAttachedFactor;
    int32_t dispatchFlags;
    float minMaxLuminance[2];
    float generationRectMinUV[2];
    float generationRectMaxUV[2];
    uint32_t pad1[2];
    float debugBarColor[3];
    uint32_t pad2;
} UsVkMlfgFrameInterpCB; /* 80 bytes */

typedef struct UsVkMlfgRingSets {
    VkDescriptorSet dilate;
    VkDescriptorSet splat0;
    VkDescriptorSet fwdMv;
    VkDescriptorSet splat1;
    VkDescriptorSet splat2;
    VkDescriptorSet mlfiFlow;
    VkDescriptorSet mlfiSynth;
} UsVkMlfgRingSets;

struct UsVkMlfgContext {
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkPhysicalDeviceMemoryProperties memProps;
    uint32_t maxRenderWidth;
    uint32_t maxRenderHeight;
    uint32_t displayWidth;
    uint32_t displayHeight;
    VkFormat colorFormat;
    uint32_t createFlags;
    bool use8k;
    bool depthInverted;
    bool displayResMv;
    bool mvJitterCancel;

    UsVkAssetLoader loader;
    const UsVkFrameGenCreateInfo *createInfo; /* only while creating */
    UsVkMlfgSchedule schedule;
    uint64_t totalDeviceBytes;
    uint64_t aliasableDeviceBytes;

    VkSampler linearSampler;
    VkSampler nearestSampler;

    VkDescriptorPool descPool;
    VkDescriptorSetLayout dslDilate;
    VkDescriptorSetLayout dslSplat;
    VkDescriptorSetLayout dslFwdMv;
    VkDescriptorSetLayout dslMlfi;

    VkPipelineLayout plDilate;
    VkPipelineLayout plSplat;
    VkPipelineLayout plFwdMv;
    VkPipelineLayout plMlfi;

    VkPipeline pipeDilate;
    VkPipeline pipeSplat;
    VkPipeline pipeFwdMv;
    VkPipeline pipePass[USVK_MLFG_PASS_COUNT];

    UsVkMlfgBuffer initBuffer;
    UsVkMlfgBuffer initStaging;
    UsVkMlfgBuffer scratchBuffer;
    UsVkMlfgBuffer tensorSizesUbo;
    UsVkMlfgBuffer ringUbo;

    UsVkMlfgImage flow0to05;
    UsVkMlfgImage flow1to05;
    UsVkMlfgImage dilatedMv;
    UsVkMlfgImage prevDilatedMv;
    UsVkMlfgImage outputMv0to1;
    UsVkMlfgImage downscaledDepth;
    UsVkMlfgImage prevFrameDepth;
    UsVkMlfgImage splatted1tX[2];
    UsVkMlfgImage splatted0t05[2];
    UsVkMlfgImage frameColor[2]; /* this frame and the one before, in turn */
    uint32_t frameColorIndex;
    uint32_t generated; /* frames made so far; picks the descriptor sets and constants */
    UsVkMlfgImage defaultDistortion;
    UsVkMlfgImage defaultHudless;

    UsVkMlfgRingSets ringSets[USVK_MLFG_GENERATED_SLOTS];
    UsVkMlfgExtView extViews[USVK_MLFG_MAX_EXT_VIEWS];
    uint32_t extViewCount;
    uint32_t frame;

    bool initUploaded;
    bool prepared;
    uint64_t preparedFrameId;
    uint32_t preparedRenderW;
    uint32_t preparedRenderH;
    bool hasPrevCamera;
    float prevViewProj[16];
    float invPrevViewProj[16];
};

static bool check_caps_for_mlfg(VkPhysicalDevice phys)
{
    UsVkGpuCapabilities caps;
    if (!usvkQueryDeviceCapabilities(phys, &caps))
        return false;
    return caps.supportsFsr4Mlfg;
}

static void mat4_identity(float m[16])
{
    memset(m, 0, sizeof(float) * 16u);
    m[0] = 1.0f;
    m[5] = 1.0f;
    m[10] = 1.0f;
    m[15] = 1.0f;
}

static void mat4_mul(const float a[16], const float b[16], float out[16])
{
    float tmp[16];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            tmp[r * 4 + c] =
                a[r * 4 + 0] * b[0 * 4 + c] +
                a[r * 4 + 1] * b[1 * 4 + c] +
                a[r * 4 + 2] * b[2 * 4 + c] +
                a[r * 4 + 3] * b[3 * 4 + c];
        }
    }
    memcpy(out, tmp, sizeof(tmp));
}

static bool mat4_inverse(const float m[16], float invOut[16])
{
    float inv[16];
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];

    float det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (fabsf(det) < 1e-8f)
        return false;
    det = 1.0f / det;
    for (int i = 0; i < 16; ++i)
        invOut[i] = inv[i] * det;
    return true;
}

static void build_row_major_view_proj(
    const UsVkFrameGenPrepareDesc *desc,
    uint32_t displayW,
    uint32_t displayH,
    bool depthInverted,
    float outViewProj[16])
{
    const float *R = desc->cameraRight;
    const float *U = desc->cameraUp;
    const float *F = desc->cameraForward;
    const float *P = desc->cameraPosition;

    const float view[16] = {
        R[0], U[0], F[0], 0.0f,
        R[1], U[1], F[1], 0.0f,
        R[2], U[2], F[2], 0.0f,
        -(P[0]*R[0] + P[1]*R[1] + P[2]*R[2]),
        -(P[0]*U[0] + P[1]*U[1] + P[2]*U[2]),
        -(P[0]*F[0] + P[1]*F[1] + P[2]*F[2]),
        1.0f
    };

    const float aspect = (displayH > 0u) ? ((float)displayW / (float)displayH) : 1.0f;
    const float tanHalf = tanf(desc->cameraVerticalFovRadians * 0.5f);
    const float f = (tanHalf > 1e-5f) ? (1.0f / tanHalf) : 1.0f;
    const float zn = desc->cameraNear;
    const float zf = desc->cameraFar;
    const float denom = (zf > zn) ? (zf - zn) : 1.0f;

    float proj[16];
    memset(proj, 0, sizeof(proj));
    proj[0] = f / aspect;
    proj[5] = f;
    proj[11] = 1.0f;
    if (depthInverted) {
        proj[10] = zn / denom;
        proj[14] = (zn * zf) / denom;
    } else {
        proj[10] = zf / denom;
        proj[14] = -(zn * zf) / denom;
    }

    mat4_mul(view, proj, outViewProj);
}

static UsVkResult create_buffer(
    UsVkMlfgContext *c,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags reqMem,
    VkMemoryPropertyFlags prefMem,
    bool mapMemory,
    UsVkMlfgBuffer *out)
{
    memset(out, 0, sizeof(*out));
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(c->device, &bci, NULL, &out->buffer) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, out->buffer, &req);

    UsVkMemorySelectionInput sel = {
        .memoryTypeBits = req.memoryTypeBits,
        .requiredFlags = reqMem,
        .preferredFlags = prefMem,
        .allowDeviceCoherent = VK_FALSE,
        .outSelectedFlags = NULL
    };
    const uint32_t memType = usvkSelectMemoryTypeIndex(&c->memProps, &sel);
    if (memType == UINT32_MAX) {
        vkDestroyBuffer(c->device, out->buffer, NULL);
        out->buffer = VK_NULL_HANDLE;
        return USVK_ERROR_OUT_OF_MEMORY;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = memType
    };
    if (vkAllocateMemory(c->device, &mai, NULL, &out->memory) != VK_SUCCESS ||
        vkBindBufferMemory(c->device, out->buffer, out->memory, 0u) != VK_SUCCESS) {
        if (out->memory)
            vkFreeMemory(c->device, out->memory, NULL);
        vkDestroyBuffer(c->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return USVK_ERROR_OUT_OF_MEMORY;
    }

    if (mapMemory) {
        if (vkMapMemory(c->device, out->memory, 0u, size, 0u, &out->mapped) != VK_SUCCESS) {
            vkFreeMemory(c->device, out->memory, NULL);
            vkDestroyBuffer(c->device, out->buffer, NULL);
            memset(out, 0, sizeof(*out));
            return USVK_ERROR_VULKAN;
        }
    }

    out->size = size;
    c->totalDeviceBytes += req.size;
    return USVK_OK;
}

static void destroy_buffer(UsVkMlfgContext *c, UsVkMlfgBuffer *b)
{
    if (!b)
        return;
    if (b->mapped && b->memory != VK_NULL_HANDLE)
        vkUnmapMemory(c->device, b->memory);
    if (b->buffer != VK_NULL_HANDLE)
        vkDestroyBuffer(c->device, b->buffer, NULL);
    if (b->memory != VK_NULL_HANDLE)
        vkFreeMemory(c->device, b->memory, NULL);
    memset(b, 0, sizeof(*b));
}

static UsVkResult create_image(
    UsVkMlfgContext *c,
    uint32_t width,
    uint32_t height,
    VkFormat format,
    VkImageUsageFlags usage,
    bool mutableR64Alias,
    UsVkMlfgImage *out)
{
    memset(out, 0, sizeof(*out));
    const VkFormat aliasFormats[2] = { VK_FORMAT_R64_UINT, VK_FORMAT_R32G32_UINT };
    VkImageFormatListCreateInfo fmtList = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .viewFormatCount = 2u,
        .pViewFormats = aliasFormats
    };

    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = mutableR64Alias ? &fmtList : NULL,
        .flags = mutableR64Alias
            ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
            : 0u,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = { width, height, 1u },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };

    if (vkCreateImage(c->device, &ici, NULL, &out->image) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c->device, out->image, &req);

    UsVkMemorySelectionInput sel = {
        .memoryTypeBits = req.memoryTypeBits,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        .preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        .allowDeviceCoherent = VK_FALSE,
        .outSelectedFlags = NULL
    };
    const uint32_t memType = usvkSelectMemoryTypeIndex(&c->memProps, &sel);
    if (memType == UINT32_MAX) {
        vkDestroyImage(c->device, out->image, NULL);
        out->image = VK_NULL_HANDLE;
        return USVK_ERROR_OUT_OF_MEMORY;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = memType
    };
    if (vkAllocateMemory(c->device, &mai, NULL, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(c->device, out->image, out->memory, 0u) != VK_SUCCESS) {
        if (out->memory)
            vkFreeMemory(c->device, out->memory, NULL);
        vkDestroyImage(c->device, out->image, NULL);
        memset(out, 0, sizeof(*out));
        return USVK_ERROR_OUT_OF_MEMORY;
    }

    VkImageViewUsageCreateInfo r64Usage = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT
    };
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = mutableR64Alias ? &r64Usage : NULL,
        .image = out->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = mutableR64Alias ? VK_FORMAT_R64_UINT : format,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }
    };
    if (vkCreateImageView(c->device, &ivci, NULL, &out->view) != VK_SUCCESS) {
        vkFreeMemory(c->device, out->memory, NULL);
        vkDestroyImage(c->device, out->image, NULL);
        memset(out, 0, sizeof(*out));
        return USVK_ERROR_VULKAN;
    }

    if (mutableR64Alias) {
        ivci.pNext = NULL;
        ivci.format = VK_FORMAT_R32G32_UINT;
        if (vkCreateImageView(c->device, &ivci, NULL, &out->altView) != VK_SUCCESS) {
            vkDestroyImageView(c->device, out->view, NULL);
            vkFreeMemory(c->device, out->memory, NULL);
            vkDestroyImage(c->device, out->image, NULL);
            memset(out, 0, sizeof(*out));
            return USVK_ERROR_VULKAN;
        }
    }

    out->format = format;
    out->width = width;
    out->height = height;
    out->allocSize = req.size;
    c->totalDeviceBytes += req.size;
    return USVK_OK;
}

static void destroy_image(UsVkMlfgContext *c, UsVkMlfgImage *img)
{
    if (!img)
        return;
    if (img->altView != VK_NULL_HANDLE)
        vkDestroyImageView(c->device, img->altView, NULL);
    if (img->view != VK_NULL_HANDLE)
        vkDestroyImageView(c->device, img->view, NULL);
    if (img->image != VK_NULL_HANDLE)
        vkDestroyImage(c->device, img->image, NULL);
    if (img->memory != VK_NULL_HANDLE)
        vkFreeMemory(c->device, img->memory, NULL);
    memset(img, 0, sizeof(*img));
}

/* A view lives as long as the frames that may use it. The next image with the same handle can be another one. */
static VkImageView get_external_view(UsVkMlfgContext *c, VkImage image, VkFormat format)
{
    for (uint32_t i = 0u; i < c->extViewCount; ++i) {
        if (c->extViews[i].image == image && c->extViews[i].format == format && c->extViews[i].frame == c->frame)
            return c->extViews[i].view;
    }
    if (c->extViewCount == USVK_MLFG_MAX_EXT_VIEWS)
        return VK_NULL_HANDLE;
    const VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }
    };
    UsVkMlfgExtView *const added = &c->extViews[c->extViewCount];
    if (vkCreateImageView(c->device, &ivci, NULL, &added->view) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    added->image = image;
    added->format = format;
    added->frame = c->frame;
    c->extViewCount++;
    return added->view;
}

static void retire_external_views(UsVkMlfgContext *c)
{
    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < c->extViewCount; ++i) {
        if (c->frame - c->extViews[i].frame < USVK_MLFG_RING_SLOTS)
            c->extViews[kept++] = c->extViews[i];
        else
            vkDestroyImageView(c->device, c->extViews[i].view, NULL);
    }
    c->extViewCount = kept;
}

static UsVkResult create_compute_pipeline(
    UsVkMlfgContext *c,
    const char *relPath,
    VkPipelineLayout layout,
    bool forceWave32Full,
    VkPipeline *outPipeline)
{
    uint8_t *spv = NULL;
    size_t spvSize = 0u;
    if (!usvkAssetLoaderReadBinary(&c->loader, relPath, &spv, &spvSize) ||
        !spv || spvSize < 20u || (spvSize & 3u) != 0u) {
        usvkAssetLoaderFreeBinary(&c->loader, spv);
        char reason[256];
        snprintf(reason, sizeof(reason), "missing %s", relPath);
        usvkFrameGenSetError(c->createInfo, reason);
        return USVK_ERROR_MISSING_ASSETS;
    }

    uint32_t localSizeX = 0u;
    if (forceWave32Full) {
        const uint32_t *w = (const uint32_t *)spv;
        const size_t wcTotal = spvSize / 4u;
        for (size_t i = 5u; i < wcTotal; ) {
            const uint32_t word = w[i];
            const uint32_t wc = word >> 16;
            const uint32_t op = word & 0xFFFFu;
            if (wc == 0u || i + wc > wcTotal)
                break;
            if (op == 16u && wc >= 6u && w[i + 2u] == 17u) { /* OpExecutionMode LocalSize */
                localSizeX = w[i + 3u];
                break;
            }
            i += wc;
        }
    }
    const bool useSubgroup32 = forceWave32Full && localSizeX > 0u && (localSizeX % 32u) == 0u;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spvSize,
        .pCode = (const uint32_t *)spv
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult vr = vkCreateShaderModule(c->device, &smci, NULL, &mod);
    usvkAssetLoaderFreeBinary(&c->loader, spv);
    if (vr != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subSize = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32u
    };

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = useSubgroup32 ? &subSize : NULL,
            .flags = useSubgroup32 ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main"
        },
        .layout = layout
    };

    vr = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1u, &cpci, NULL, outPipeline);
    vkDestroyShaderModule(c->device, mod, NULL);
    if (vr != VK_SUCCESS) {
        char reason[256];
        snprintf(reason, sizeof(reason), "%s failed to compile on this driver (VkResult %d)", relPath, (int)vr);
        usvkFrameGenSetError(c->createInfo, reason);
        return USVK_ERROR_VULKAN;
    }
    return USVK_OK;
}

static UsVkResult create_layouts_and_pipelines(UsVkMlfgContext *c)
{
    VkSamplerCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
    };
    if (vkCreateSampler(c->device, &lci, NULL, &c->linearSampler) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    VkSamplerCreateInfo nci = lci;
    nci.magFilter = VK_FILTER_NEAREST;
    nci.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(c->device, &nci, NULL, &c->nearestSampler) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    /* 1. Dilate DSL */
    const VkDescriptorSetLayoutBinding bDilate[] = {
        { 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 129u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL }
    };
    /* 2. Splatting64 DSL */
    const VkDescriptorSetLayoutBinding bSplat[] = {
        { 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL }
    };
    /* 3. ComputeFwdMV DSL */
    const VkDescriptorSetLayoutBinding bFwdMv[] = {
        { 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL }
    };
    /* 4. Shared 191-pass MLFI DSL */
    const VkDescriptorSetLayoutBinding bMlfi[] = {
        { 0u,   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 3u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 4u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 5u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 6u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 7u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 128u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 129u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 130u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 257u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 321u, VK_DESCRIPTOR_TYPE_SAMPLER,        1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL }
    };

    const struct {
        const VkDescriptorSetLayoutBinding *bindings;
        uint32_t count;
        VkDescriptorSetLayout *outDsl;
        VkPipelineLayout *outPl;
    } specs[4] = {
        { bDilate, (uint32_t)(sizeof(bDilate)/sizeof(bDilate[0])), &c->dslDilate, &c->plDilate },
        { bSplat,  (uint32_t)(sizeof(bSplat) /sizeof(bSplat[0])),  &c->dslSplat,  &c->plSplat  },
        { bFwdMv,  (uint32_t)(sizeof(bFwdMv) /sizeof(bFwdMv[0])),  &c->dslFwdMv,  &c->plFwdMv  },
        { bMlfi,   (uint32_t)(sizeof(bMlfi)  /sizeof(bMlfi[0])),   &c->dslMlfi,   &c->plMlfi   }
    };

    for (int i = 0; i < 4; ++i) {
        VkDescriptorSetLayoutCreateInfo dci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = specs[i].count,
            .pBindings = specs[i].bindings
        };
        if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, specs[i].outDsl) != VK_SUCCESS)
            return USVK_ERROR_VULKAN;
        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u,
            .pSetLayouts = specs[i].outDsl
        };
        if (vkCreatePipelineLayout(c->device, &plci, NULL, specs[i].outPl) != VK_SUCCESS)
            return USVK_ERROR_VULKAN;
    }

    const VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  26u * USVK_MLFG_GENERATED_SLOTS },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  10u * USVK_MLFG_GENERATED_SLOTS },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,  4u * USVK_MLFG_GENERATED_SLOTS },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,  9u * USVK_MLFG_GENERATED_SLOTS },
        { VK_DESCRIPTOR_TYPE_SAMPLER,         8u * USVK_MLFG_GENERATED_SLOTS }
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 7u * USVK_MLFG_GENERATED_SLOTS,
        .poolSizeCount = (uint32_t)(sizeof(poolSizes) / sizeof(poolSizes[0])),
        .pPoolSizes = poolSizes
    };
    if (vkCreateDescriptorPool(c->device, &dpci, NULL, &c->descPool) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    for (uint32_t s = 0u; s < USVK_MLFG_GENERATED_SLOTS; ++s) {
        const VkDescriptorSetLayout layouts[7] = {
            c->dslDilate, c->dslSplat, c->dslFwdMv, c->dslSplat,
            c->dslSplat, c->dslMlfi, c->dslMlfi
        };
        VkDescriptorSet sets[7];
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = c->descPool,
            .descriptorSetCount = 7u,
            .pSetLayouts = layouts
        };
        if (vkAllocateDescriptorSets(c->device, &dsai, sets) != VK_SUCCESS)
            return USVK_ERROR_VULKAN;
        c->ringSets[s].dilate    = sets[0];
        c->ringSets[s].splat0    = sets[1];
        c->ringSets[s].fwdMv     = sets[2];
        c->ringSets[s].splat1    = sets[3];
        c->ringSets[s].splat2    = sets[4];
        c->ringSets[s].mlfiFlow  = sets[5];
        c->ringSets[s].mlfiSynth = sets[6];
    }

    const char *dilatePath = c->displayResMv
        ? "fsr4_mlfg_shaders/dilate_01.spv"
        : (c->mvJitterCancel ? "fsr4_mlfg_shaders/dilate_10.spv"
                             : "fsr4_mlfg_shaders/dilate_00.spv");

    UsVkResult res = create_compute_pipeline(c, dilatePath, c->plDilate, false, &c->pipeDilate);
    if (res != USVK_OK) return res;
    res = create_compute_pipeline(c, "fsr4_mlfg_shaders/splatting64.spv", c->plSplat, false, &c->pipeSplat);
    if (res != USVK_OK) return res;
    res = create_compute_pipeline(c, "fsr4_mlfg_shaders/compute_fwd_mv.spv", c->plFwdMv, false, &c->pipeFwdMv);
    if (res != USVK_OK) return res;

    const char *tier = c->use8k ? "8k" : "4k";
    for (uint32_t p = 0u; p < USVK_MLFG_PASS_COUNT; ++p) {
        char path[256];
        snprintf(path, sizeof(path), "fsr4_mlfg_shaders/mlfi_%s_pass%03u.spv", tier, p);
        res = create_compute_pipeline(c, path, c->plMlfi, true, &c->pipePass[p]);
        if (res != USVK_OK)
            return res;
    }
    return USVK_OK;
}

static UsVkResult create_internal_resources(UsVkMlfgContext *c)
{
    uint8_t *initData = NULL;
    size_t initSize = 0u;
    if (!usvkAssetLoaderReadBinary(&c->loader, "fsr4_mlfg_shaders/mlfg_initializers.bin",
                                  &initData, &initSize) ||
        !initData || initSize != USVK_MLFG_INIT_BYTES) {
        usvkAssetLoaderFreeBinary(&c->loader, initData);
        usvkFrameGenSetError(c->createInfo, "missing or wrong fsr4_mlfg_shaders/mlfg_initializers.bin");
        return USVK_ERROR_MISSING_ASSETS;
    }

    UsVkResult res = create_buffer(c, (VkDeviceSize)initSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        false, &c->initBuffer);
    if (res == USVK_OK) {
        res = create_buffer(c, (VkDeviceSize)initSize,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, &c->initStaging);
    }
    if (res != USVK_OK) {
        usvkAssetLoaderFreeBinary(&c->loader, initData);
        return res;
    }
    memcpy(c->initStaging.mapped, initData, initSize);
    usvkAssetLoaderFreeBinary(&c->loader, initData);

    res = create_buffer(c, (VkDeviceSize)c->schedule.scratchBufferSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        false, &c->scratchBuffer);
    if (res != USVK_OK) return res;
    c->aliasableDeviceBytes += c->schedule.scratchBufferSize;

    res = create_buffer(c, sizeof(c->schedule.tensorSizes),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        true, &c->tensorSizesUbo);
    if (res != USVK_OK) return res;
    memcpy(c->tensorSizesUbo.mapped, c->schedule.tensorSizes, sizeof(c->schedule.tensorSizes));

    res = create_buffer(c, (VkDeviceSize)USVK_MLFG_GENERATED_SLOTS * USVK_MLFG_UBO_STRIDE,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, &c->ringUbo);
    if (res != USVK_OK) return res;

    const uint32_t flowW = (c->displayWidth + 7u) / 8u;
    const uint32_t flowH = (c->displayHeight + 7u) / 8u;
    const uint32_t thirdW = (c->displayWidth / 3u) > 0u ? (c->displayWidth / 3u) : 1u;
    const uint32_t thirdH = (c->displayHeight / 3u) > 0u ? (c->displayHeight / 3u) : 1u;
    const VkImageUsageFlags rwUsage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    if ((res = create_image(c, flowW, flowH, VK_FORMAT_R16G16_SFLOAT, rwUsage, false, &c->flow0to05)) != USVK_OK ||
        (res = create_image(c, flowW, flowH, VK_FORMAT_R16G16_SFLOAT, rwUsage, false, &c->flow1to05)) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R16G16_SFLOAT, rwUsage, false, &c->dilatedMv)) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R16G16_SFLOAT, rwUsage, false, &c->prevDilatedMv)) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R16G16_SFLOAT, rwUsage, false, &c->outputMv0to1)) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R32_SFLOAT, rwUsage, false, &c->downscaledDepth)) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R32_SFLOAT, rwUsage, false, &c->prevFrameDepth)) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R32G32_UINT, rwUsage, true, &c->splatted1tX[0])) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R32G32_UINT, rwUsage, true, &c->splatted1tX[1])) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R32G32_UINT, rwUsage, true, &c->splatted0t05[0])) != USVK_OK ||
        (res = create_image(c, thirdW, thirdH, VK_FORMAT_R32G32_UINT, rwUsage, true, &c->splatted0t05[1])) != USVK_OK ||
        (res = create_image(c, c->displayWidth, c->displayHeight, c->colorFormat,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            false, &c->frameColor[0])) != USVK_OK ||
        (res = create_image(c, c->displayWidth, c->displayHeight, c->colorFormat,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            false, &c->frameColor[1])) != USVK_OK ||
        (res = create_image(c, 1u, 1u, VK_FORMAT_R8G8_UNORM,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            false, &c->defaultDistortion)) != USVK_OK ||
        (res = create_image(c, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            false, &c->defaultHudless)) != USVK_OK) {
        return res;
    }

    return USVK_OK;
}

static void transition_image(
    VkCommandBuffer cmd,
    VkImage image,
    VkPipelineStageFlags srcStage,
    VkPipelineStageFlags dstStage,
    VkAccessFlags srcAccess,
    VkAccessFlags dstAccess,
    VkImageLayout oldLayout,
    VkImageLayout newLayout)
{
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = srcAccess,
        .dstAccessMask = dstAccess,
        .oldLayout = oldLayout,
        .newLayout = newLayout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }
    };
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0u, 0u, NULL, 0u, NULL, 1u, &b);
}

static void compute_barrier(VkCommandBuffer cmd, VkAccessFlags srcAccess, VkAccessFlags dstAccess)
{
    VkMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = srcAccess,
        .dstAccessMask = dstAccess
    };
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &b, 0u, NULL, 0u, NULL);
}

static void ensure_initialized(UsVkMlfgContext *c, VkCommandBuffer cmd)
{
    if (c->initUploaded)
        return;

    VkBufferCopy copy = { 0u, 0u, (VkDeviceSize)USVK_MLFG_INIT_BYTES };
    vkCmdCopyBuffer(cmd, c->initStaging.buffer, c->initBuffer.buffer, 1u, &copy);

    VkBufferMemoryBarrier bb = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = c->initBuffer.buffer,
        .offset = 0u,
        .size = VK_WHOLE_SIZE
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, NULL, 1u, &bb, 0u, NULL);

    UsVkMlfgImage *const imgs[] = {
        &c->flow0to05, &c->flow1to05, &c->dilatedMv, &c->prevDilatedMv,
        &c->outputMv0to1, &c->downscaledDepth, &c->prevFrameDepth,
        &c->splatted1tX[0], &c->splatted1tX[1], &c->splatted0t05[0], &c->splatted0t05[1],
        &c->frameColor[0], &c->frameColor[1], &c->defaultDistortion, &c->defaultHudless
    };
    VkImageMemoryBarrier bars[15];
    for (uint32_t i = 0u; i < 15u; ++i) {
        memset(&bars[i], 0, sizeof(bars[i]));
        bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bars[i].srcAccessMask = 0u;
        bars[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[i].image = imgs[i]->image;
        bars[i].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, NULL, 0u, NULL, 15u, bars);

    const VkClearColorValue zeroFloat = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } };
    const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    UsVkMlfgImage *const zeroImgs[] = {
        &c->prevDilatedMv, &c->prevFrameDepth, &c->frameColor[0], &c->frameColor[1],
        &c->defaultDistortion, &c->defaultHudless
    };
    for (uint32_t i = 0u; i < 6u; ++i) {
        transition_image(cmd, zeroImgs[i]->image,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0u, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vkCmdClearColorImage(cmd, zeroImgs[i]->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &zeroFloat, 1u, &range);
        transition_image(cmd, zeroImgs[i]->image,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    }

    c->initUploaded = true;
}

static void clear_r64_splat_image(VkCommandBuffer cmd, const UsVkMlfgImage *img)
{
    const VkClearColorValue zeroUint = { .uint32 = { 0u, 0u, 0u, 0u } };
    const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    transition_image(cmd, img->image,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdClearColorImage(cmd, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroUint, 1u, &range);
    transition_image(cmd, img->image,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
}

static void write_img_desc(
    VkWriteDescriptorSet *w,
    VkDescriptorImageInfo *info,
    VkDescriptorSet set,
    uint32_t binding,
    VkDescriptorType type,
    VkImageView view,
    VkSampler sampler)
{
    memset(info, 0, sizeof(*info));
    info->sampler = sampler;
    info->imageView = view;
    info->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    memset(w, 0, sizeof(*w));
    w->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w->dstSet = set;
    w->dstBinding = binding;
    w->descriptorCount = 1u;
    w->descriptorType = type;
    w->pImageInfo = info;
}

static void write_buf_desc(
    VkWriteDescriptorSet *w,
    VkDescriptorBufferInfo *info,
    VkDescriptorSet set,
    uint32_t binding,
    VkDescriptorType type,
    VkBuffer buffer,
    VkDeviceSize offset,
    VkDeviceSize range)
{
    memset(info, 0, sizeof(*info));
    info->buffer = buffer;
    info->offset = offset;
    info->range = range;
    memset(w, 0, sizeof(*w));
    w->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w->dstSet = set;
    w->dstBinding = binding;
    w->descriptorCount = 1u;
    w->descriptorType = type;
    w->pBufferInfo = info;
}

UsVkResult usvkMlfgCreate(
    const UsVkFrameGenCreateInfo *info,
    UsVkMlfgContext **outContext)
{
    if (!info || !outContext || info->physicalDevice == VK_NULL_HANDLE ||
        info->device == VK_NULL_HANDLE || info->displayWidth == 0u ||
        info->displayHeight == 0u || info->maxRenderWidth == 0u ||
        info->maxRenderHeight == 0u || info->colorFormat == VK_FORMAT_UNDEFINED)
        return USVK_ERROR_INVALID_ARGUMENT;

    *outContext = NULL;
    if (!info->assetLoader || !info->assetLoader->readBinary || !info->assetLoader->fileExists)
        return USVK_ERROR_MISSING_ASSETS;

    UsVkInstalledAssets assets;
    usvkProbeInstalledAssets(info->assetLoader, &assets);
    if (!assets.hasFsr4MlfgAssets) {
        usvkFrameGenSetError(info, "its files in fsr4_mlfg_shaders are missing");
        return USVK_ERROR_MISSING_ASSETS;
    }

    if (!check_caps_for_mlfg(info->physicalDevice)) {
        usvkFrameGenSetError(info, "this GPU lacks the integer or cooperative matrix features it needs");
        return USVK_ERROR_INCOMPATIBLE_DEVICE;
    }

    UsVkMlfgContext *c = (UsVkMlfgContext *)calloc(1u, sizeof(*c));
    if (!c)
        return USVK_ERROR_OUT_OF_MEMORY;

    c->physicalDevice = info->physicalDevice;
    c->device = info->device;
    vkGetPhysicalDeviceMemoryProperties(c->physicalDevice, &c->memProps);
    c->maxRenderWidth = info->maxRenderWidth;
    c->maxRenderHeight = info->maxRenderHeight;
    c->displayWidth = info->displayWidth;
    c->displayHeight = info->displayHeight;
    c->colorFormat = info->colorFormat;
    c->createFlags = info->flags;
    c->use8k = (info->displayWidth > 3840u || info->displayHeight > 2160u);
    c->depthInverted = (info->flags & USVK_FRAMEGEN_FLAG_DEPTH_INVERTED) != 0u;
    c->displayResMv = (info->flags & USVK_FRAMEGEN_FLAG_DISPLAY_RES_MOTION_VECTORS) != 0u;
    c->mvJitterCancel = (info->flags & USVK_FRAMEGEN_FLAG_MV_JITTER_CANCELLATION) != 0u;
    c->loader = *info->assetLoader;
    c->createInfo = info;

    usvkMlfgComputeSchedule(c->displayWidth, c->displayHeight, c->use8k, &c->schedule);

    UsVkResult res = create_internal_resources(c);
    if (res == USVK_OK)
        res = create_layouts_and_pipelines(c);
    c->createInfo = NULL;

    if (res != USVK_OK) {
        usvkMlfgDestroy(c);
        return res;
    }

    *outContext = c;
    return USVK_OK;
}

UsVkResult usvkMlfgPrepare(
    UsVkMlfgContext *c,
    const UsVkFrameGenPrepareDesc *desc)
{
    if (!c || !desc || desc->commandBuffer == VK_NULL_HANDLE ||
        desc->color.image == VK_NULL_HANDLE ||
        desc->depth.image == VK_NULL_HANDLE || desc->motionVectors.image == VK_NULL_HANDLE ||
        desc->renderWidth == 0u || desc->renderHeight == 0u)
        return USVK_ERROR_INVALID_ARGUMENT;

    const VkCommandBuffer cmd = desc->commandBuffer;
    ensure_initialized(c, cmd);
    c->frame++;
    retire_external_views(c);

    const uint32_t slot = (uint32_t)(desc->frameIndex & (USVK_MLFG_RING_SLOTS - 1u));
    const uint32_t splatSlot = (uint32_t)(desc->frameIndex & 1u);
    const VkDeviceSize ringBase = (VkDeviceSize)slot * USVK_MLFG_UBO_STRIDE;
    uint8_t *const uboBase = (uint8_t *)c->ringUbo.mapped + ringBase;

    c->prepared = true;
    c->preparedFrameId = desc->frameIndex;
    c->preparedRenderW = desc->renderWidth;
    c->preparedRenderH = desc->renderHeight;

    /* Compute M0 (nextFromCurr) & M1 (prevFromCurr) RowMajor matrices. */
    float currVp[16], invCurrVp[16];
    build_row_major_view_proj(desc, c->displayWidth, c->displayHeight, c->depthInverted, currVp);
    const bool invOk = mat4_inverse(currVp, invCurrVp);

    UsVkMlfgFwdMvCB fwdCb;
    memset(&fwdCb, 0, sizeof(fwdCb));
    fwdCb.displaySize[0] = c->displayWidth;
    fwdCb.displaySize[1] = c->displayHeight;
    if (desc->reset || !c->hasPrevCamera || !invOk) {
        mat4_identity(fwdCb.matNextFromCurr);
        mat4_identity(fwdCb.matPrevFromCurr);
    } else {
        mat4_mul(invCurrVp, c->prevViewProj, fwdCb.matPrevFromCurr);
        mat4_mul(c->invPrevViewProj, currVp, fwdCb.matNextFromCurr);
    }
    if (invOk) {
        memcpy(c->prevViewProj, currVp, sizeof(currVp));
        memcpy(c->invPrevViewProj, invCurrVp, sizeof(invCurrVp));
        c->hasPrevCamera = true;
    } else {
        c->hasPrevCamera = false;
    }

    const uint32_t thirdW = c->dilatedMv.width;
    const uint32_t thirdH = c->dilatedMv.height;
    const uint32_t gx3 = (thirdW + 7u) / 8u;
    const uint32_t gy3 = (thirdH + 7u) / 8u;

    /* Populate UBO sub-slices at 256-byte offsets inside ring slot:
     * +0x000: DilateCB, +0x100: Splat0, +0x200: FwdMv. The dispatch fills the rest of its own slot. */
    UsVkMlfgDilateCB dilateCb = {
        .motionVectorJitterCancellation = {
            c->mvJitterCancel ? desc->jitterOffsetX : 0.0f,
            c->mvJitterCancel ? desc->jitterOffsetY : 0.0f
        },
        .renderSize = { (int32_t)desc->renderWidth, (int32_t)desc->renderHeight },
        .displaySize = { (int32_t)c->displayWidth, (int32_t)c->displayHeight },
        .dispatchSize = { (int32_t)thirdW, (int32_t)thirdH },
        .motionVectorScale = { desc->motionVectorScaleX, desc->motionVectorScaleY },
        .generationRectMinUV = { 0.0f, 0.0f },
        .generationRectMaxUV = { 1.0f, 1.0f },
        .depthInverted = c->depthInverted ? 1u : 0u,
        .pad1 = 0u,
        .colorRectMinUV = { 0.0f, 0.0f },
        .colorRectMaxUV = { 1.0f, 1.0f }
    };
    UsVkMlfgSplattingCB splat0Cb = {
        .dstSize = { (int32_t)thirdW, (int32_t)thirdH },
        .renderSize = { (int32_t)desc->renderWidth, (int32_t)desc->renderHeight },
        .projAmount = 1.0f,
        .flowIsUv = 0,
        .generationRectMinUV = { 0.0f, 0.0f },
        .generationRectMaxUV = { 1.0f, 1.0f },
        .depthInverted = c->depthInverted ? 1u : 0u,
        .pad = 0u
    };
    memcpy(uboBase + 0x000u, &dilateCb, sizeof(dilateCb));
    memcpy(uboBase + 0x100u, &splat0Cb, sizeof(splat0Cb));
    memcpy(uboBase + 0x200u, &fwdCb,    sizeof(fwdCb));

    const VkImageView depthView = get_external_view(c, desc->depth.image, desc->depth.format);
    const VkImageView mvView = get_external_view(c, desc->motionVectors.image, desc->motionVectors.format);
    if (depthView == VK_NULL_HANDLE || mvView == VK_NULL_HANDLE)
        return USVK_ERROR_VULKAN;

    if (desc->depth.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->depth.image,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            desc->depth.layout, VK_IMAGE_LAYOUT_GENERAL);
    }
    if (desc->motionVectors.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->motionVectors.image,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            desc->motionVectors.layout, VK_IMAGE_LAYOUT_GENERAL);
    }

    const UsVkMlfgRingSets *rs = &c->ringSets[slot];
    VkWriteDescriptorSet writes[32];
    VkDescriptorImageInfo imgs[27];
    VkDescriptorBufferInfo bufs[5];
    uint32_t nw = 0u, ni = 0u, nb = 0u;

    /* Dilate */
    write_img_desc(&writes[nw++], &imgs[ni++], rs->dilate, 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  mvView, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->dilate, 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  depthView, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->dilate, 2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->defaultDistortion.view, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->dilate, 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->dilatedMv.view, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->dilate, 129u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->downscaledDepth.view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->dilate, 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->ringUbo.buffer, ringBase + 0x000u, 256u);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->dilate, 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->linearSampler);

    /* Splat0: dilatedMv + downscaledDepth -> splatted1tX[splatSlot] (proj 1.0) */
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat0, 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->dilatedMv.view, c->nearestSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat0, 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->downscaledDepth.view, c->nearestSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat0, 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->splatted1tX[splatSlot].view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->splat0, 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->ringUbo.buffer, ringBase + 0x100u, 256u);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat0, 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->nearestSampler);

    /* ComputeFwdMV: prevDilatedMv + prevFrameDepth + splatted1tX -> outputMv0to1 */
    write_img_desc(&writes[nw++], &imgs[ni++], rs->fwdMv, 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->prevDilatedMv.view, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->fwdMv, 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->prevFrameDepth.view, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->fwdMv, 2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->splatted1tX[splatSlot].altView, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->fwdMv, 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->outputMv0to1.view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->fwdMv, 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->ringUbo.buffer, ringBase + 0x200u, 256u);

    vkUpdateDescriptorSets(c->device, nw, writes, 0u, NULL);

    /* 1. The last frame's depth and motion become the previous ones. Every generated frame reads them. */
    UsVkMlfgImage *const srcImgs[2] = { &c->downscaledDepth, &c->dilatedMv };
    UsVkMlfgImage *const dstImgs[2] = { &c->prevFrameDepth,  &c->prevDilatedMv };
    for (int i = 0; i < 2; ++i) {
        transition_image(cmd, srcImgs[i]->image,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transition_image(cmd, dstImgs[i]->image,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageCopy copy = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
            .extent = { thirdW, thirdH, 1u }
        };
        vkCmdCopyImage(cmd,
            srcImgs[i]->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dstImgs[i]->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1u, &copy);
        transition_image(cmd, srcImgs[i]->image,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        transition_image(cmd, dstImgs[i]->image,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    }

    /* 2. Dilate */
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeDilate);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->plDilate, 0u, 1u, &rs->dilate, 0u, NULL);
    vkCmdDispatch(cmd, gx3, gy3, 1u);
    compute_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

    /* 3. Splatting64 pass 0 (full 1->0 projection for fwd MV disocclusion) */
    clear_r64_splat_image(cmd, &c->splatted1tX[splatSlot]);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeSplat);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->plSplat, 0u, 1u, &rs->splat0, 0u, NULL);
    vkCmdDispatch(cmd, gx3, gy3, 1u);
    compute_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

    /* 4. ComputeFwdMV */
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeFwdMv);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->plFwdMv, 0u, 1u, &rs->fwdMv, 0u, NULL);
    vkCmdDispatch(cmd, gx3, gy3, 1u);
    compute_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

    /* Keep this frame's colour; the next frame needs it as the previous one. */
    c->frameColorIndex ^= 1u;
    const VkImage storedColor = c->frameColor[c->frameColorIndex].image;
    transition_image(cmd, desc->color.image,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        desc->color.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition_image(cmd, storedColor,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    const VkImageCopy colorCopy = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .extent = { c->displayWidth, c->displayHeight, 1u }
    };
    vkCmdCopyImage(cmd, desc->color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        storedColor, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &colorCopy);
    transition_image(cmd, storedColor,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    transition_image(cmd, desc->color.image,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, desc->color.layout);

    /* Restore external depth / MV layouts */
    if (desc->depth.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->depth.image,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, desc->depth.layout);
    }
    if (desc->motionVectors.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->motionVectors.image,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, desc->motionVectors.layout);
    }

    return USVK_OK;
}

UsVkResult usvkMlfgDispatch(
    UsVkMlfgContext *c,
    const UsVkFrameGenDispatchDesc *desc)
{
    if (!c || !desc || desc->commandBuffer == VK_NULL_HANDLE ||
        desc->color.image == VK_NULL_HANDLE || desc->output.image == VK_NULL_HANDLE ||
        desc->displayWidth != c->displayWidth || desc->displayHeight != c->displayHeight)
        return USVK_ERROR_INVALID_ARGUMENT;

    const VkCommandBuffer cmd = desc->commandBuffer;
    ensure_initialized(c, cmd);

    const uint32_t slot = c->generated++ % USVK_MLFG_GENERATED_SLOTS;
    const uint32_t splatSlot = (uint32_t)(desc->frameIndex & 1u);
    const VkDeviceSize ringBase = (VkDeviceSize)slot * USVK_MLFG_UBO_STRIDE;
    uint8_t *const uboBase = (uint8_t *)c->ringUbo.mapped + ringBase;

    const uint32_t renderW = c->prepared ? c->preparedRenderW : c->displayWidth;
    const uint32_t renderH = c->prepared ? c->preparedRenderH : c->displayHeight;

    uint32_t tf = 0u;
    switch (desc->transferFunction) {
    case USVK_FRAMEGEN_TRANSFER_PQ:    tf = 1u; break;
    case USVK_FRAMEGEN_TRANSFER_SCRGB: tf = 2u; break;
    default:                           tf = 0u; break;
    }

    float minLum = desc->minLuminance;
    float maxLum = (desc->maxLuminance > minLum) ? desc->maxLuminance : (minLum + 1.0f);

    float minU = 0.0f, minV = 0.0f, maxU = 1.0f, maxV = 1.0f;
    if (desc->interpolationWidth > 0u && desc->interpolationHeight > 0u) {
        minU = (float)desc->interpolationX / (float)c->displayWidth;
        minV = (float)desc->interpolationY / (float)c->displayHeight;
        maxU = (float)(desc->interpolationX + desc->interpolationWidth) / (float)c->displayWidth;
        maxV = (float)(desc->interpolationY + desc->interpolationHeight) / (float)c->displayHeight;
    }

    UsVkMlfgFrameInterpCB fiCb = {
        .renderSize = { renderW, renderH },
        .displaySize = { c->displayWidth, c->displayHeight },
        .reset = (desc->reset || !c->prepared) ? 1 : 0,
        .backBufferTransferFunction = tf,
        .hudlessAttachedFactor = 0,
        .dispatchFlags = 0,
        .minMaxLuminance = { minLum, maxLum },
        .generationRectMinUV = { minU, minV },
        .generationRectMaxUV = { maxU, maxV },
        .pad1 = { 0u, 0u },
        .debugBarColor = { 0.0f, 0.0f, 0.0f },
        .pad2 = 0u
    };
    memcpy(uboBase + 0x500u, &fiCb, sizeof(fiCb));

    /* AMD always generates the halfway frame. The network does as well at any other point in between. */
    const float phase = desc->interpolationPhase > 0.0f && desc->interpolationPhase < 1.0f
        ? desc->interpolationPhase : 0.5f;
    UsVkMlfgSplattingCB splat1Cb = {
        .dstSize = { (int32_t)c->dilatedMv.width, (int32_t)c->dilatedMv.height },
        .renderSize = { (int32_t)renderW, (int32_t)renderH },
        .projAmount = phase,
        .flowIsUv = 1,
        .generationRectMinUV = { 0.0f, 0.0f },
        .generationRectMaxUV = { 1.0f, 1.0f },
        .depthInverted = c->depthInverted ? 1u : 0u,
        .pad = 0u
    };
    UsVkMlfgSplattingCB splat2Cb = splat1Cb;
    splat2Cb.projAmount = 1.0f - phase;
    splat2Cb.flowIsUv = 0;
    memcpy(uboBase + 0x300u, &splat1Cb, sizeof(splat1Cb));
    memcpy(uboBase + 0x400u, &splat2Cb, sizeof(splat2Cb));

    const VkImageView colorView = get_external_view(c, desc->color.image, desc->color.format);
    const VkImageView outputView = get_external_view(c, desc->output.image, desc->output.format);
    if (colorView == VK_NULL_HANDLE || outputView == VK_NULL_HANDLE)
        return USVK_ERROR_VULKAN;

    if (desc->color.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->color.image,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            desc->color.layout, VK_IMAGE_LAYOUT_GENERAL);
    }
    if (desc->output.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->output.image,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            desc->output.layout, VK_IMAGE_LAYOUT_GENERAL);
    }

    const UsVkMlfgRingSets *rs = &c->ringSets[slot];
    VkWriteDescriptorSet writes[40];
    VkDescriptorImageInfo imgs[32];
    VkDescriptorBufferInfo bufs[10];
    uint32_t nw = 0u, ni = 0u, nb = 0u;

    /* Splat1: outputMv0to1 + prevFrameDepth -> splatted0t05[splatSlot] (proj phase) */
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat1, 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->outputMv0to1.view, c->nearestSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat1, 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->prevFrameDepth.view, c->nearestSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat1, 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->splatted0t05[splatSlot].view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->splat1, 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->ringUbo.buffer, ringBase + 0x300u, 256u);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat1, 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->nearestSampler);

    /* Splat2: dilatedMv + downscaledDepth -> splatted1tX[splatSlot] (proj 1 - phase) */
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat2, 0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->dilatedMv.view, c->nearestSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat2, 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->downscaledDepth.view, c->nearestSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat2, 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->splatted1tX[splatSlot].view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->splat2, 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->ringUbo.buffer, ringBase + 0x400u, 256u);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->splat2, 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->nearestSampler);

    /* Set A (passes 0..151: Flow estimation) */
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiFlow, 0u,   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, c->initBuffer.buffer, 0u, VK_WHOLE_SIZE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->frameColor[c->frameColorIndex ^ 1u].view, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  colorView, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 3u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->defaultDistortion.view, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 4u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->defaultDistortion.view, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 5u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->splatted0t05[splatSlot].altView, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 6u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->splatted1tX[splatSlot].altView, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 7u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->defaultHudless.view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiFlow, 128u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, c->scratchBuffer.buffer, 0u, VK_WHOLE_SIZE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 129u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->flow0to05.view, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 130u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->flow1to05.view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiFlow, 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->ringUbo.buffer, ringBase + 0x500u, 256u);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiFlow, 257u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->tensorSizesUbo.buffer, 0u, VK_WHOLE_SIZE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiFlow, 321u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->nearestSampler);

    /* Set B (passes 152..190: Frame Synthesis -> outputView) */
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiSynth, 0u,   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, c->initBuffer.buffer, 0u, VK_WHOLE_SIZE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->frameColor[c->frameColorIndex ^ 1u].view, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  colorView, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 3u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->flow0to05.view, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 4u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->flow1to05.view, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 5u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->splatted0t05[splatSlot].altView, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 6u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->splatted1tX[splatSlot].altView, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 7u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  c->defaultHudless.view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiSynth, 128u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, c->scratchBuffer.buffer, 0u, VK_WHOLE_SIZE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 129u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  outputView, VK_NULL_HANDLE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 130u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  c->flow1to05.view, VK_NULL_HANDLE);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiSynth, 256u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->ringUbo.buffer, ringBase + 0x500u, 256u);
    write_buf_desc(&writes[nw++], &bufs[nb++], rs->mlfiSynth, 257u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c->tensorSizesUbo.buffer, 0u, VK_WHOLE_SIZE);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 320u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->linearSampler);
    write_img_desc(&writes[nw++], &imgs[ni++], rs->mlfiSynth, 321u, VK_DESCRIPTOR_TYPE_SAMPLER,        VK_NULL_HANDLE, c->nearestSampler);

    vkUpdateDescriptorSets(c->device, nw, writes, 0u, NULL);

    /* Splatting64 pass 1 (previous frame -> phase) */
    clear_r64_splat_image(cmd, &c->splatted0t05[splatSlot]);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeSplat);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->plSplat, 0u, 1u, &rs->splat1, 0u, NULL);
    vkCmdDispatch(cmd, (c->dilatedMv.width + 7u) / 8u, (c->dilatedMv.height + 7u) / 8u, 1u);

    /* Splatting64 pass 2 (this frame -> phase) */
    clear_r64_splat_image(cmd, &c->splatted1tX[splatSlot]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->plSplat, 0u, 1u, &rs->splat2, 0u, NULL);
    vkCmdDispatch(cmd, (c->dilatedMv.width + 7u) / 8u, (c->dilatedMv.height + 7u) / 8u, 1u);

    compute_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

    /* Stage B: ML Optical Flow passes 0..151 */
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->plMlfi, 0u, 1u, &rs->mlfiFlow, 0u, NULL);
    for (uint32_t p = 0u; p <= 151u; ++p) {
        const UsVkMlfgPassDispatch *d = &c->schedule.passes[p];
        if (d->gx == 0u || d->gy == 0u || d->gz == 0u)
            continue;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipePass[p]);
        vkCmdDispatch(cmd, d->gx, d->gy, d->gz);
        compute_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    /* Stage D: ML Frame Synthesis passes 152..190 */
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->plMlfi, 0u, 1u, &rs->mlfiSynth, 0u, NULL);
    for (uint32_t p = 152u; p < USVK_MLFG_PASS_COUNT; ++p) {
        const UsVkMlfgPassDispatch *d = &c->schedule.passes[p];
        if (d->gx == 0u || d->gy == 0u || d->gz == 0u)
            continue;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipePass[p]);
        vkCmdDispatch(cmd, d->gx, d->gy, d->gz);
        if (p + 1u < USVK_MLFG_PASS_COUNT) {
            compute_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    }

    if (desc->color.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->color.image,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, desc->color.layout);
    }
    if (desc->output.layout != VK_IMAGE_LAYOUT_GENERAL) {
        transition_image(cmd, desc->output.image,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, desc->output.layout);
    }

    return USVK_OK;
}

UsVkResult usvkMlfgGetMemoryUsage(
    const UsVkMlfgContext *c,
    uint64_t *outTotalBytes,
    uint64_t *outAliasableBytes)
{
    if (!c || (!outTotalBytes && !outAliasableBytes))
        return USVK_ERROR_INVALID_ARGUMENT;
    if (outTotalBytes)
        *outTotalBytes = c->totalDeviceBytes;
    if (outAliasableBytes)
        *outAliasableBytes = c->aliasableDeviceBytes;
    return USVK_OK;
}

void usvkMlfgDestroy(UsVkMlfgContext *c)
{
    if (!c)
        return;

    const VkDevice dev = c->device;
    if (dev != VK_NULL_HANDLE) {
        for (uint32_t i = 0u; i < c->extViewCount; ++i) {
            if (c->extViews[i].view != VK_NULL_HANDLE)
                vkDestroyImageView(dev, c->extViews[i].view, NULL);
        }

        destroy_image(c, &c->flow0to05);
        destroy_image(c, &c->flow1to05);
        destroy_image(c, &c->dilatedMv);
        destroy_image(c, &c->prevDilatedMv);
        destroy_image(c, &c->outputMv0to1);
        destroy_image(c, &c->downscaledDepth);
        destroy_image(c, &c->prevFrameDepth);
        destroy_image(c, &c->splatted1tX[0]);
        destroy_image(c, &c->splatted1tX[1]);
        destroy_image(c, &c->splatted0t05[0]);
        destroy_image(c, &c->splatted0t05[1]);
        destroy_image(c, &c->frameColor[0]);
        destroy_image(c, &c->frameColor[1]);
        destroy_image(c, &c->defaultDistortion);
        destroy_image(c, &c->defaultHudless);

        destroy_buffer(c, &c->initBuffer);
        destroy_buffer(c, &c->initStaging);
        destroy_buffer(c, &c->scratchBuffer);
        destroy_buffer(c, &c->tensorSizesUbo);
        destroy_buffer(c, &c->ringUbo);

        for (uint32_t p = 0u; p < USVK_MLFG_PASS_COUNT; ++p) {
            if (c->pipePass[p] != VK_NULL_HANDLE)
                vkDestroyPipeline(dev, c->pipePass[p], NULL);
        }
        if (c->pipeDilate != VK_NULL_HANDLE) vkDestroyPipeline(dev, c->pipeDilate, NULL);
        if (c->pipeSplat != VK_NULL_HANDLE)  vkDestroyPipeline(dev, c->pipeSplat, NULL);
        if (c->pipeFwdMv != VK_NULL_HANDLE)  vkDestroyPipeline(dev, c->pipeFwdMv, NULL);

        if (c->plDilate != VK_NULL_HANDLE)   vkDestroyPipelineLayout(dev, c->plDilate, NULL);
        if (c->plSplat != VK_NULL_HANDLE)    vkDestroyPipelineLayout(dev, c->plSplat, NULL);
        if (c->plFwdMv != VK_NULL_HANDLE)    vkDestroyPipelineLayout(dev, c->plFwdMv, NULL);
        if (c->plMlfi != VK_NULL_HANDLE)     vkDestroyPipelineLayout(dev, c->plMlfi, NULL);

        if (c->dslDilate != VK_NULL_HANDLE)  vkDestroyDescriptorSetLayout(dev, c->dslDilate, NULL);
        if (c->dslSplat != VK_NULL_HANDLE)   vkDestroyDescriptorSetLayout(dev, c->dslSplat, NULL);
        if (c->dslFwdMv != VK_NULL_HANDLE)   vkDestroyDescriptorSetLayout(dev, c->dslFwdMv, NULL);
        if (c->dslMlfi != VK_NULL_HANDLE)    vkDestroyDescriptorSetLayout(dev, c->dslMlfi, NULL);

        if (c->descPool != VK_NULL_HANDLE)   vkDestroyDescriptorPool(dev, c->descPool, NULL);
        if (c->linearSampler != VK_NULL_HANDLE)  vkDestroySampler(dev, c->linearSampler, NULL);
        if (c->nearestSampler != VK_NULL_HANDLE) vkDestroySampler(dev, c->nearestSampler, NULL);
    }

    free(c);
}
