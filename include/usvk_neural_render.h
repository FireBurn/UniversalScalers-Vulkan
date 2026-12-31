/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Orthogonal post-tone-mapping Neural Rendering (DLSS 5 NR) Vulkan API.
 */

#ifndef USVK_NEURAL_RENDER_H
#define USVK_NEURAL_RENDER_H

#include "usvk_capabilities.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkNrContext UsVkNrContext;

typedef struct UsVkNrCapabilities {
    UsVkNrTier recommendedTier;
    bool supportsCoopMatFp8;
    bool supportsCoopMatFp16;
    bool supportsWave32SwMma;
    char reason[256];
    bool supportsCoopMatRows64;
    uint32_t reserved[16];
} UsVkNrCapabilities;

typedef struct UsVkNrCreateInfo {
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue queue;
    uint32_t queueFamilyIndex;
    uint32_t displayWidth;
    uint32_t displayHeight;
    UsVkNrModeId model;
    UsVkNrTier preferredTier;
    float modelScale;
    bool enableTemporal;
    bool enableBufferDeviceAddress;
    const char *modelDir;
    const char *shaderDir;
    const UsVkAssetLoader *assetLoader;
    /* Optional: the Vulkan to use, with `instance`. Without getInstanceProcAddr, the system loader has the functions of
     * the instance; without either, all of them. A library built with USVK_NO_LOADER needs getInstanceProcAddr. */
    PFN_vkGetInstanceProcAddr getInstanceProcAddr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr;
    uint32_t reserved[12];
} UsVkNrCreateInfo;

typedef struct UsVkNrDispatchDesc {
    VkCommandBuffer commandBuffer;
    VkImage colorInput;
    VkImageView colorInputView;
    VkImageLayout inputLayout;
    VkImage colorOutput;
    VkImageView colorOutputView;
    VkImageLayout outputLayout;
    bool inputIsLinear;

    VkImage motionImage;
    VkFormat motionFormat;
    uint32_t motionWidth;
    uint32_t motionHeight;
    VkImageLayout motionLayout;
    float motionScaleX;
    float motionScaleY;

    VkImage depthImage;
    VkFormat depthFormat;
    VkImageLayout depthLayout;
    bool depthInverted;

    float intensity;
    UsVkNrStyle style;
    bool useTemporal;
    bool reset;

    /* Full size of motionImage when motionWidth/Height cover only its top-left
     * part. Zero: the same size. colorInput may likewise be larger than the
     * display size given at creation; only its top-left part is read. */
    uint32_t motionTextureWidth;
    uint32_t motionTextureHeight;

    /* Color value that corresponds to SDR white, e.g. peak nits / 80 for a
     * scRGB frame. Zero: 1.0. Brighter values are preserved in the output. */
    float whiteLevel;
    uint32_t reserved[16];
} UsVkNrDispatchDesc;

const char *usvkNrGetTierName(UsVkNrTier tier);

UsVkResult usvkNrQueryCapabilities(
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    UsVkNrCapabilities *outCapabilities);

/* The same through the caller's own Vulkan, which a library built with USVK_NO_LOADER needs. */
UsVkResult usvkNrQueryCapabilitiesVia(
    PFN_vkGetInstanceProcAddr getInstanceProcAddr,
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    UsVkNrCapabilities *outCapabilities);

UsVkResult usvkNrCreate(
    const UsVkNrCreateInfo *info,
    UsVkNrContext **outContext,
    char *outError,
    uint32_t outErrorSize);

UsVkResult usvkNrDispatch(
    UsVkNrContext *context,
    const UsVkNrDispatchDesc *desc);

UsVkNrTier usvkNrGetActiveTier(const UsVkNrContext *context);
void usvkNrGetModelExtent(const UsVkNrContext *context, uint32_t *outWidth, uint32_t *outHeight);
float usvkNrGetLastGpuMs(const UsVkNrContext *context);
void usvkNrDestroy(UsVkNrContext *context);

#ifdef __cplusplus
}
#endif

#endif /* USVK_NEURAL_RENDER_H */
