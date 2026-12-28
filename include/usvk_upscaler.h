/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Unified Vulkan super-resolution upscaler API owning FSR 3.1.6, FSR 4.1.2,
 * XeSS 2.0.2 (DP4a U-Net & spatial), DLSS 4 (model K),
 * Qualcomm SGSR2, and NVIDIA Image Scaling v1.0.3 behind one lifecycle.
 */

#ifndef USVK_UPSCALER_H
#define USVK_UPSCALER_H

#include "usvk_capabilities.h"
#include "usvk_fsr4.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkUpscalerContext UsVkUpscalerContext;

enum {
    USVK_UPSCALER_FLAG_HDR_INPUT = 1u << 0,
    USVK_UPSCALER_FLAG_INVERTED_DEPTH = 1u << 1,
    USVK_UPSCALER_FLAG_INFINITE_DEPTH = 1u << 2,
    USVK_UPSCALER_FLAG_AUTO_EXPOSURE = 1u << 3,
    USVK_UPSCALER_FLAG_ENABLE_SHARPENING = 1u << 4,
    USVK_UPSCALER_FLAG_DEBUG_CHECKING = 1u << 5
};

typedef struct UsVkUpscalerCreateInfo {
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue graphicsQueue;
    uint32_t queueFamilyIndex;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr;

    UsVkScalerId scaler;
    UsVkQualityPreset quality;
    UsVkExtent2D maxRenderExtent;
    UsVkExtent2D maxOutputExtent;
    VkFormat colorFormat;
    unsigned flags;

    UsVkFsr4Variant fsr4Variant;
    UsVkXessVariant xessVariant;
    UsVkDlssBackend dlssBackend;
    UsVkDlssPreset dlssPreset;
    bool useReactiveMask;
    uint32_t frameSlots;

    /* Optional VFS/disk asset loader for FSR 4.1.2, XeSS U-Net, and the DLSS 4 model. */
    const UsVkAssetLoader *assetLoader;
    /* Optional pre-queried effective capabilities; NULL auto-probes physicalDevice. */
    const UsVkGpuCapabilities *capabilities;
    uint32_t reserved[16];
} UsVkUpscalerCreateInfo;

typedef struct UsVkUpscalerDispatchDesc {
    VkCommandBuffer commandBuffer;
    UsVkImage color;
    UsVkImage depth;
    UsVkImage motionVectors;
    UsVkImage exposure;
    UsVkImage reactiveMask;
    UsVkImage transparencyAndComposition;
    UsVkImage output;

    UsVkExtent2D renderSize;
    UsVkExtent2D outputSize;
    UsVkFloat2 jitterOffset;
    UsVkFloat2 motionVectorScale;
    float cameraNear;
    float cameraFar;
    float cameraFovVerticalRadians;
    float viewSpaceToMeters;
    float frameTimeMilliseconds;
    float preExposure;
    float sharpness;
    bool reset;
    uint64_t frameIndex;
    uint32_t frameSlot;
    uint32_t reserved[16];
} UsVkUpscalerDispatchDesc;

typedef struct UsVkUpscalerStatus {
    UsVkScalerId requestedScaler;
    UsVkScalerId activeScaler;
    UsVkFsr4Variant resolvedFsr4Variant;
    UsVkXessVariant resolvedXessVariant;
    UsVkDlssBackend resolvedDlssBackend;
    bool ready;
    bool usedFallback;
    char reason[160];
    uint32_t reserved[16];
} UsVkUpscalerStatus;

bool usvkUpscalerGetExactRenderExtent(
    UsVkScalerId scaler,
    UsVkQualityPreset quality,
    float customScale,
    UsVkExtent2D outputExtent,
    UsVkExtent2D *outRenderExtent);

int32_t usvkUpscalerGetJitterPhaseCount(
    UsVkScalerId scaler,
    uint32_t renderWidth,
    uint32_t outputWidth);

UsVkResult usvkUpscalerGetJitterOffset(
    int32_t index,
    int32_t phaseCount,
    float *outX,
    float *outY);

float usvkCalculateDrsScale(
    float currentFrameTimeMs,
    float targetFrameTimeMs,
    float currentScale,
    float minScale,
    float maxScale);

UsVkResult usvkUpscalerCreate(
    const UsVkUpscalerCreateInfo *info,
    UsVkUpscalerContext **outContext);

UsVkResult usvkUpscalerDispatch(
    UsVkUpscalerContext *context,
    const UsVkUpscalerDispatchDesc *desc);

UsVkResult usvkUpscalerRetireFrame(
    UsVkUpscalerContext *context,
    uint64_t completedFrameIndex);

UsVkResult usvkUpscalerGetStatus(
    const UsVkUpscalerContext *context,
    UsVkUpscalerStatus *outStatus);

UsVkResult usvkUpscalerGetMemoryUsage(
    const UsVkUpscalerContext *context,
    uint64_t *outDeviceBytes,
    uint64_t *outHostBytes);

void usvkUpscalerDestroy(UsVkUpscalerContext *context);

#ifdef __cplusplus
}
#endif

#endif /* USVK_UPSCALER_H */
