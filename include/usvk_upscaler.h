/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Unified Vulkan super-resolution upscaler API owning FSR 3.1.6, FSR 4.1.2,
 * XeSS 2.0.2 (DP4a U-Net & spatial), DLSS 4 and 4.5, DLSS 5, Arm ASR, FSR 1,
 * Qualcomm SGSR 1 and 2, and NVIDIA Image Scaling v1.0.3 behind one lifecycle.
 */

#ifndef USVK_UPSCALER_H
#define USVK_UPSCALER_H

#include "usvk_capabilities.h"
#include "usvk_fsr4.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkUpscalerContext UsVkUpscalerContext;

/* The largest useful UsVkUpscalerCreateInfo::frameSlots. Frame generators take 4 frames in flight, always. */
#define USVK_MAX_FRAME_SLOTS 8u

enum {
    USVK_UPSCALER_FLAG_HDR_INPUT = 1u << 0,
    USVK_UPSCALER_FLAG_INVERTED_DEPTH = 1u << 1,
    USVK_UPSCALER_FLAG_INFINITE_DEPTH = 1u << 2,
    USVK_UPSCALER_FLAG_AUTO_EXPOSURE = 1u << 3,
    USVK_UPSCALER_FLAG_ENABLE_SHARPENING = 1u << 4,
    USVK_UPSCALER_FLAG_DEBUG_CHECKING = 1u << 5,
    /* USVK_STAGE_AFTER_TONE_MAPPING: the color is sRGB-encoded, not linear. */
    USVK_UPSCALER_FLAG_ENCODED_COLOR = 1u << 6
};

/* What UsVkUpscalerStatus::traits says about the scaler that runs. It needs no other inputs. */
enum {
    USVK_TRAIT_MOTION_VECTORS = 1u << 0,
    USVK_TRAIT_DEVICE_DEPTH = 1u << 1, /* UsVkUpscalerDispatchDesc::depth is the depth buffer */
    USVK_TRAIT_VIEW_DEPTH = 1u << 2,   /* or the distance in front of the camera */
    USVK_TRAIT_REACTIVE_MASKS = 1u << 3,
    USVK_TRAIT_JITTER = 1u << 4,       /* render with usvkUpscalerGetJitterOffset; without this, do not move the camera */
    USVK_TRAIT_KEEPS_HISTORY_ON_RESIZE = 1u << 5 /* no reset if only renderSize changes */
};

typedef struct UsVkUpscalerCreateInfo {
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue graphicsQueue;
    uint32_t queueFamilyIndex;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr; /* optional: see getInstanceProcAddr */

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
    /* How many frames you may have in flight at once. 0 is 3, and more than USVK_MAX_FRAME_SLOTS counts as that. Some
     * scalers take memory for each, so ask for no more than you use. */
    uint32_t frameSlots;

    /* Optional VFS/disk asset loader for FSR 4.1.2, XeSS U-Net, and the DLSS 4 model. */
    const UsVkAssetLoader *assetLoader;
    /* Optional pre-queried effective capabilities; NULL auto-probes physicalDevice. */
    const UsVkGpuCapabilities *capabilities;
    /* Optional: replaces scaler, quality, the variants and useReactiveMask above. Choices that do not work here
     * become Auto, and UsVkUpscalerStatus::reason says so. */
    const UsVkSettings *settings;
    /* Optional: gets the reason if creation fails. */
    char *errorText;
    uint32_t errorTextSize;
    /* Optional: the Vulkan to use, with `instance`. Without getInstanceProcAddr, the system loader has the functions of
     * the instance; without either, all of them. A library built with USVK_NO_LOADER needs getInstanceProcAddr. */
    PFN_vkGetInstanceProcAddr getInstanceProcAddr;
    uint32_t reserved[8];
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
    /* USVK_STAGE_AFTER_TONE_MAPPING: the color of SDR white, such as peak nits / 80 for scRGB. Zero: 1. */
    float whiteLevel;
    /* Optional: replaces sharpness, and has the other values that can change from frame to frame. */
    const UsVkSettings *settings;
    /* Optional: gets the reason if the dispatch fails, and is empty if it does not. */
    char *errorText;
    uint32_t errorTextSize;
    uint32_t reserved[10];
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
    uint32_t traits; /* USVK_TRAIT_... */
    uint32_t reserved[15];
} UsVkUpscalerStatus;

/* What to tell the library about a picture made for a surface format. */
typedef struct UsVkColorDescription {
    bool hdr;
    bool linear;            /* what a shader reads is linear, as from any sRGB format */
    uint32_t upscalerFlags; /* add to UsVkUpscalerCreateInfo::flags, for a scaler after tone mapping */
    uint32_t frameGenFlags; /* add to UsVkFrameGenCreateInfo::flags */
    UsVkFrameGenTransferFunction transferFunction;
    float maxLuminance;     /* for frame generation, if the display does not say */
    uint32_t reserved[10];
} UsVkColorDescription;

void usvkDescribeColor(VkFormat format, VkColorSpaceKHR colorSpace, UsVkColorDescription *outDescription);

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

/* For USVK_STAGE_BEFORE_TONE_MAPPING, color has renderSize and output has outputSize. After tone mapping both have
 * outputSize and may be the same image, and renderSize is that of the motion vectors. */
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
