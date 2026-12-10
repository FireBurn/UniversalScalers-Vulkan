/*
 * Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
 * Copyright (c) 2026 Q2RTX FSR Vulkan contributors
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef FFX_VK_SGSR2_H
#define FFX_VK_SGSR2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "internal/usvk_backend_common.h"

#if defined(__cplusplus)
extern "C" {
#endif

typedef struct FfxVkSgsr2Context FfxVkSgsr2Context;

typedef struct FfxVkSgsr2CreateInfo {
    uint32_t structSize;
    FfxVkPortableDeviceInfo deviceInfo;
    FfxVkPortableExtent2D maxRenderSize;
    FfxVkPortableExtent2D maxDisplaySize;
    VkBool32 depthInverted;
} FfxVkSgsr2CreateInfo;

typedef struct FfxVkSgsr2DispatchInfo {
    uint32_t structSize;
    VkCommandBuffer commandBuffer;
    FfxVkPortableImage color;
    FfxVkPortableImage depth;
    FfxVkPortableImage motionVectors;
    FfxVkPortableImage output;
    FfxVkPortableExtent2D renderSize;
    FfxVkPortableExtent2D displaySize;
    FfxVkPortableFloat2 jitterOffset;
    FfxVkPortableFloat2 motionVectorScale;
    float preExposure;
    float cameraNear;
    float cameraFar;
    float cameraFovHorizontalRadians;
    float minLerpContribution;
    VkBool32 reset;
    VkBool32 sameCameraFrame;
} FfxVkSgsr2DispatchInfo;

FfxVkPortableResult ffxVkSgsr2Create(
    const FfxVkSgsr2CreateInfo *createInfo,
    FfxVkSgsr2Context **outContext);

FfxVkPortableResult ffxVkSgsr2Dispatch(
    FfxVkSgsr2Context *context,
    const FfxVkSgsr2DispatchInfo *dispatchInfo);

void ffxVkSgsr2Destroy(FfxVkSgsr2Context *context);

#if defined(__cplusplus)
}
#endif

#endif /* FFX_VK_SGSR2_H */
