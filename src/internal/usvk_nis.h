/*
 * The MIT License(MIT)
 *
 * Copyright(c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Copyright(c) 2026 Q2RTX FSR Vulkan contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef FFX_VK_NIS_H
#define FFX_VK_NIS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "internal/usvk_backend_common.h"

#if defined(__cplusplus)
extern "C" {
#endif

typedef struct FfxVkNisContext FfxVkNisContext;

typedef struct FfxVkNisCreateInfo {
    uint32_t structSize;
    FfxVkPortableDeviceInfo deviceInfo;
    FfxVkPortableExtent2D maxRenderSize;
    FfxVkPortableExtent2D maxDisplaySize;
    VkBool32 hdrLinear;
} FfxVkNisCreateInfo;

typedef struct FfxVkNisDispatchInfo {
    uint32_t structSize;
    VkCommandBuffer commandBuffer;
    FfxVkPortableImage color;
    FfxVkPortableImage output;
    FfxVkPortableExtent2D renderSize;
    FfxVkPortableExtent2D displaySize;
    float sharpness;
    float preExposure;
} FfxVkNisDispatchInfo;

FfxVkPortableResult ffxVkNisCreate(
    const FfxVkNisCreateInfo *createInfo,
    FfxVkNisContext **outContext);

FfxVkPortableResult ffxVkNisDispatch(
    FfxVkNisContext *context,
    const FfxVkNisDispatchInfo *dispatchInfo);

void ffxVkNisDestroy(FfxVkNisContext *context);

#if defined(__cplusplus)
}
#endif

#endif /* FFX_VK_NIS_H */
