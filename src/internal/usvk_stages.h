/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Lets usvk_upscale_quality save what each stage of a network wrote, to find
 * the first one that goes wrong on a card. Unused outside that test.
 */

#ifndef USVK_STAGES_H
#define USVK_STAGES_H

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkStageData {
    const char *name;
    uint32_t stage;
    VkFormat format; /* of the elements, for a buffer */
    VkBuffer buffer; /* or an image, in the general layout */
    VkDeviceSize size;
    VkImage image;
    uint32_t width;
    uint32_t height;
} UsVkStageData;

typedef void (*UsVkStageHook)(VkCommandBuffer commandBuffer, const UsVkStageData *data);

/* Set it before creating the upscaler. */
extern UsVkStageHook usvkStageHook;

#ifdef __cplusplus
}
#endif

#endif /* USVK_STAGES_H */
