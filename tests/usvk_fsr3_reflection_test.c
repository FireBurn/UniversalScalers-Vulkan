/*
 * Copyright (c) 2026 Q2RTX FSR Vulkan contributors
 * SPDX-License-Identifier: MIT
 */

#include "internal/usvk_fsr3_bundle.h"
#include "internal/usvk_fsr3_reflection.h"
#include "shaders/fsr3_framegen_spv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare_binding(const void* left, const void* right)
{
    const FfxVkFsr3_3_1_5DescriptorBinding* a = left;
    const FfxVkFsr3_3_1_5DescriptorBinding* b = right;
    return (a->binding > b->binding) - (a->binding < b->binding);
}

int main(void)
{
    static const uint32_t mainEntryPointSpirv[] = {
        0x07230203u, 0x00010000u, 0u, 2u, 0u,
        (uint32_t)((5u << 16u) | 15u), 5u, 1u, 0x6e69616du, 0u
    };
    static const uint32_t twoComputeEntryPointsSpirv[] = {
        0x07230203u, 0x00010000u, 0u, 3u, 0u,
        (uint32_t)((5u << 16u) | 15u), 5u, 1u, 0x6e69616du, 0u,
        (uint32_t)((4u << 16u) | 15u), 5u, 2u, 0x5343u
    };
    char entryPoint[64];
    const uint32_t* words;
    size_t wordCount;
    uint32_t count = 0;
    uint32_t shortCount = 1;
    FfxVkFsr3_3_1_5DescriptorBinding bindings[16];
    FfxVkFsr3_3_1_5DescriptorBinding shortOutput = {.binding = 0xdeadbeefu};
    int foundColor = 0;
    int foundDepth = 0;
    int foundCb = 0;
    const uint32_t* fiWords = FFX_VK_FSR3_3_1_6_FSR3_3_1_6_FI_FFX_FRAMEINTERPOLATION_SETUP;
    const size_t fiWordCount = sizeof(FFX_VK_FSR3_3_1_6_FSR3_3_1_6_FI_FFX_FRAMEINTERPOLATION_SETUP) / sizeof(uint32_t);
    uint32_t fiCount = 16u;
    FfxVkFsr3_3_1_5DescriptorBinding fiBindings[16];
    int foundCounterUav = 0;

    if (ffxVkFsr3_3_1_5ReflectComputeEntryPoint(mainEntryPointSpirv,
                                                 sizeof(mainEntryPointSpirv) / sizeof(mainEntryPointSpirv[0]),
                                                 entryPoint) != FFX_VK_PORTABLE_OK ||
        strcmp(entryPoint, "main") != 0 ||
        ffxVkFsr3_3_1_5ReflectComputeEntryPoint(twoComputeEntryPointsSpirv,
                                                 sizeof(twoComputeEntryPointsSpirv) /
                                                     sizeof(twoComputeEntryPointsSpirv[0]),
                                                 entryPoint) != FFX_VK_PORTABLE_ERROR_UNSUPPORTED)
        return 1;

    if (ffxVkFsr3_3_1_5GetEmbeddedModule(0u, 7u, &words, &wordCount) != FFX_VK_PORTABLE_OK)
        return 1;

    if (ffxVkFsr3_3_1_5ReflectComputeEntryPoint(words, wordCount,
                                                 entryPoint) != FFX_VK_PORTABLE_OK ||
        strcmp(entryPoint, "CS") != 0) {
        return 1;
    }

    if (ffxVkFsr3_3_1_5ReflectSpirv(words, wordCount,
                                     NULL, &count) != FFX_VK_PORTABLE_OK ||
        count != 9u) {
        return 1;
    }
    if (ffxVkFsr3_3_1_5ReflectSpirv(words, wordCount,
                                     &shortOutput, &shortCount) != FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT ||
        shortCount != 9u || shortOutput.binding != 0xdeadbeefu) {
        return 1;
    }
    if (ffxVkFsr3_3_1_5ReflectSpirv(words, wordCount,
                                     bindings, &count) != FFX_VK_PORTABLE_OK ||
        count != 9u) {
        return 1;
    }
    qsort(bindings, count, sizeof(bindings[0]), compare_binding);
    for (uint32_t index = 1; index < count; ++index) {
        if (bindings[index - 1u].binding == bindings[index].binding) {
            return 1;
        }
    }
    for (uint32_t index = 0; index < count; ++index) {
        foundColor |= strcmp(bindings[index].name, "r_input_color_jittered") == 0 &&
                      bindings[index].descriptorClass == FFX_VK_FSR3_3_1_5_DESCRIPTOR_SRV;
        foundDepth |= strcmp(bindings[index].name, "rw_dilated_depth") == 0 &&
                      bindings[index].descriptorClass == FFX_VK_FSR3_3_1_5_DESCRIPTOR_UAV;
        foundCb |= strcmp(bindings[index].name, "cbFSR3Upscaler") == 0 &&
                   bindings[index].descriptorClass == FFX_VK_FSR3_3_1_5_DESCRIPTOR_CONSTANT_BUFFER;
    }
    if (!foundColor || !foundDepth || !foundCb)
        return 1;

    if (ffxVkFsr3_3_1_5ReflectSpirv(fiWords, fiWordCount,
                                     fiBindings, &fiCount) != FFX_VK_PORTABLE_OK) {
        return 1;
    }
    for (uint32_t index = 0; index < fiCount; ++index) {
        foundCounterUav |= strcmp(fiBindings[index].name, "rw_counters") == 0 &&
                           fiBindings[index].descriptorClass ==
                               FFX_VK_FSR3_3_1_5_DESCRIPTOR_BUFFER_UAV;
    }
    if (!foundCounterUav)
        return 1;
    puts("FSR3.1.5 SPIR-V reflection test passed");
    return 0;
}
