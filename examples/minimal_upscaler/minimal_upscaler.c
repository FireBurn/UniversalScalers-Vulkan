/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 */

#include "usvk.h"

#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    /* What the player chose. "auto" could be any key of the library. */
    UsVkSettings settings;
    usvkSettingsInit(&settings, "auto");
    usvkSettingsSet(&settings, USVK_OPTION_QUALITY, "quality");

    const UsVkExtent2D outputExtent = { 1920u, 1080u };
    UsVkExtent2D renderExtent = { 0u, 0u };
    if (!usvkUpscalerGetExactRenderExtent(settings.scaler, (UsVkQualityPreset)settings.values[USVK_OPTION_QUALITY],
                                          0.0f, outputExtent, &renderExtent)) {
        fprintf(stderr, "Failed to compute render extent\n");
        return 1;
    }
    printf("Quality render extent for 1080p: %ux%u\n", renderExtent.width, renderExtent.height);

    VkApplicationInfo appInfo = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "usvk_minimal_upscaler",
        .applicationVersion = VK_MAKE_VERSION(2, 0, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
    };
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        fprintf(stderr, "No Vulkan instance available (skipping device create)\n");
        return 0;
    }

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, NULL);
    if (count > 0) {
        VkPhysicalDevice *gpus = (VkPhysicalDevice *)calloc(count, sizeof(*gpus));
        if (gpus && vkEnumeratePhysicalDevices(instance, &count, gpus) == VK_SUCCESS) {
            UsVkGpuCapabilities caps;
            if (usvkQueryDeviceCapabilitiesVia(vkGetInstanceProcAddr, instance, gpus[0], &caps)) {
                printf("GPU: %s\n", caps.deviceName);
                int i;
                for (uint32_t row = 0; (i = usvkScalerGetMenuScaler(row)) >= 0; ++row) {
                    char line[256];
                    usvkDescribeScaler(&caps, NULL, (UsVkScalerId)i, line, sizeof(line));
                    printf("  %-6s %s\n", usvkScalerGetKey((UsVkScalerId)i), line);
                }
            }
        }
        free(gpus);
    }

    vkDestroyInstance(instance, NULL);
    return 0;
}
