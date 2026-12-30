/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Inspect Vulkan GPU capabilities, required device features, installed assets,
 * and recommended UniversalScalers-Vulkan v2.0.0 options across all devices.
 */

#include "usvk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_choices(
    const char *title,
    int count,
    const UsVkOptionDescriptor *opt,
    const UsVkChoiceAvailability *avail,
    bool skipZero)
{
    printf("  %s:\n", title);
    for (int i = 0; i < count; ++i) {
        if (skipZero && i == 0)
            continue;
        const char *label = opt ? opt->choices[i].label : "?";
        const char *key = opt ? opt->choices[i].key : "?";
        if (avail[i].available) {
            printf("    [OK%s] %-30s (%s)\n",
                   avail[i].recommended ? ", REC" : "", label, key);
        } else {
            printf("    [NO ] %-30s (%s) -- %s\n",
                   label, key, avail[i].reason[0] ? avail[i].reason : "unsupported");
        }
    }
}

int main(int argc, char **argv)
{
    const char *assetDir = NULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--assets") == 0)
            assetDir = argv[i + 1];
    }

    VkApplicationInfo appInfo = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "usvk_capability_probe",
        .applicationVersion = VK_MAKE_VERSION(2, 0, 0),
        .pEngineName = "UniversalScalers-Vulkan",
        .engineVersion = VK_MAKE_VERSION(2, 0, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
    };

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        appInfo.apiVersion = VK_API_VERSION_1_1;
        if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
            fprintf(stderr, "Failed to create Vulkan instance.\n");
            return 1;
        }
    }

    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance, &gpuCount, NULL);
    if (!gpuCount) {
        fprintf(stderr, "No Vulkan physical devices detected.\n");
        vkDestroyInstance(instance, NULL);
        return 1;
    }

    VkPhysicalDevice *gpus = (VkPhysicalDevice *)calloc(gpuCount, sizeof(*gpus));
    if (!gpus || vkEnumeratePhysicalDevices(instance, &gpuCount, gpus) != VK_SUCCESS) {
        free(gpus);
        vkDestroyInstance(instance, NULL);
        return 1;
    }

    UsVkAssetLoader loader;
    UsVkInstalledAssets assets;
    bool hasAssets = false;
    if (assetDir && assetDir[0]) {
        usvkAssetLoaderInitDirectory(&loader, assetDir);
        usvkProbeInstalledAssets(&loader, &assets);
        hasAssets = true;
    }

    for (uint32_t idx = 0; idx < gpuCount; ++idx) {
        UsVkGpuCapabilities caps;
        if (!usvkQueryDeviceCapabilitiesVia(vkGetInstanceProcAddr, instance, gpus[idx], &caps))
            continue;

        printf("GPU %u: %s (%s 0x%04X:0x%04X)\n",
               idx, caps.deviceName, caps.vendorName, caps.vendorId, caps.deviceId);
        printf("  Summary     : %s\n", usvkGetGpuSummary(&caps));
        printf("  Features    : fp16=%d int8=%d dot4=%d deriv=%d coopMat=%d fp8cm=%d cm2conv=%d vp=%d mmodel=%d ia64=%d mlfg=%d sgSize=[%u..%u]\n",
               caps.supportsFp16, caps.supportsInt8, caps.supportsDot4,
               caps.supportsComputeDerivatives, caps.supportsCooperativeMatrix,
               caps.supportsFloat8CooperativeMatrix, caps.supportsCooperativeMatrixConversions,
               caps.supportsVariablePointers, caps.supportsVulkanMemoryModel,
               caps.supportsShaderImageInt64Atomics, caps.supportsFsr4Mlfg,
               caps.minSubgroupSize, caps.maxSubgroupSize);

        const UsVkScalerId autoScaler = usvkResolveAutoScaler(&caps, hasAssets ? &assets : NULL);
        const UsVkScalerDescriptor *autoDesc = usvkScalerGetDescriptor(autoScaler);
        printf("  Auto Scaler : %s (%s)\n",
               autoDesc ? autoDesc->label : "?", autoDesc ? autoDesc->key : "?");

        UsVkChoiceAvailability fsr4Avail[USVK_FSR4_VARIANT_COUNT];
        UsVkChoiceAvailability xessAvail[USVK_XESS_VARIANT_COUNT];
        UsVkChoiceAvailability dlssAvail[USVK_DLSS_BACKEND_COUNT];
        UsVkChoiceAvailability nrModeAvail[USVK_NR_MODE_COUNT];
        UsVkChoiceAvailability nrTierAvail[USVK_NR_TIER_COUNT];

        usvkEvaluateFsr4Variants(&caps, hasAssets ? &assets : NULL, fsr4Avail, USVK_FSR4_VARIANT_COUNT);
        usvkEvaluateXessVariants(&caps, hasAssets ? &assets : NULL, xessAvail, USVK_XESS_VARIANT_COUNT);
        usvkEvaluateDlssBackends(&caps, hasAssets ? &assets : NULL, dlssAvail, USVK_DLSS_BACKEND_COUNT);
        usvkEvaluateDlssNrOptions(&caps, hasAssets ? &assets : NULL, nrModeAvail, USVK_NR_MODE_COUNT, nrTierAvail, USVK_NR_TIER_COUNT);

        print_choices("FSR 4.1.2 Variants", USVK_FSR4_VARIANT_COUNT,
                      usvkScalerOptionGetDescriptor(USVK_OPTION_FSR4_VARIANT), fsr4Avail, false);
        print_choices("XeSS Variants", USVK_XESS_VARIANT_COUNT,
                      usvkScalerOptionGetDescriptor(USVK_OPTION_XESS_VARIANT), xessAvail, false);
        print_choices("DLSS Backends", USVK_DLSS_BACKEND_COUNT,
                      usvkScalerOptionGetDescriptor(USVK_OPTION_DLSS_BACKEND), dlssAvail, false);
        print_choices("DLSS 5 NR Tiers", USVK_NR_TIER_COUNT,
                      usvkNrOptionGetDescriptor(USVK_NR_OPTION_TIER), nrTierAvail, false);

        const char *fgReason = "";
        bool fgOk = usvkCheckFrameGenSupport(&caps, hasAssets ? &assets : NULL, USVK_SCALER_FSR4, &fgReason);
        printf("  FSR4 ML FG  : %s%s%s\n", fgOk ? "SUPPORTED" : "UNAVAILABLE (",
               fgOk ? "" : fgReason, fgOk ? "" : ")");

        if (idx + 1u < gpuCount)
            printf("\n");
    }

    free(gpus);
    vkDestroyInstance(instance, NULL);
    return 0;
}
