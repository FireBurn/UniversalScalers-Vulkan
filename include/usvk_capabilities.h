/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Vulkan GPU capability probing, device feature/extension helpers,
 * installed-asset probing, and per-variant availability evaluation.
 */

#ifndef USVK_CAPABILITIES_H
#define USVK_CAPABILITIES_H

#include "usvk_types.h"
#include "usvk_framegen.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkGpuCapabilities {
    uint32_t vendorId;
    uint32_t deviceId;
    uint32_t apiVersion;
    char deviceName[256];
    char vendorName[32];

    bool supportsFp16;
    bool supportsInt8;
    bool supportsInt16;
    bool supportsInt64;
    bool supportsDot4;
    bool supportsComputeDerivatives;
    bool supportsSubgroupSizeControl;
    bool supportsComputeFullSubgroups;
    uint32_t minSubgroupSize;
    uint32_t maxSubgroupSize;
    /* The subgroup size DLSS 5's kernels run at: 32, 64 where nothing narrower exists, else 0. */
    uint32_t dlssNrWaveLanes;
    uint32_t maxComputeSharedMemorySize;
    /* The driver's shader compiler runs out of registers, and then memory, on the largest shaders
     * (Adreno, Intel unless on Mesa 26.3 or newer with an Xe2 GPU or later, and software drivers). Smaller, slower ones are used. */
    bool needsSmallShaders;
    /* Mesa for Intel Xe2 and later crashes on some shaders full of dot products while turning them into
     * matrix products, which it does only for shaders that may run 16 lanes wide. Ask for 32. */
    bool needsWideDotProducts;
    bool supportsWorkgroupMemoryExplicitLayout;
    bool supportsSubgroupExtendedTypes;
    bool supportsStorageImageExtendedFormats;
    bool supportsStorageImageWriteWithoutFormat;
    bool supports16BitStorageBuffer;
    bool supports8BitStorageBuffer;
    bool supportsVariablePointers;
    bool supportsVariablePointersStorageBuffer;
    bool supportsVulkanMemoryModel;
    bool supportsVulkanMemoryModelDeviceScope;
    bool supportsBufferDeviceAddress;
    bool supportsRuntimeDescriptorArray;
    bool supportsUniformBufferStandardLayout;
    bool supportsScalarBlockLayout;
    bool supportsCooperativeMatrix;
    bool supportsFloat8;
    bool supportsFloat8CooperativeMatrix;
    bool supportsCooperativeMatrix2;
    bool supportsCooperativeMatrixConversions;
    bool supportsShaderImageInt64Atomics;

    bool supportsFsr3;
    bool supportsFsr4Navi2;
    bool supportsFsr4Lite;
    bool supportsFsr4Rdna3;
    bool supportsFsr4Fp8;
    bool supportsFsr4Mlfg;
    bool supportsXessDp4a;
    bool supportsDlssSwinCoopMat;
    bool supportsDlssNrWave32;
    bool supportsDlssNrCoopMatFp16;
    bool supportsDlssNrCoopMatFp8;
    bool supportsDlss4;
    bool supportsBufferInt64Atomics;
    bool supportsDlssFrameGen;
    bool supportsXessFrameGen;
    /* Qualcomm's own driver, and not Mesa's Turnip, on an Adreno. */
    bool usesQualcommDriver;
    bool supportsDlssNrCoopMatRows64;
    uint32_t reserved[32];
} UsVkGpuCapabilities;

typedef struct UsVkInstalledAssets {
    bool hasFsr4Navi2;
    bool hasFsr4Lite;
    bool hasFsr4Rdna3;
    bool hasFsr4Fp8;
    unsigned fsr4VariantMask;
    bool hasXessQuality1;
    bool hasDlssWeightsK;
    bool hasDlssWeightsM;
    bool hasDlssWeightsL;
    bool hasNrFullModel;
    bool hasNrCompactFp8Model;
    bool hasFsr4MlfgAssets;
    bool hasDlssFrameGenAssets;
    bool hasXessFrameGenAssets;
    uint32_t reserved[16];
} UsVkInstalledAssets;

typedef struct UsVkChoiceAvailability {
    bool available;
    bool disabled;
    bool recommended;
    char reason[128];
} UsVkChoiceAvailability;

/* Required extension + Vulkan feature structs an application can enable during
 * vkCreateDevice so every supported upscaler / neural-render path works reliably. */
#define USVK_MAX_DEVICE_EXTENSIONS 8u

typedef struct UsVkRequiredDeviceFeatures {
    uint32_t extensionCount;
    const char *extensionNames[USVK_MAX_DEVICE_EXTENSIONS];
    VkPhysicalDeviceFeatures core10;
    VkPhysicalDeviceVulkan11Features vk11;
    VkPhysicalDeviceVulkan12Features vk12;
    VkPhysicalDeviceVulkan13Features vk13;
    bool hasComputeDerivatives;
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR computeDerivatives;
    bool hasCooperativeMatrix;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperativeMatrix;
    bool hasShaderFloat8;
    VkPhysicalDeviceShaderFloat8FeaturesEXT shaderFloat8;
    bool hasCooperativeMatrix2;
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cooperativeMatrix2;
    bool hasShaderImageAtomicInt64;
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT shaderImageAtomicInt64;
    uint32_t reserved[64];
} UsVkRequiredDeviceFeatures;

bool usvkQueryDeviceCapabilities(
    VkPhysicalDevice physicalDevice,
    UsVkGpuCapabilities *outCaps);

bool usvkQueryRequiredDeviceFeatures(
    VkPhysicalDevice physicalDevice,
    UsVkRequiredDeviceFeatures *outFeatures);

/* The same through the caller's own Vulkan, which a library built with USVK_NO_LOADER needs. */
bool usvkQueryDeviceCapabilitiesVia(
    PFN_vkGetInstanceProcAddr getInstanceProcAddr,
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    UsVkGpuCapabilities *outCaps);

bool usvkQueryRequiredDeviceFeaturesVia(
    PFN_vkGetInstanceProcAddr getInstanceProcAddr,
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    UsVkRequiredDeviceFeatures *outFeatures);

/* Intersect raw physical device capabilities with the VkDeviceCreateInfo actually
 * used by the host application, avoiding false positives when extensions or
 * features were left disabled on VkDevice creation. */
void usvkIntersectEnabledCapabilities(
    const UsVkGpuCapabilities *hwCaps,
    const VkDeviceCreateInfo *deviceCreateInfo,
    UsVkGpuCapabilities *outEffectiveCaps);

void usvkProbeInstalledAssets(
    const UsVkAssetLoader *loader,
    UsVkInstalledAssets *outAssets);

const char *usvkGetVendorName(uint32_t vendorId);
const char *usvkGetGpuSummary(const UsVkGpuCapabilities *caps);

/* Variant/backend capability checks & UI availability matrices */
bool usvkCheckScalerSupport(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkScalerId scaler,
    const char **outMissingReason);

bool usvkCheckFrameGenSupport(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkScalerId scaler,
    const char **outMissingReason);

bool usvkCheckFrameGenBackendSupport(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkFrameGenBackend backend,
    const char **outMissingReason);

/* Picks the frame generator for a USVK_OPTION_FRAME_GEN_BACKEND value. Auto takes the one made
 * for the upscaler and otherwise FSR 3; a named choice is used or refused. */
bool usvkSelectFrameGenBackend(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkScalerId scaler,
    UsVkFrameGenChoice choice,
    UsVkFrameGenBackend *outBackend,
    const char **outMissingReason);

/* These fill the first `count` entries: pass the USVK_..._COUNT that the array was made with. */
void usvkEvaluateScalers(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkChoiceAvailability *outAvail,
    uint32_t count);

bool usvkCheckFsr4VariantSupport(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkFsr4Variant variant,
    const char **outMissingReason);

UsVkFsr4Variant usvkSelectBestFsr4Variant(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    bool *outFound);

void usvkEvaluateFsr4Variants(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkChoiceAvailability *outAvail,
    uint32_t count);

bool usvkCheckXessVariantSupport(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkXessVariant variant,
    const char **outMissingReason);

UsVkXessVariant usvkSelectBestXessVariant(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets);

void usvkEvaluateXessVariants(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkChoiceAvailability *outAvail,
    uint32_t count);

bool usvkCheckDlssBackendSupport(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkDlssBackend backend,
    const char **outMissingReason);

UsVkDlssBackend usvkSelectBestDlssBackend(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets);

void usvkEvaluateDlssBackends(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkChoiceAvailability *outAvail,
    uint32_t count);

void usvkEvaluateDlssNrOptions(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkChoiceAvailability *outModeAvail,
    uint32_t modeCount,
    UsVkChoiceAvailability *outTierAvail,
    uint32_t tierCount);

UsVkNrTier usvkSelectBestNrTier(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets);

UsVkScalerId usvkResolveAutoScaler(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets);

/* For menus that name no scaler (see UsVkSettings). NULL assets: as if every file were here, which is what a menu
 * should show while usvkAssetsFetch runs. */

/* Which choices of an option work, in the order of UsVkOptionDescriptor::choices. Returns how many there are. */
uint32_t usvkEvaluateOption(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkScalerOptionId option,
    UsVkChoiceAvailability *outAvail,
    uint32_t count);

/* A line about the scaler: what it is, why it cannot run, or what Auto means here. */
void usvkDescribeScaler(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    UsVkScalerId scaler,
    char *outText,
    uint32_t textSize);

/* Which choices of the options shown now do not work and why; empty if all do. With the scaler Off, which scalers. */
void usvkDescribeUnavailable(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    const UsVkSettings *settings,
    char *outText,
    uint32_t textSize);

/* What this card and these files can run, and why not the rest, as lines of text for a log or a bug report. Pass what
 * usvkIntersectEnabledCapabilities gave, for what the program enabled. Returns the length, as snprintf does. */
uint32_t usvkWriteReport(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    char *outText,
    uint32_t textSize);

/* The frame generator that the settings ask for. */
bool usvkSelectFrameGen(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    const UsVkSettings *settings,
    UsVkFrameGenBackend *outBackend,
    const char **outMissingReason);

#ifdef __cplusplus
}
#endif

#endif /* USVK_CAPABILITIES_H */
