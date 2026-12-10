/*
 * Copyright (c) 2026 Q2RTX FSR Vulkan contributors
 * SPDX-License-Identifier: MIT
 */

#include "ffx_vk_unified_sr.h"
#include "ffx_vk_scaler_catalog.h"
#include <assert.h>
#include <math.h>
#include <string.h>

int main(void)
{
    /* 1. Test upscaler and tier names */
    assert(strcmp(ffxVkUnifiedSrGetUpscalerName(FFX_VK_UPSCALER_AUTO), "Automatic (hardware recommendation)") == 0);
    assert(strcmp(ffxVkUnifiedSrGetUpscalerName(FFX_VK_UPSCALER_FSR3), "AMD FidelityFX Super Resolution 3.1") == 0);
    assert(strcmp(ffxVkUnifiedSrGetUpscalerName(FFX_VK_UPSCALER_FSR4), "AMD FidelityFX Super Resolution 4 (INT8/DOT4)") == 0);
    assert(strcmp(ffxVkUnifiedSrGetUpscalerName(FFX_VK_UPSCALER_DLSS), "DLSS spatial prototype") == 0);
    assert(strcmp(ffxVkUnifiedSrGetUpscalerName(FFX_VK_UPSCALER_XESS), "XeSS spatial prototype") == 0);
    assert(strstr(ffxVkUnifiedSrGetUpscalerName(FFX_VK_UPSCALER_SGSR2), "SGSR 2") != NULL);
    assert(strstr(ffxVkUnifiedSrGetUpscalerName(FFX_VK_UPSCALER_NIS), "Image Scaling") != NULL);

    assert(strstr(ffxVkUnifiedSrGetGpuTierName(FFX_VK_GPU_TIER_GENERIC_COMPUTE), "Generic Compute") != NULL);
    assert(strstr(ffxVkUnifiedSrGetGpuTierName(FFX_VK_GPU_TIER_INT8_DOT4), "Integer Dot Product") != NULL);
    assert(strstr(ffxVkUnifiedSrGetGpuTierName(FFX_VK_GPU_TIER_TENSOR_WMMA), "AMD Wave Matrix") != NULL);
    assert(strstr(ffxVkUnifiedSrGetGpuTierName(FFX_VK_GPU_TIER_TENSOR_CORES), "NVIDIA Tensor Cores") != NULL);

    /* 2. Test resolution scaling */
    VkExtent2D display = { 2560, 1440 };
    VkExtent2D render = { 0, 0 };

    assert(ffxVkUnifiedSrGetRenderResolution(FFX_VK_QUALITY_PRESET_NATIVE, display, &render));
    assert(render.width == 2560 && render.height == 1440);

    assert(ffxVkUnifiedSrGetRenderResolution(FFX_VK_QUALITY_PRESET_QUALITY, display, &render));
    assert(render.width == 1708 && render.height == 960); /* Even */

    assert(ffxVkUnifiedSrGetRenderResolution(FFX_VK_QUALITY_PRESET_PERFORMANCE, display, &render));
    assert(render.width == 1280 && render.height == 720);

    assert(ffxVkUnifiedSrGetRenderResolution(FFX_VK_QUALITY_PRESET_ULTRA_PERFORMANCE, display, &render));
    assert(render.width == 854 && render.height == 480);

    /* DRS preset returns valid even baseline resolution */
    assert(ffxVkUnifiedSrGetRenderResolution(FFX_VK_QUALITY_PRESET_DRS, display, &render));
    assert(render.width > 0 && render.height > 0);
    assert((render.width & 1u) == 0 && (render.height & 1u) == 0);

    /* Test DRS governor scaling */
    /* Underperforming: 25.0ms vs 16.6ms target -> scale decreases */
    float s1 = ffxVkUnifiedSrCalculateDrsScale(25.0f, 16.6f, 100.0f, 50.0f, 100.0f);
    assert(s1 < 100.0f);
    assert(s1 >= 50.0f);

    /* Overperforming: 10.0ms vs 16.6ms target -> scale increases */
    float s2 = ffxVkUnifiedSrCalculateDrsScale(10.0f, 16.6f, 60.0f, 50.0f, 100.0f);
    assert(s2 > 60.0f);
    assert(s2 <= 100.0f);

    /* Deadband margin: +-1% variation returns current scale */
    float s3 = ffxVkUnifiedSrCalculateDrsScale(16.5f, 16.6f, 75.0f, 50.0f, 100.0f);
    assert(fabsf(s3 - 75.0f) < 0.001f);

    /* Boundary clamp checks */
    float sMin = ffxVkUnifiedSrCalculateDrsScale(100.0f, 16.6f, 51.0f, 50.0f, 100.0f);
    assert(sMin >= 50.0f);
    float sMax = ffxVkUnifiedSrCalculateDrsScale(1.0f, 16.6f, 99.0f, 50.0f, 100.0f);
    assert(sMax <= 100.0f);

    /* 3. Test resolution auto-selection and fallback logic */
    FfxVkGpuCapabilities rtxCaps;
    memset(&rtxCaps, 0, sizeof(rtxCaps));
    rtxCaps.vendorId = FFX_VK_VENDOR_NVIDIA;
    rtxCaps.tier = FFX_VK_GPU_TIER_TENSOR_CORES;
    rtxCaps.supportsTensorCores = true;
    rtxCaps.supportsDot4 = true;
    rtxCaps.supportedUpscalersBitmask = (1u << FFX_VK_UPSCALER_FSR3) |
                                       (1u << FFX_VK_UPSCALER_FSR4) |
                                       (1u << FFX_VK_UPSCALER_XESS) |
                                       (1u << FFX_VK_UPSCALER_DLSS);
    rtxCaps.recommendedUpscaler = FFX_VK_UPSCALER_DLSS;

    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_AUTO, &rtxCaps) == FFX_VK_UPSCALER_DLSS);
    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_FSR4, &rtxCaps) == FFX_VK_UPSCALER_FSR4);

    /* AMD RDNA3 with WMMA */
    FfxVkGpuCapabilities rdna3Caps;
    memset(&rdna3Caps, 0, sizeof(rdna3Caps));
    rdna3Caps.vendorId = FFX_VK_VENDOR_AMD;
    rdna3Caps.tier = FFX_VK_GPU_TIER_TENSOR_WMMA;
    rdna3Caps.supportsWmma = true;
    rdna3Caps.supportsDot4 = true;
    rdna3Caps.supportedUpscalersBitmask = (1u << FFX_VK_UPSCALER_FSR3) |
                                         (1u << FFX_VK_UPSCALER_FSR4) |
                                         (1u << FFX_VK_UPSCALER_XESS) |
                                         (1u << FFX_VK_UPSCALER_DLSS); /* d4r supported */
    rdna3Caps.recommendedUpscaler = FFX_VK_UPSCALER_DLSS;

    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_AUTO, &rdna3Caps) == FFX_VK_UPSCALER_DLSS);

    /* AMD RDNA2 (Navi 22 / RX 6800M) */
    FfxVkGpuCapabilities rdna2Caps;
    memset(&rdna2Caps, 0, sizeof(rdna2Caps));
    rdna2Caps.vendorId = FFX_VK_VENDOR_AMD;
    rdna2Caps.tier = FFX_VK_GPU_TIER_INT8_DOT4;
    rdna2Caps.supportsDot4 = true;
    rdna2Caps.supportedUpscalersBitmask = (1u << FFX_VK_UPSCALER_FSR3) |
                                         (1u << FFX_VK_UPSCALER_FSR4) |
                                         (1u << FFX_VK_UPSCALER_XESS);
    rdna2Caps.recommendedUpscaler = FFX_VK_UPSCALER_FSR4;

    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_AUTO, &rdna2Caps) == FFX_VK_UPSCALER_FSR4);
    /* Requesting DLSS on RDNA2 gracefully falls back to FSR4 */
    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_DLSS, &rdna2Caps) == FFX_VK_UPSCALER_FSR4);

    /* Legacy GPU (e.g. Polaris / Pascal) without DOT4 */
    FfxVkGpuCapabilities legacyCaps;
    memset(&legacyCaps, 0, sizeof(legacyCaps));
    legacyCaps.tier = FFX_VK_GPU_TIER_GENERIC_COMPUTE;
    legacyCaps.supportedUpscalersBitmask = (1u << FFX_VK_UPSCALER_FSR3);
    legacyCaps.recommendedUpscaler = FFX_VK_UPSCALER_FSR3;

    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_AUTO, &legacyCaps) == FFX_VK_UPSCALER_FSR3);
    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_DLSS, &legacyCaps) == FFX_VK_UPSCALER_FSR3);
    assert(ffxVkUnifiedSrResolveUpscaler(FFX_VK_UPSCALER_FSR4, &legacyCaps) == FFX_VK_UPSCALER_FSR3);

    /* 4. Test Unified Context Lifecycle */
    FfxVkUnifiedSrContext ctx;
    FfxVkUnifiedSrCreateInfo createInfo;
    memset(&createInfo, 0, sizeof(createInfo));
    createInfo.structSize = sizeof(FfxVkUnifiedSrCreateInfo);
    createInfo.version = FFX_VK_UNIFIED_SR_VERSION;
    createInfo.preferredUpscaler = FFX_VK_UPSCALER_AUTO;
    createInfo.quality = FFX_VK_QUALITY_PRESET_QUALITY;
    createInfo.maxInputExtent = (VkExtent2D){ 1708, 960 };
    createInfo.maxOutputExtent = (VkExtent2D){ 2560, 1440 };

    assert(ffxVkUnifiedSrCreate(&ctx, &createInfo) == VK_SUCCESS);
    assert(ctx.initialized == 1);

    FfxVkUnifiedSrDispatchInfo dispatchInfo;
    memset(&dispatchInfo, 0, sizeof(dispatchInfo));
    dispatchInfo.structSize = sizeof(FfxVkUnifiedSrDispatchInfo);
    dispatchInfo.version = FFX_VK_UNIFIED_SR_VERSION;
    dispatchInfo.commandBuffer = (VkCommandBuffer)(uintptr_t)1;
    dispatchInfo.inputExtent = (VkExtent2D){ 1708, 960 };
    dispatchInfo.outputExtent = (VkExtent2D){ 2560, 1440 };

    const char *reason = NULL;
    assert(ffxVkUnifiedSrGetReadiness(NULL, &reason) == VK_ERROR_INITIALIZATION_FAILED);
    assert(reason && reason[0]);
    assert(ffxVkUnifiedSrGetReadiness(&ctx, &reason) == VK_ERROR_FEATURE_NOT_PRESENT);
    assert(strstr(reason, "not implemented"));
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_FEATURE_NOT_PRESENT);
    ctx.activeUpscaler = FFX_VK_UPSCALER_FSR4;
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_FEATURE_NOT_PRESENT);
    ctx.activeUpscaler = FFX_VK_UPSCALER_XESS;
    assert(ffxVkUnifiedSrGetReadiness(&ctx, NULL) == VK_ERROR_INITIALIZATION_FAILED);
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_INITIALIZATION_FAILED);
    ctx.activeUpscaler = FFX_VK_UPSCALER_DLSS;
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_INITIALIZATION_FAILED);
    ctx.activeUpscaler = FFX_VK_UPSCALER_SGSR2;
    assert(ffxVkUnifiedSrGetReadiness(&ctx, NULL) == VK_ERROR_INITIALIZATION_FAILED);
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_INITIALIZATION_FAILED);
    ctx.activeUpscaler = FFX_VK_UPSCALER_NIS;
    assert(ffxVkUnifiedSrGetReadiness(&ctx, NULL) == VK_ERROR_INITIALIZATION_FAILED);
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_INITIALIZATION_FAILED);

    /* Fake handles exercise rejection before any Vulkan call. A pipeline
     * must not let missing resources turn dispatch into a successful no-op. */
    ctx.activeUpscaler = FFX_VK_UPSCALER_DLSS;
    ctx.createInfo.device = (VkDevice)(uintptr_t)1;
    ctx.dlssPipeline.pipeline = (VkPipeline)(uintptr_t)1;
    assert(ffxVkUnifiedSrGetReadiness(&ctx, NULL) == VK_SUCCESS);
    dispatchInfo.motionVectorScale = (FfxVkPortableFloat2){ 960.0f, 540.0f };
    dispatchInfo.preExposure = 1.0f;
    dispatchInfo.cameraNear = 0.25f;
    dispatchInfo.cameraFar = 4000.0f;
    dispatchInfo.cameraFovVerticalRadians = 1.1f;
    dispatchInfo.dlssModelOverride = FFX_VK_DLSS_MODEL_4_5_TRANSFORMER_M;
    dispatchInfo.viewSpaceToMeters = 0.0254f;
    dispatchInfo.frameId = 42u;
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_VALIDATION_FAILED_EXT);
    ctx.activeUpscaler = FFX_VK_UPSCALER_XESS;
    ctx.xessPipeline.pipeline = (VkPipeline)(uintptr_t)1;
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_VALIDATION_FAILED_EXT);
    ctx.activeUpscaler = FFX_VK_UPSCALER_COUNT;
    assert(ffxVkUnifiedSrDispatch(&ctx, &dispatchInfo) == VK_ERROR_FEATURE_NOT_PRESENT);
    ctx.createInfo.device = VK_NULL_HANDLE;
    ctx.dlssPipeline.pipeline = VK_NULL_HANDLE;
    ctx.xessPipeline.pipeline = VK_NULL_HANDLE;

    ffxVkUnifiedSrDestroy(&ctx);
    assert(ctx.initialized == 0);
    assert(ffxVkUnifiedSrGetReadiness(&ctx, NULL) == VK_ERROR_INITIALIZATION_FAILED);
    createInfo.preferredUpscaler = FFX_VK_UPSCALER_COUNT;
    assert(ffxVkUnifiedSrCreate(&ctx, &createInfo) == VK_ERROR_INITIALIZATION_FAILED);

    /* Master catalog ID mapping */
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_FSR3_1_4) == FFX_VK_UPSCALER_FSR3);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_FSR3_1_5) == FFX_VK_UPSCALER_FSR3);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_FSR4_NEURAL) == FFX_VK_UPSCALER_FSR4);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_INTEL_XESS) == FFX_VK_UPSCALER_XESS);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_NVIDIA_DLSS) == FFX_VK_UPSCALER_DLSS);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_UNIFIED_AUTO) == FFX_VK_UPSCALER_AUTO);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_QUALCOMM_SGSR2) == FFX_VK_UPSCALER_SGSR2);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_NVIDIA_NIS) == FFX_VK_UPSCALER_NIS);
    assert(ffxVkUnifiedSrUpscalerFromMasterId(FFX_VK_SCALER_OFF) == FFX_VK_UPSCALER_COUNT);

    /* Explicit strict-backend + debug-checking flags preserve explicit selection */
    createInfo.preferredUpscaler = FFX_VK_UPSCALER_DLSS;
    createInfo.flags = FFX_VK_UNIFIED_SR_FLAG_STRICT_BACKEND | FFX_VK_UNIFIED_SR_FLAG_DEBUG_CHECKING;
    assert(ffxVkUnifiedSrCreate(&ctx, &createInfo) == VK_SUCCESS);
    assert(ctx.activeUpscaler == FFX_VK_UPSCALER_DLSS);
    assert((ctx.createInfo.flags & FFX_VK_UNIFIED_SR_FLAG_DEBUG_CHECKING) != 0);
    ffxVkUnifiedSrDestroy(&ctx);

    /* Multi-GPU capability detection, auto-selection & downgrade availability checks */
    FfxVkInstalledAssets fullAssets;
    memset(&fullAssets, 0, sizeof(fullAssets));
    fullAssets.hasFsr4V07 = true;
    fullAssets.hasFsr4412Navi2 = true;
    fullAssets.hasFsr4412Lite = true;
    fullAssets.hasFsr4412Rdna3 = true;
    fullAssets.hasFsr4412Fp8 = true;
    fullAssets.hasDlssSrModel = true;
    fullAssets.hasDlssNrSilverAardwold = true;
    fullAssets.hasDlssNrSmallFp8 = false;
    fullAssets.hasXessDp4aModel = true;
    fullAssets.hasFsr315Shaders = true;

    FfxVkGpuCapabilities rdna4Caps;
    memset(&rdna4Caps, 0, sizeof(rdna4Caps));
    rdna4Caps.vendorId = FFX_VK_VENDOR_AMD;
    rdna4Caps.tier = FFX_VK_GPU_TIER_TENSOR_WMMA;
    rdna4Caps.supportsFp16 = true;
    rdna4Caps.supportsInt8 = true;
    rdna4Caps.supportsDot4 = true;
    rdna4Caps.supportsWmma = true;
    rdna4Caps.supportsComputeDerivatives = true;
    rdna4Caps.supportsShaderFloat8 = true;
    rdna4Caps.supportsShaderFloat8CoopMat = true;
    rdna4Caps.supportsCoopMat2Conversions = true;
    rdna4Caps.supportsVariablePointers = true;
    rdna4Caps.supportsVulkanMemoryModel = true;

    bool found = false;
    assert(ffxVkUnifiedSrSelectBestFsr4Variant(&rdna4Caps, &fullAssets, &found) == FFX_FSR4_VARIANT_412_FP8 && found);

    FfxVkChoiceAvailability avail;
    ffxVkUnifiedSrEvaluateFsr4Variants(&rdna4Caps, &fullAssets, &avail);
    assert(avail.recommendedChoiceValue == 5);
    assert(avail.enabledChoiceMask == 0x3Fu); /* all 6 choices (auto + 5 variants) runnable */
    assert(avail.missingSummary[0] == '\0');

    ffxVkUnifiedSrEvaluateXessVariants(&rdna4Caps, &fullAssets, &avail);
    assert(avail.recommendedChoiceValue == 2); /* dp4a */
    assert(strstr(avail.missingSummary, "xmx:") != NULL);

    ffxVkUnifiedSrEvaluateDlssBackends(&rdna4Caps, &avail);
    assert(avail.recommendedChoiceValue == 2); /* wmma */
    assert(strstr(avail.missingSummary, "tensor:") != NULL);

    FfxVkChoiceAvailability nrModeAvail, nrTierAvail;
    ffxVkUnifiedSrEvaluateDlssNrTiers(&rdna4Caps, &fullAssets, &nrModeAvail, &nrTierAvail);
    assert(nrModeAvail.recommendedChoiceValue == FFX_VK_NR_AUTO);
    assert(nrTierAvail.recommendedChoiceValue == 3); /* coopmat_fp8 */
    assert(strstr(nrModeAvail.missingSummary, "CC_SMALL_FP8.bin") != NULL);

    /* RDNA3 (e.g. Radeon 780M): auto picks 412_i8, 412_fp8 disabled with reason */
    FfxVkGpuCapabilities rdna3Prof = rdna4Caps;
    rdna3Prof.supportsShaderFloat8 = false;
    rdna3Prof.supportsShaderFloat8CoopMat = false;
    rdna3Prof.supportsCoopMat2Conversions = false;
    assert(ffxVkUnifiedSrSelectBestFsr4Variant(&rdna3Prof, &fullAssets, &found) == FFX_FSR4_VARIANT_412_RDNA3_INT8 && found);
    ffxVkUnifiedSrEvaluateFsr4Variants(&rdna3Prof, &fullAssets, &avail);
    assert(avail.recommendedChoiceValue == 3);
    assert((avail.enabledChoiceMask & (1u << 1u)) == 0u); /* 412_fp8 choice idx 1 disabled */
    assert(strstr(avail.missingSummary, "412_fp8:") != NULL);
    ffxVkUnifiedSrEvaluateDlssNrTiers(&rdna3Prof, &fullAssets, &nrModeAvail, &nrTierAvail);
    assert(nrTierAvail.recommendedChoiceValue == 2); /* coopmat_fp16 */
    assert(strstr(nrTierAvail.missingSummary, "coopmat_fp8:") != NULL);

    /* RDNA2 (e.g. RX 6800M, even when RADV exposes computeDerivativeGroupLinear):
     * auto picks 412_i8_2 while keeping 412_i8 enabled for comparison;
     * 412_fp8 disabled with reason; dlss backend recommends generic; NR recommends wave32_sw */
    FfxVkGpuCapabilities rdna2Prof = rdna3Prof;
    rdna2Prof.tier = FFX_VK_GPU_TIER_INT8_DOT4;
    rdna2Prof.supportsWmma = false;
    assert(ffxVkUnifiedSrSelectBestFsr4Variant(&rdna2Prof, &fullAssets, &found) == FFX_FSR4_VARIANT_412_NAVI2_INT8 && found);
    ffxVkUnifiedSrEvaluateFsr4Variants(&rdna2Prof, &fullAssets, &avail);
    assert(avail.recommendedChoiceValue == 1); /* 412_i8_2 */
    assert((avail.enabledChoiceMask & (1u << 1u)) == 0u); /* 412_fp8 disabled */
    assert((avail.enabledChoiceMask & (1u << 2u)) != 0u); /* 412_i8 runnable */
    assert((avail.enabledChoiceMask & (1u << 3u)) != 0u); /* 412_i8_2 runnable */
    assert(strstr(avail.missingSummary, "412_fp8:") != NULL);
    ffxVkUnifiedSrEvaluateDlssBackends(&rdna2Prof, &avail);
    assert(avail.recommendedChoiceValue == 3); /* generic */
    assert(strstr(avail.missingSummary, "wmma:") != NULL);
    ffxVkUnifiedSrEvaluateDlssNrTiers(&rdna2Prof, &fullAssets, &nrModeAvail, &nrTierAvail);
    assert(nrTierAvail.recommendedChoiceValue == 1); /* wave32_sw */

    return 0;
}
