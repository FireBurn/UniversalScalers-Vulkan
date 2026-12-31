/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 */

#include "usvk_capabilities.h"
#include "usvk_upscaler.h"

#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        ++failures; \
    } \
} while (0)

static UsVkGpuCapabilities make_base_caps(bool int8, bool deriv, bool coopMat, bool fp8cm, bool cm2)
{
    UsVkGpuCapabilities c;
    memset(&c, 0, sizeof(c));
    c.vendorId = USVK_VENDOR_AMD;
    c.supportsFp16 = true;
    c.supportsInt16 = true;
    c.supportsDot4 = true;
    c.supportsInt8 = int8;
    c.supportsComputeDerivatives = deriv;
    c.supportsStorageImageExtendedFormats = true;
    c.supportsStorageImageWriteWithoutFormat = true;
    c.supports16BitStorageBuffer = true;
    c.supportsVariablePointers = true;
    c.supportsVariablePointersStorageBuffer = true;
    c.supportsVulkanMemoryModel = true;
    c.supportsVulkanMemoryModelDeviceScope = true;
    c.supportsCooperativeMatrix = coopMat;
    c.supportsFloat8 = fp8cm;
    c.supportsFloat8CooperativeMatrix = fp8cm;
    c.supportsCooperativeMatrix2 = cm2;
    c.supportsCooperativeMatrixConversions = cm2;

    c.supportsFsr3 = true;
    c.supportsFsr4Navi2 = true;
    c.supportsFsr4Lite = deriv;
    c.supportsFsr4Rdna3 = int8 && deriv;
    c.supportsFsr4Fp8 = int8 && coopMat && fp8cm && cm2;
    c.supportsXessDp4a = int8;
    c.supportsDlssNrWave32 = true;
    c.supportsDlssNrCoopMatFp16 = coopMat && !fp8cm;
    c.supportsDlssNrCoopMatFp8 = coopMat && fp8cm && cm2;
    return c;
}

int main(void)
{
    /* RDNA2 Navi2 RX 6800M: FP16 + INT8 + DP4a + deriv, no WMMA/FP8 */
    UsVkGpuCapabilities rdna2 = make_base_caps(true, true, false, false, false);
    bool found = false;
    UsVkFsr4Variant best2 = usvkSelectBestFsr4Variant(&rdna2, NULL, &found);
    CHECK(found && best2 == USVK_FSR4_VARIANT_412_RDNA3);

    /* RDNA2 without int8 falls back to Navi2 i8_2 */
    UsVkGpuCapabilities navi2 = make_base_caps(false, true, false, false, false);
    CHECK(usvkSelectBestFsr4Variant(&navi2, NULL, &found) == USVK_FSR4_VARIANT_412_NAVI2 && found);
    CHECK(!usvkCheckFsr4VariantSupport(&navi2, NULL, USVK_FSR4_VARIANT_412_FP8, NULL));

    /* RDNA4 FP8 R9700 */
    UsVkGpuCapabilities rdna4 = make_base_caps(true, true, true, true, true);
    CHECK(usvkSelectBestFsr4Variant(&rdna4, NULL, &found) == USVK_FSR4_VARIANT_412_FP8 && found);
    CHECK(usvkSelectBestNrTier(&rdna4, NULL) == USVK_NR_TIER_COOPMAT_FP8);
    UsVkChoiceAvailability nrTiers[USVK_NR_TIER_COUNT];
    usvkEvaluateDlssNrOptions(&rdna4, NULL, NULL, USVK_NR_MODE_COUNT, nrTiers, USVK_NR_TIER_COUNT);
    CHECK(!nrTiers[USVK_NR_TIER_COOPMAT_FP16].available);
    CHECK(strstr(nrTiers[USVK_NR_TIER_COOPMAT_FP16].reason, "RDNA3") != NULL);

    /* Asset gating disables missing variants */
    UsVkInstalledAssets assets;
    memset(&assets, 0, sizeof(assets));
    assets.hasFsr4Navi2 = true;
    assets.hasFsr4Lite = true;
    assets.fsr4VariantMask = (1u << USVK_FSR4_VARIANT_412_NAVI2) | (1u << USVK_FSR4_VARIANT_412_LITE);
    assets.hasXessQuality1 = true;

    CHECK(usvkSelectBestFsr4Variant(&rdna4, &assets, &found) == USVK_FSR4_VARIANT_412_NAVI2);
    CHECK(usvkSelectBestXessVariant(&rdna4, &assets) == USVK_XESS_VARIANT_DP4A_UNET);
    CHECK(usvkSelectBestDlssBackend(&rdna4, &assets) == USVK_DLSS_BACKEND_FSR4_EMULATED);
    CHECK(usvkResolveAutoScaler(&rdna4, &assets) == USVK_SCALER_FSR4);

    /* Device intersection disables float8 if extension not passed to vkCreateDevice */
    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    UsVkGpuCapabilities effective;
    usvkIntersectEnabledCapabilities(&rdna4, &dci, &effective);
    CHECK(!effective.supportsFsr4Fp8);
    CHECK(!effective.supportsFsr4Navi2);

    UsVkChoiceAvailability fsr4Avail[USVK_FSR4_VARIANT_COUNT];
    usvkEvaluateFsr4Variants(&rdna4, &assets, fsr4Avail, USVK_FSR4_VARIANT_COUNT);
    CHECK(fsr4Avail[USVK_FSR4_VARIANT_412_NAVI2].available);
    CHECK(fsr4Avail[USVK_FSR4_VARIANT_412_FP8].disabled);
    CHECK(fsr4Avail[USVK_FSR4_VARIANT_412_FP8].reason[0] != '\0');

    /* DLSS 5 requires both Wave32/FP16 support and CC_SILVER_AARDWOLD.bin */
    const char *dlss5Reason = NULL;
    CHECK(!usvkCheckScalerSupport(&rdna4, &assets, USVK_SCALER_DLSS5, &dlss5Reason));
    CHECK(dlss5Reason && dlss5Reason[0] != '\0');
    assets.hasNrFullModel = true;
    CHECK(usvkCheckScalerSupport(&rdna4, &assets, USVK_SCALER_DLSS5, &dlss5Reason));

    /* DLSS 4 on an Adreno needs its matrices, and a driver that compiles them in reasonable time. */
    UsVkGpuCapabilities adreno = make_base_caps(true, true, true, false, true), phone;
    adreno.vendorId = USVK_VENDOR_QUALCOMM;
    adreno.supportsInt16 = adreno.supportsInt64 = adreno.supports16BitStorageBuffer = true;
    adreno.supportsBufferDeviceAddress = adreno.supportsVulkanMemoryModel = adreno.supportsCooperativeMatrix = true;
    usvkIntersectEnabledCapabilities(&adreno, NULL, &phone);
    CHECK(phone.supportsDlss4);
    adreno.usesQualcommDriver = true;
    usvkIntersectEnabledCapabilities(&adreno, NULL, &phone);
    const char *adrenoReason = "";
    CHECK(!phone.supportsDlss4 && !usvkCheckDlssBackendSupport(&phone, NULL, USVK_DLSS_BACKEND_DLSS4_K, &adrenoReason));
    CHECK(strstr(adrenoReason, "Turnip"));
    adreno.usesQualcommDriver = adreno.supportsCooperativeMatrix = false;
    usvkIntersectEnabledCapabilities(&adreno, NULL, &phone);
    CHECK(!phone.supportsDlss4);

    /* DLSS 5 on an Adreno runs with Turnip's matrices or not at all. */
    adreno.supportsInt16 = adreno.supports8BitStorageBuffer = adreno.supportsSubgroupExtendedTypes = true;
    adreno.supportsSubgroupSizeControl = adreno.supportsWorkgroupMemoryExplicitLayout = true;
    adreno.dlssNrWaveLanes = 64u;
    adreno.maxComputeSharedMemorySize = 32768u;
    UsVkChoiceAvailability adrenoTiers[USVK_NR_TIER_COUNT];
    usvkIntersectEnabledCapabilities(&adreno, NULL, &phone);
    usvkEvaluateDlssNrOptions(&phone, NULL, NULL, 0u, adrenoTiers, USVK_NR_TIER_COUNT);
    CHECK(!phone.supportsDlssNrWave32 && !adrenoTiers[USVK_NR_TIER_WAVE32_SW].available);
    CHECK(strstr(adrenoTiers[USVK_NR_TIER_WAVE32_SW].reason, "Turnip"));
    adreno.supportsCooperativeMatrix = true;
    usvkIntersectEnabledCapabilities(&adreno, NULL, &phone);
    usvkEvaluateDlssNrOptions(&phone, NULL, NULL, 0u, adrenoTiers, USVK_NR_TIER_COUNT);
    CHECK(usvkSelectBestNrTier(&phone, NULL) == USVK_NR_TIER_COOPMAT_ROWS64);
    CHECK(adrenoTiers[USVK_NR_TIER_COOPMAT_ROWS64].available && !adrenoTiers[USVK_NR_TIER_WAVE32_SW].available);

    /* DLSS 5 on a card like an RTX: 48 KB of shared memory, and matrices whose layout is not AMD's. */
    UsVkGpuCapabilities rtx = make_base_caps(true, true, true, true, true), derived;
    rtx.vendorId = USVK_VENDOR_NVIDIA;
    rtx.supportsInt16 = rtx.supports8BitStorageBuffer = rtx.supportsSubgroupExtendedTypes = true;
    rtx.supportsSubgroupSizeControl = rtx.supportsWorkgroupMemoryExplicitLayout = true;
    rtx.dlssNrWaveLanes = 32u;
    rtx.maxComputeSharedMemorySize = 49152u;
    usvkIntersectEnabledCapabilities(&rtx, NULL, &derived);
    CHECK(derived.supportsDlssNrWave32 && !derived.supportsDlssNrCoopMatFp16 && !derived.supportsDlssNrCoopMatFp8);
    CHECK(usvkSelectBestNrTier(&derived, NULL) == USVK_NR_TIER_WAVE32_SW);
    /* FSR 4's FP8 shaders need AMD's matrix sizes too, whatever features the card has. */
    CHECK(!derived.supportsFsr4Fp8 && !derived.supportsFsr4Mlfg);
    CHECK(usvkSelectBestFsr4Variant(&derived, NULL, &found) == USVK_FSR4_VARIANT_412_RDNA3 && found);
    /* The same card from AMD: FP16 matrices, unless it has FP8 ones, which means RDNA4's layout. */
    rtx.vendorId = USVK_VENDOR_AMD;
    rtx.maxComputeSharedMemorySize = 65536u;
    rtx.supportsCooperativeMatrix = rtx.supportsVulkanMemoryModelDeviceScope = true;
    rtx.supportsFloat8 = rtx.supportsFloat8CooperativeMatrix = rtx.supportsCooperativeMatrixConversions = true;
    usvkIntersectEnabledCapabilities(&rtx, NULL, &derived);
    CHECK(derived.supportsDlssNrCoopMatFp8 && !derived.supportsDlssNrCoopMatFp16);
    rtx.supportsCooperativeMatrixConversions = false;
    usvkIntersectEnabledCapabilities(&rtx, NULL, &derived);
    CHECK(!derived.supportsDlssNrCoopMatFp8 && derived.supportsDlssNrCoopMatFp16);
    rtx.vendorId = USVK_VENDOR_NVIDIA;
    rtx.maxComputeSharedMemorySize = 16384u;
    usvkIntersectEnabledCapabilities(&rtx, NULL, &derived);
    CHECK(!derived.supportsDlssNrWave32);

    /* Options go by position in their list, whatever the values there are. */
    const UsVkInstalledAssets none = {0};
    UsVkChoiceAvailability choices[32];
    char text[512];
    for (uint32_t i = 0; i < usvkScalerOptionGetCount(); ++i) {
        const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor((UsVkScalerOptionId)i);
        CHECK(usvkEvaluateOption(&rdna4, NULL, (UsVkScalerOptionId)i, choices, 32u) == o->choiceCount);
        for (size_t c = 0; o->type == USVK_OPTION_TYPE_BOOL && c < o->choiceCount; ++c)
            CHECK(choices[c].available);
    }
    const UsVkOptionDescriptor *variants = usvkScalerOptionGetDescriptor(USVK_OPTION_FSR4_VARIANT);
    CHECK(usvkEvaluateOption(&rdna4, &assets, USVK_OPTION_FSR4_VARIANT, choices, 32u) == variants->choiceCount);
    for (size_t c = 1; c < variants->choiceCount; ++c)
        CHECK(choices[c].available == fsr4Avail[variants->choices[c].value].available);

    UsVkSettings settings;
    usvkSettingsInit(&settings, "fsr4");
    usvkDescribeUnavailable(&rdna4, &none, &settings, text, sizeof(text));
    CHECK(text[0] != '\0');
    usvkDescribeUnavailable(&rdna4, &none, &settings, text, 8u);
    CHECK(strlen(text) < 8u);

    /* Auto frame generation follows the scaler that Auto stands for. */
    UsVkFrameGenBackend chosen, automatic;
    settings.scaler = usvkResolveAutoScaler(&rdna4, NULL);
    CHECK(usvkSelectFrameGen(&rdna4, NULL, &settings, &chosen, NULL));
    settings.scaler = USVK_SCALER_AUTO;
    CHECK(usvkSelectFrameGen(&rdna4, NULL, &settings, &automatic, NULL) && automatic == chosen);

    char report[8192];
    const uint32_t length = usvkWriteReport(&rdna4, NULL, report, sizeof(report));
    CHECK(length == strlen(report) && length > 200u && length < sizeof(report));
    for (int row = 0; usvkScalerGetMenuScaler((uint32_t)row) >= 0; ++row) {
        const UsVkScalerId id = (UsVkScalerId)usvkScalerGetMenuScaler((uint32_t)row);
        CHECK(id == USVK_SCALER_OFF || id == USVK_SCALER_AUTO || strstr(report, usvkScalerGetDescriptor(id)->label));
    }
    CHECK(usvkWriteReport(&rdna4, NULL, text, 16u) == length && strlen(text) == 15u);

    /* A card that can run none of the frame generators cannot turn it on. */
    const UsVkGpuCapabilities bare = {0};
    CHECK(usvkEvaluateOption(&bare, NULL, USVK_OPTION_FRAME_GEN, choices, 32u) == 2u);
    CHECK(choices[0].available && !choices[1].available && choices[1].reason[0]);

    UsVkColorDescription color;
    usvkDescribeColor(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, &color);
    CHECK(!color.hdr && !color.linear && color.transferFunction == USVK_FRAMEGEN_TRANSFER_SRGB);
    usvkDescribeColor(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT, &color);
    CHECK(color.hdr && !color.linear && color.transferFunction == USVK_FRAMEGEN_TRANSFER_PQ && color.maxLuminance > 0.0f);
    usvkDescribeColor(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT, &color);
    CHECK(color.hdr && color.linear && color.transferFunction == USVK_FRAMEGEN_TRANSFER_SCRGB);
    CHECK(color.frameGenFlags & USVK_FRAMEGEN_FLAG_LINEAR_COLOR);

    return failures == 0 ? 0 : 1;
}
