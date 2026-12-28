/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Tests UniversalScalers::Catalog (zero Vulkan dependency).
 */

#include "usvk_catalog.h"

#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        ++failures; \
    } \
} while (0)

int main(void)
{
    for (int i = 0; i < USVK_SCALER_COUNT; ++i) {
        const UsVkScalerDescriptor *d = usvkScalerGetDescriptor((UsVkScalerId)i);
        CHECK(d != NULL);
        CHECK(d->id == (UsVkScalerId)i);
        CHECK(d->key && d->key[0] != '\0');
        CHECK(d->label && d->label[0] != '\0');
        CHECK(usvkScalerGetIdByKey(d->key) == d->id);
        CHECK(strcmp(usvkScalerGetKey(d->id), d->key) == 0);
    }

    CHECK(usvkScalerGetDescriptor((UsVkScalerId)-1) == NULL);
    CHECK(usvkScalerGetDescriptor(USVK_SCALER_COUNT) == NULL);

    /* Alias parsing */
    CHECK(usvkScalerGetIdByKey("none") == USVK_SCALER_OFF);
    CHECK(usvkScalerGetIdByKey("native") == USVK_SCALER_OFF);
    CHECK(usvkScalerGetIdByKey("fsr316") == USVK_SCALER_FSR3);
    CHECK(usvkScalerGetIdByKey("fsr412") == USVK_SCALER_FSR4);
    CHECK(usvkScalerGetIdByKey("xess2") == USVK_SCALER_XESS);
    CHECK(usvkScalerGetIdByKey("d4r") == USVK_SCALER_DLSS);
    CHECK(usvkScalerGetIdByKey("dlss5") == USVK_SCALER_DLSS5);
    CHECK(usvkScalerGetIdByKey("dlss_nr") == USVK_SCALER_DLSS5);
    CHECK(usvkScalerGetIdByKey("nvidia_nis") == USVK_SCALER_NIS);
    CHECK(usvkScalerGetIdByKey("qualcomm_sgsr2") == USVK_SCALER_SGSR2);
    CHECK(usvkScalerGetIdByKey("unified") == USVK_SCALER_AUTO);

    /* Option visibility & validity */
    CHECK(!usvkScalerOptionVisible(USVK_SCALER_OFF, USVK_OPTION_QUALITY));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR4, USVK_OPTION_FSR4_VARIANT));
    CHECK(!usvkScalerOptionVisible(USVK_SCALER_FSR3, USVK_OPTION_FSR4_VARIANT));
    CHECK(!usvkScalerOptionVisible(USVK_SCALER_AUTO, USVK_OPTION_FSR4_VARIANT));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR3, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR3, USVK_OPTION_FRAME_GEN_MULTIPLIER));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR3, USVK_OPTION_FRAME_GEN_MIN_FPS));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR4, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR4, USVK_OPTION_FRAME_GEN_MULTIPLIER));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR4, USVK_OPTION_FRAME_GEN_MIN_FPS));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_XESS, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS5, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_SGSR2, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_NIS, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR1, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_SGSR1, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerGetIdByKey("fsr1") == USVK_SCALER_FSR1);
    CHECK(usvkScalerGetIdByKey("sgsr1") == USVK_SCALER_SGSR1);
    CHECK(usvkScalerGetIdByKey("arm_asr") == USVK_SCALER_ASR);
    CHECK(usvkScalerOptionVisible(USVK_SCALER_ASR, USVK_OPTION_REACTIVE_MASK));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_AUTO, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS, USVK_OPTION_FRAME_GEN_BACKEND));
    CHECK(usvkScalerOptionKeyToValue(USVK_OPTION_FRAME_GEN_BACKEND, "dlss") == USVK_FRAMEGEN_CHOICE_DLSS);
    CHECK(usvkScalerOptionVisible(USVK_SCALER_XESS, USVK_OPTION_XESS_VARIANT));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS, USVK_OPTION_DLSS_BACKEND));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS, USVK_OPTION_DLSS_PRESET));
    CHECK(!usvkScalerOptionVisible(USVK_SCALER_DLSS5, USVK_OPTION_QUALITY));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_SCALE));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_INTENSITY));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_STYLE));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_TEMPORAL));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_TIER));
    CHECK(usvkScalerOptionKeyToValue(USVK_OPTION_DLSS5_MODEL, "small_fp8") == USVK_NR_SMALL_FP8);
    CHECK(usvkScalerOptionKeyToValue(USVK_OPTION_DLSS5_MODEL, "off") == USVK_NR_AUTO);
    CHECK(!usvkScalerOptionValueValid(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_MODEL, 0.0f));
    CHECK(usvkScalerOptionValueValid(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_SCALE, 0.0f));
    CHECK(!usvkScalerOptionValueValid(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_SCALE, 0.1f));
    CHECK(usvkScalerOptionValueValid(USVK_SCALER_DLSS5, USVK_OPTION_DLSS5_SCALE, 0.5f));
    CHECK(!usvkScalerOptionVisible(USVK_SCALER_NIS, USVK_OPTION_REACTIVE_MASK));

    CHECK(usvkScalerOptionValueValid(USVK_SCALER_FSR4, USVK_OPTION_SHARPNESS, 0.5f));
    CHECK(!usvkScalerOptionValueValid(USVK_SCALER_FSR4, USVK_OPTION_SHARPNESS, 1.5f));
    CHECK(usvkScalerOptionKeyToValue(USVK_OPTION_FSR4_VARIANT, "412_fp8") == USVK_FSR4_VARIANT_412_FP8);
    CHECK(usvkScalerOptionKeyToValue(USVK_OPTION_FSR4_VARIANT, "rdna2") == USVK_FSR4_VARIANT_412_NAVI2);
    CHECK(strcmp(usvkScalerOptionValueToKey(USVK_OPTION_FSR4_VARIANT, USVK_FSR4_VARIANT_412_NAVI2), "412_i8_2") == 0);

    CHECK(usvkQualityPresetGetUpscaleFactor(USVK_QUALITY_QUALITY) == 1.5f);
    CHECK(usvkQualityPresetGetUpscaleFactor(USVK_QUALITY_PERFORMANCE) == 2.0f);
    CHECK(usvkQualityPresetFromKey("balanced") == USVK_QUALITY_BALANCED);
    CHECK(strcmp(usvkQualityPresetGetKey(USVK_QUALITY_ULTRA_PERFORMANCE), "ultra_performance") == 0);

    /* Neural rendering catalog */
    for (int i = 0; i < USVK_NR_MODE_COUNT; ++i) {
        const UsVkNrDescriptor *nr = usvkNrGetDescriptor((UsVkNrModeId)i);
        CHECK(nr != NULL);
        CHECK(usvkNrGetModeByKey(nr->key) == nr->id);
    }
    CHECK(usvkNrGetModeByKey("on") == USVK_NR_AUTO);
    CHECK(!usvkNrOptionVisible(USVK_NR_OFF, USVK_NR_OPTION_INTENSITY));
    CHECK(usvkNrOptionVisible(USVK_NR_AUTO, USVK_NR_OPTION_TIER));
    CHECK(usvkNrOptionValueValid(USVK_NR_AUTO, USVK_NR_OPTION_SCALE, 0.0f));
    CHECK(usvkNrOptionValueValid(USVK_NR_AUTO, USVK_NR_OPTION_SCALE, 0.5f));
    CHECK(!usvkNrOptionValueValid(USVK_NR_AUTO, USVK_NR_OPTION_SCALE, 0.1f));

    return failures == 0 ? 0 : 1;
}
