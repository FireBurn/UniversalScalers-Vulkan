/* SPDX-License-Identifier: MIT */
#include "ffx_vk_scaler_catalog.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main(void)
{
    CHECK(!ffxVkScalerModel(-1));
    CHECK(!ffxVkScalerModel(FFX_VK_SCALER_COUNT));
    CHECK(!ffxVkScalerOption(-1));
    CHECK(!ffxVkScalerOption(FFX_VK_SCALER_OPTION_COUNT));
    CHECK(!ffxVkScalerOptionValueValid(-1, 0, 0));
    CHECK(!ffxVkScalerOptionValueValid(1, -1, 0));
    CHECK(!ffxVkScalerOptionValueValid(1, 100, 0));
    for (int m = 0; m < FFX_VK_SCALER_COUNT; ++m) {
        const FfxVkScalerModel *model = ffxVkScalerModel(m);
        CHECK((int)model->id == m && model->key[0] && model->label[0]);
        for (int n = 0; n < m; ++n)
            CHECK(strcmp(model->key, ffxVkScalerModel(n)->key));
        for (int o = 0; o < FFX_VK_SCALER_OPTION_COUNT; ++o) {
            const FfxVkScalerOption *option = ffxVkScalerOption(o);
            bool supported = ffxVkScalerHasOption(m, o);
            CHECK(ffxVkScalerOptionVisible(m, o, NULL) == supported);
            CHECK(ffxVkScalerOptionValueValid(m, o, option->defaultValue) == supported);
            CHECK(!ffxVkScalerOptionValueValid(m, o, NAN));
            CHECK(!ffxVkScalerOptionValueValid(m, o, INFINITY));
            CHECK(!ffxVkScalerOptionValueValid(m, o, option->minimum - 1));
            CHECK(!ffxVkScalerOptionValueValid(m, o, option->maximum + 1));
        }
    }
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_OFF, FFX_VK_SCALER_OPTION_QUALITY));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_INTEL_XESS, FFX_VK_SCALER_OPTION_AUTO_EXPOSURE));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_DLSS, FFX_VK_SCALER_OPTION_SHARPNESS));
    CHECK(!ffxVkScalerOptionConfigurable(-1, 0, NULL, ~0u));
    CHECK(!ffxVkScalerOptionConfigurable(FFX_VK_SCALER_COUNT, 0, NULL, ~0u));
    CHECK(!ffxVkScalerOptionConfigurable(FFX_VK_SCALER_FSR4_NEURAL, 0, NULL, 0));
    CHECK(ffxVkScalerOptionConfigurable(FFX_VK_SCALER_FSR4_NEURAL, 0, NULL, 1u << FFX_VK_SCALER_FSR4_NEURAL));
    CHECK(!ffxVkScalerOptionValueValid(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_QUALITY, 1.5f));
    CHECK(!ffxVkScalerOptionValueValid(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_AUTO_EXPOSURE, 0.5f));
    CHECK(ffxVkScalerOptionValueValid(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_SHARPNESS, 0.333f));
    float settings[FFX_VK_SCALER_OPTION_COUNT] = { 2, 0.4f, 0, 1, 0, 0 };
    CHECK(!ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_QUALITY, settings));
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_SHARPNESS, settings));
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_VARIANT, settings));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_VARIANT));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_FSR3_1_4, FFX_VK_SCALER_OPTION_VARIANT));
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR3_1_5, FFX_VK_SCALER_OPTION_QUALITY, settings));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_DLSS, FFX_VK_SCALER_OPTION_DLSS_PRESET));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_DLSS, FFX_VK_SCALER_OPTION_DLSS_BACKEND));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_INTEL_XESS, FFX_VK_SCALER_OPTION_XESS_VARIANT));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_QUALCOMM_SGSR2, FFX_VK_SCALER_OPTION_QUALITY));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_QUALCOMM_SGSR2, FFX_VK_SCALER_OPTION_SHARPNESS));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_NIS, FFX_VK_SCALER_OPTION_QUALITY));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_NIS, FFX_VK_SCALER_OPTION_SHARPNESS));
    settings[FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION] = 0;
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_QUALITY, settings));
    CHECK(settings[FFX_VK_SCALER_OPTION_QUALITY] == 2);
    CHECK(ffxVkScalerModel(FFX_VK_SCALER_INTEL_XESS)->implementation == FFX_VK_SCALER_IMPLEMENTATION_NATIVE);
    CHECK(ffxVkScalerModel(FFX_VK_SCALER_NVIDIA_DLSS)->implementation == FFX_VK_SCALER_IMPLEMENTATION_NATIVE);

    CHECK(!ffxVkScalerModelByDisplayOrder(-1));
    CHECK(!ffxVkScalerModelByDisplayOrder(FFX_VK_SCALER_COUNT));
    unsigned seen = 0u;
    for (int i = 0; i < FFX_VK_SCALER_COUNT; ++i) {
        const FfxVkScalerModel *m = ffxVkScalerModelByDisplayOrder(i);
        CHECK(m != NULL);
        seen |= (1u << (unsigned)m->id);
    }
    CHECK(seen == ((1u << FFX_VK_SCALER_COUNT) - 1u));
    CHECK(ffxVkScalerModelByDisplayOrder(0)->id == FFX_VK_SCALER_OFF);
    CHECK(ffxVkScalerModelByDisplayOrder(1)->id == FFX_VK_SCALER_UNIFIED_AUTO);
    CHECK(ffxVkScalerModelByDisplayOrder(2)->id == FFX_VK_SCALER_FSR3_1_4);
    CHECK(ffxVkScalerModelByDisplayOrder(3)->id == FFX_VK_SCALER_FSR3_1_5);
    CHECK(ffxVkScalerModelByDisplayOrder(4)->id == FFX_VK_SCALER_FSR4_NEURAL);
    CHECK(ffxVkScalerModelByDisplayOrder(5)->id == FFX_VK_SCALER_NVIDIA_NIS);
    CHECK(ffxVkScalerModelByDisplayOrder(6)->id == FFX_VK_SCALER_NVIDIA_DLSS);
    CHECK(ffxVkScalerModelByDisplayOrder(7)->id == FFX_VK_SCALER_INTEL_XESS);
    CHECK(ffxVkScalerModelByDisplayOrder(8)->id == FFX_VK_SCALER_QUALCOMM_SGSR2);

    /* String key <-> integer value helpers */
    CHECK(strcmp(ffxVkScalerOptionValueToKey(FFX_VK_SCALER_OPTION_VARIANT, 1), "412_i8_2") == 0);
    CHECK(strcmp(ffxVkScalerOptionValueToKey(FFX_VK_SCALER_OPTION_VARIANT, 999), "auto") == 0);
    CHECK(ffxVkScalerOptionValueToKey(FFX_VK_SCALER_OPTION_SHARPNESS, 0) == NULL);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_VARIANT, "412_i8_2") == 1);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_VARIANT, "NAVI2") == 1);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_VARIANT, "lite") == 2);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_VARIANT, "3") == 3);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_VARIANT, "412_fp8") == 5);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_VARIANT, "rdna4") == 5);
    CHECK(strcmp(ffxVkScalerOptionValueToKey(FFX_VK_SCALER_OPTION_VARIANT, 5), "412_fp8") == 0);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_XESS_VARIANT, "dp4a") == 2);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_XESS_VARIANT, "spatial") == 3);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_DLSS_BACKEND, "wmma") == 2);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_DLSS_BACKEND, "generic") == 3);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_VARIANT, "bogus") == 0);
    CHECK(strcmp(ffxVkScalerOptionValueToKey(FFX_VK_SCALER_OPTION_DLSS_PRESET, 2), "m") == 0);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_DLSS_PRESET, "K") == 1);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_DLSS_PRESET, "5") == 5);
    CHECK(ffxVkScalerOptionKeyToValue(FFX_VK_SCALER_OPTION_DLSS_PRESET, "") == 0);

    /* Master scaler string key <-> ID helpers and vendor-grouped order */
    for (int m = 0; m < FFX_VK_SCALER_COUNT; ++m) {
        const char *key = ffxVkScalerIdToKey(m);
        CHECK(key && key[0]);
        CHECK((int)ffxVkScalerKeyToId(key) == m);
        char num[16];
        snprintf(num, sizeof(num), "%d", m);
        CHECK((int)ffxVkScalerKeyToId(num) == m);
    }
    CHECK(strcmp(ffxVkScalerIdToKey(-1), "off") == 0);
    CHECK(strcmp(ffxVkScalerIdToKey(999), "off") == 0);
    CHECK(ffxVkScalerKeyToId(NULL) == FFX_VK_SCALER_OFF);
    CHECK(ffxVkScalerKeyToId("") == FFX_VK_SCALER_OFF);
    CHECK(ffxVkScalerKeyToId("none") == FFX_VK_SCALER_OFF);
    CHECK(ffxVkScalerKeyToId("native") == FFX_VK_SCALER_OFF);
    CHECK(ffxVkScalerKeyToId("q2rtx") == FFX_VK_SCALER_OFF);
    CHECK(ffxVkScalerKeyToId("unified") == FFX_VK_SCALER_UNIFIED_AUTO);
    CHECK(ffxVkScalerKeyToId("fsr3") == FFX_VK_SCALER_FSR3_1_4);
    CHECK(ffxVkScalerKeyToId("FSR3_1_4") == FFX_VK_SCALER_FSR3_1_4);
    CHECK(ffxVkScalerKeyToId("fsr316") == FFX_VK_SCALER_FSR3_1_5);
    CHECK(ffxVkScalerKeyToId("fsr412") == FFX_VK_SCALER_FSR4_NEURAL);
    CHECK(ffxVkScalerKeyToId("nvidia_nis") == FFX_VK_SCALER_NVIDIA_NIS);
    CHECK(ffxVkScalerKeyToId("d4r") == FFX_VK_SCALER_NVIDIA_DLSS);
    CHECK(ffxVkScalerKeyToId("intel_xess") == FFX_VK_SCALER_INTEL_XESS);
    CHECK(ffxVkScalerKeyToId("qualcomm_sgsr2") == FFX_VK_SCALER_QUALCOMM_SGSR2);
    CHECK(ffxVkScalerKeyToId("bogus") == FFX_VK_SCALER_OFF);

    /* DLSS 5 Neural Rendering catalog */
    CHECK(!ffxVkNeuralRenderMode(-1));
    CHECK(!ffxVkNeuralRenderMode(FFX_VK_NR_COUNT));
    CHECK(!ffxVkNeuralRenderOption(-1));
    CHECK(!ffxVkNeuralRenderOption(FFX_VK_NR_OPTION_COUNT));
    for (int m = 0; m < FFX_VK_NR_COUNT; ++m) {
        const FfxVkNeuralRenderMode *mode = ffxVkNeuralRenderMode(m);
        CHECK(mode && (int)mode->id == m && mode->key[0] && mode->label[0]);
    }
    CHECK(!ffxVkNeuralRenderHasOption(FFX_VK_NR_OFF, FFX_VK_NR_OPTION_STYLE));
    CHECK(!ffxVkNeuralRenderOptionVisible(FFX_VK_NR_OFF, FFX_VK_NR_OPTION_STYLE));
    CHECK(ffxVkNeuralRenderOptionVisible(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_STYLE));
    CHECK(!ffxVkNeuralRenderOptionConfigurable(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_STYLE, 1u << FFX_VK_NR_OFF));
    CHECK(ffxVkNeuralRenderOptionConfigurable(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_STYLE, 1u << FFX_VK_NR_AUTO));
    CHECK(ffxVkNeuralRenderOptionValueValid(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_SCALE, 0.0f));
    CHECK(!ffxVkNeuralRenderOptionValueValid(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_SCALE, 0.1f));
    CHECK(ffxVkNeuralRenderOptionValueValid(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_SCALE, 0.5f));
    CHECK(ffxVkNeuralRenderOptionValueValid(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_INTENSITY, 0.75f));
    CHECK(!ffxVkNeuralRenderOptionValueValid(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_STYLE, 1.5f));
    CHECK(strcmp(ffxVkNeuralRenderModeToKey(FFX_VK_NR_OFF), "off") == 0);
    CHECK(strcmp(ffxVkNeuralRenderModeToKey(FFX_VK_NR_AUTO), "auto") == 0);
    CHECK(strcmp(ffxVkNeuralRenderModeToKey(FFX_VK_NR_SMALL_FP8), "small_fp8") == 0);
    CHECK(strcmp(ffxVkNeuralRenderModeToKey(99), "off") == 0);
    CHECK(ffxVkNeuralRenderKeyToMode("off") == FFX_VK_NR_OFF);
    CHECK(ffxVkNeuralRenderKeyToMode("auto") == FFX_VK_NR_AUTO);
    CHECK(ffxVkNeuralRenderKeyToMode("ON") == FFX_VK_NR_AUTO);
    CHECK(ffxVkNeuralRenderKeyToMode("small_fp8") == FFX_VK_NR_SMALL_FP8);
    CHECK(ffxVkNeuralRenderKeyToMode("1") == FFX_VK_NR_AUTO);
    CHECK(ffxVkNeuralRenderKeyToMode("2") == FFX_VK_NR_SMALL_FP8);
    CHECK(ffxVkNeuralRenderKeyToMode("bogus") == FFX_VK_NR_OFF);
    CHECK(strcmp(ffxVkNeuralRenderOptionValueToKey(FFX_VK_NR_OPTION_STYLE, 1), "natural") == 0);
    CHECK(ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_STYLE, "CINEMATIC") == 2);
    CHECK(ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_STYLE, "1") == 1);
    CHECK(ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_STYLE, "bogus") == 0);
    CHECK(ffxVkNeuralRenderHasOption(FFX_VK_NR_AUTO, FFX_VK_NR_OPTION_TIER));
    CHECK(ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_TIER, "coopmat_fp8") == 3);
    CHECK(ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_TIER, "wave32_sw") == 1);
    CHECK(strcmp(ffxVkNeuralRenderOptionValueToKey(FFX_VK_NR_OPTION_TIER, 2), "coopmat_fp16") == 0);
    return 0;
}
