/* SPDX-License-Identifier: MIT
 * Engine-independent scaler settings. No Vulkan device or UI is required.
 * Stable model IDs preserve the existing master-scaler API values.
 */
#ifndef FFX_VK_SCALER_CATALOG_H
#define FFX_VK_SCALER_CATALOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>

typedef enum FfxVkMasterScalerId {
    FFX_VK_SCALER_OFF = 0,
    FFX_VK_SCALER_UNIFIED_AUTO = 1,
    FFX_VK_SCALER_FSR3_1_4 = 2,
    FFX_VK_SCALER_FSR3_1_5 = 3,
    FFX_VK_SCALER_FSR4_NEURAL = 4,
    FFX_VK_SCALER_NVIDIA_NIS = 5,
    FFX_VK_SCALER_NVIDIA_DLSS = 6,
    FFX_VK_SCALER_INTEL_XESS = 7,
    FFX_VK_SCALER_QUALCOMM_SGSR2 = 8,
    FFX_VK_SCALER_COUNT = 9
} FfxVkMasterScalerId;

typedef enum FfxVkScalerOptionId {
    FFX_VK_SCALER_OPTION_QUALITY,
    FFX_VK_SCALER_OPTION_SHARPNESS,
    FFX_VK_SCALER_OPTION_AUTO_EXPOSURE,
    FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION,
    FFX_VK_SCALER_OPTION_VARIANT,
    FFX_VK_SCALER_OPTION_DLSS_PRESET,
    FFX_VK_SCALER_OPTION_XESS_VARIANT,
    FFX_VK_SCALER_OPTION_DLSS_BACKEND,
    FFX_VK_SCALER_OPTION_COUNT
} FfxVkScalerOptionId;

typedef enum FfxVkScalerOptionType {
    FFX_VK_SCALER_OPTION_ENUM,
    FFX_VK_SCALER_OPTION_RANGE,
    FFX_VK_SCALER_OPTION_BOOL
} FfxVkScalerOptionType;

typedef enum FfxVkScalerImplementation {
    FFX_VK_SCALER_IMPLEMENTATION_NONE,
    FFX_VK_SCALER_IMPLEMENTATION_NATIVE,
    FFX_VK_SCALER_IMPLEMENTATION_SPATIAL_PROTOTYPE,
    FFX_VK_SCALER_IMPLEMENTATION_AUTO
} FfxVkScalerImplementation;

typedef struct FfxVkScalerChoice {
    const char *label;
    int value;
    const char *key;
} FfxVkScalerChoice;

typedef struct FfxVkScalerOption {
    FfxVkScalerOptionId id;
    const char *key; /* Stable persistence key, not an engine cvar. */
    const char *label;
    const char *description;
    FfxVkScalerOptionType type;
    float defaultValue, minimum, maximum, step;
    const FfxVkScalerChoice *choices;
    size_t choiceCount;
} FfxVkScalerOption;

typedef struct FfxVkScalerModel {
    FfxVkMasterScalerId id;
    const char *key;
    const char *label;
    const char *description;
    FfxVkScalerImplementation implementation;
    unsigned optionMask;
} FfxVkScalerModel;

/* Describes implemented paths, not a claim of device support. Consumers must
 * query pipeline creation/capabilities and report the active fallback/reason.
 * Prototype entries deliberately do not claim recovered vendor inference.
 */
static inline const FfxVkScalerModel *ffxVkScalerModel(int id)
{
    static const FfxVkScalerModel models[] = {
        { FFX_VK_SCALER_OFF, "off", "Off / Native", "Use the engine's native rendering and anti-aliasing.", FFX_VK_SCALER_IMPLEMENTATION_NONE, 0 },
        { FFX_VK_SCALER_UNIFIED_AUTO, "auto", "Automatic", "Select a backend at runtime. See active-provider diagnostics for the result and fallback reason.", FFX_VK_SCALER_IMPLEMENTATION_AUTO, 3 },
        { FFX_VK_SCALER_FSR3_1_4, "fsr314", "AMD FSR 3.1.4", "FSR 3.1.4 temporal reconstruction.", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3 },
        { FFX_VK_SCALER_FSR3_1_5, "fsr315", "AMD FSR 3.1.6", "FSR 3.1.6 temporal reconstruction (AMD FSR SDK v2.4.0).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3 },
        { FFX_VK_SCALER_FSR4_NEURAL, "fsr4", "AMD FSR 4", "FSR 4.1.2 native Vulkan model pipeline (FP8 WMMA on RDNA4; INT8/DP4a on RDNA3/RDNA2+). Device and asset availability are checked at runtime.", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 31 },
        { FFX_VK_SCALER_NVIDIA_NIS, "nis", "NVIDIA Image Scaling (NIS)", "NVIDIA Image Scaling v1.0.3 (single-pass directional spatial upscaler & sharpener, card-agnostic).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3 },
        { FFX_VK_SCALER_NVIDIA_DLSS, "dlss", "NVIDIA DLSS 4.5 / d4r", "Native Vulkan DLSS 4.5 / d4r Swin Transformer Models K, M, and L with DFN reconstruction.", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 1u | (1u << FFX_VK_SCALER_OPTION_DLSS_PRESET) | (1u << FFX_VK_SCALER_OPTION_DLSS_BACKEND) },
        { FFX_VK_SCALER_INTEL_XESS, "xess", "Intel XeSS 2.0.2 / 3.0", "Recovered XeSS 2.0.2 INT8/DP4a 14-pass U-Net with XeSS 3.0.2 presets (Native AA, Ultra Quality, Quality, Balanced, Performance).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3u | (1u << FFX_VK_SCALER_OPTION_XESS_VARIANT) },
        { FFX_VK_SCALER_QUALCOMM_SGSR2, "sgsr2", "Qualcomm SGSR 2", "Qualcomm Snapdragon Game Super Resolution 2 (2-pass temporal compute, card-agnostic).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 1 }
    };
    return id >= 0 && id < FFX_VK_SCALER_COUNT ? &models[id] : NULL;
}

/* Enum order matches vendor/generation display order 1:1. */
static inline const FfxVkScalerModel *ffxVkScalerModelByDisplayOrder(int index)
{
    return ffxVkScalerModel(index);
}

static inline const FfxVkScalerOption *ffxVkScalerOption(int id)
{
    static const FfxVkScalerChoice quality[] = {
        { "Native AA", 0, "native" }, { "Quality", 1, "quality" },
        { "Balanced", 2, "balanced" }, { "Performance", 3, "performance" },
        { "Ultra Performance", 4, "ultra_performance" }
    };
    static const FfxVkScalerChoice boolean[] = {
        { "Off", 0, "off" }, { "On", 1, "on" }
    };
    static const FfxVkScalerChoice variants[] = {
        { "Auto (Best For GPU)", 0, "auto" },
        { "4.1.2 FP8 WMMA (RDNA4)", 5, "412_fp8" },
        { "4.1.2 i8 (RDNA3 29-Pass)", 3, "412_i8" },
        { "4.1.2 i8_2 (Navi2 / RDNA2)", 1, "412_i8_2" },
        { "4.1.2 lite_i8 (Lite 12-Pass)", 2, "412_lite_i8" },
        { "v07 i8 (Legacy)", 4, "v07_i8" }
    };
    static const FfxVkScalerChoice dlssPresets[] = {
        { "Auto (By Quality)", 0, "auto" },
        { "Model E (DLSS 3 CNN)", 5, "e" },
        { "Model J (DLSS 4 Legacy Transf.)", 4, "j" },
        { "Model K (DLSS 4 Quality)", 1, "k" },
        { "Model M (DLSS 4.5 Perf)", 2, "m" },
        { "Model L (DLSS 4.5 Ultra Perf)", 3, "l" }
    };
    static const FfxVkScalerChoice xessVariants[] = {
        { "Auto (Best For GPU)", 0, "auto" },
        { "XeSS XMX (Intel Arc)", 1, "xmx" },
        { "XeSS 2.0.2 DP4a (14-Pass)", 2, "dp4a" },
        { "Spatial Prototype", 3, "spatial" }
    };
    static const FfxVkScalerChoice dlssBackends[] = {
        { "Auto (Best For GPU)", 0, "auto" },
        { "Tensor Cores (NVIDIA RTX)", 1, "tensor" },
        { "AMD WMMA (RDNA3 / RDNA4)", 2, "wmma" },
        { "Generic Vulkan Compute", 3, "generic" }
    };
    static const FfxVkScalerOption options[] = {
        { FFX_VK_SCALER_OPTION_QUALITY, "quality", "quality", "Input resolution: Native AA 100%, Quality 67%, Balanced 59%, Performance 50%, Ultra Performance 33%.", FFX_VK_SCALER_OPTION_ENUM, 3, 0, 4, 1, quality, 5 },
        { FFX_VK_SCALER_OPTION_SHARPNESS, "sharpness", "sharpening", "Reconstruction sharpening amount; zero disables sharpening.", FFX_VK_SCALER_OPTION_RANGE, 0, 0, 1, 0.05f, NULL, 0 },
        { FFX_VK_SCALER_OPTION_AUTO_EXPOSURE, "auto_exposure", "auto exposure", "Use the model's automatic exposure. Changing this resets temporal history.", FFX_VK_SCALER_OPTION_BOOL, 0, 0, 1, 1, boolean, 2 },
        { FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION, "dynamic_resolution", "dynamic-resolution model", "Use the dynamic-resolution model instead of a fixed quality preset. Configure the engine's resolution controller separately.", FFX_VK_SCALER_OPTION_BOOL, 0, 0, 1, 1, boolean, 2 },
        { FFX_VK_SCALER_OPTION_VARIANT, "variant", "neural model variant", "FSR 4.1.2 pipeline variant: Auto picks FP8 WMMA on RDNA4, INT8 on RDNA3, INT8_2 on RDNA2.", FFX_VK_SCALER_OPTION_ENUM, 0, 0, 5, 1, variants, 6 },
        { FFX_VK_SCALER_OPTION_DLSS_PRESET, "dlss_preset", "dlss preset", "DLSS / d4r model preset: Auto selects K/M/L; includes legacy Models J and E.", FFX_VK_SCALER_OPTION_ENUM, 0, 0, 5, 1, dlssPresets, 6 },
        { FFX_VK_SCALER_OPTION_XESS_VARIANT, "xess_variant", "xess backend", "XeSS execution path: Auto picks XMX (Intel Arc) or DP4a U-Net, with Spatial fallback.", FFX_VK_SCALER_OPTION_ENUM, 0, 0, 3, 1, xessVariants, 4 },
        { FFX_VK_SCALER_OPTION_DLSS_BACKEND, "dlss_backend", "dlss backend", "DLSS / d4r execution backend: Auto picks Tensor Cores, AMD WMMA, or Generic Vulkan.", FFX_VK_SCALER_OPTION_ENUM, 0, 0, 3, 1, dlssBackends, 4 }
    };
    return id >= 0 && id < FFX_VK_SCALER_OPTION_COUNT ? &options[id] : NULL;
}

static inline bool ffxVkScalerHasOption(int model, int option)
{
    const FfxVkScalerModel *m = ffxVkScalerModel(model);
    return m && option >= 0 && option < FFX_VK_SCALER_OPTION_COUNT &&
        (m->optionMask & (1u << option)) != 0;
}

/* values is indexed by FfxVkScalerOptionId; NULL uses descriptor defaults. */
static inline bool ffxVkScalerOptionVisible(int model, int option, const float *values)
{
    if (!ffxVkScalerHasOption(model, option))
        return false;
    if (option == FFX_VK_SCALER_OPTION_QUALITY &&
        ffxVkScalerHasOption(model, FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION)) {
        float dynamic = values ? values[FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION] :
            ffxVkScalerOption(FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION)->defaultValue;
        return dynamic == 0;
    }
    return true;
}

static inline bool ffxVkScalerOptionValueValid(int model, int option, float value)
{
    const FfxVkScalerOption *o = ffxVkScalerOption(option);
    if (!ffxVkScalerHasOption(model, option) || !isfinite(value) ||
        value < o->minimum || value > o->maximum)
        return false;
    if (o->type == FFX_VK_SCALER_OPTION_RANGE)
        return true; /* step is a UI increment, not quantization of inference. */
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (value == (float)o->choices[i].value)
            return true;
    return false;
}

/* readyModels comes from successfully created runtime contexts, not PCI
 * vendor IDs or theoretical hardware support. Unavailable choices can remain
 * listed with a reason, but must not expose ineffective tuning controls. */
static inline bool ffxVkScalerOptionConfigurable(int model, int option,
    const float *values, unsigned readyModels)
{
    return ffxVkScalerModel(model) && (readyModels & (1u << model)) != 0 &&
        ffxVkScalerOptionVisible(model, option, values);
}

static inline bool ffxVkScalerStrCaseEq_(const char *a, const char *b)
{
    if (!a || !b)
        return false;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb)
            return false;
    }
    return *a == *b;
}

/* Map an enum option's integer value to its canonical string key (or NULL for ranges). */
static inline const char *ffxVkScalerOptionValueToKey(int optionId, int value)
{
    const FfxVkScalerOption *o = ffxVkScalerOption(optionId);
    if (!o || !o->choices || o->choiceCount == 0)
        return NULL;
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (o->choices[i].value == value)
            return o->choices[i].key;
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (o->choices[i].value == (int)o->defaultValue)
            return o->choices[i].key;
    return o->choices[0].key;
}

/* Parse a canonical string key, integer string, or documented legacy alias
 * into the option's integer choice value. */
static inline int ffxVkScalerOptionKeyToValue(int optionId, const char *str)
{
    const FfxVkScalerOption *o = ffxVkScalerOption(optionId);
    if (!o || !o->choices || o->choiceCount == 0)
        return 0;
    if (!str || !str[0])
        return (int)o->defaultValue;
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (o->choices[i].key && ffxVkScalerStrCaseEq_(str, o->choices[i].key))
            return o->choices[i].value;
    if (optionId == FFX_VK_SCALER_OPTION_VARIANT) {
        if (ffxVkScalerStrCaseEq_(str, "i8_2") || ffxVkScalerStrCaseEq_(str, "navi2") ||
            ffxVkScalerStrCaseEq_(str, "rdna2"))
            return 1;
        if (ffxVkScalerStrCaseEq_(str, "lite_i8") || ffxVkScalerStrCaseEq_(str, "lite"))
            return 2;
        if (ffxVkScalerStrCaseEq_(str, "rdna3"))
            return 3;
        if (ffxVkScalerStrCaseEq_(str, "v07"))
            return 4;
        if (ffxVkScalerStrCaseEq_(str, "fp8") || ffxVkScalerStrCaseEq_(str, "rdna4") ||
            ffxVkScalerStrCaseEq_(str, "navi4"))
            return 5;
    }
    char *end = NULL;
    long parsed = strtol(str, &end, 10);
    if (end != str && *end == '\0') {
        for (size_t i = 0; i < o->choiceCount; ++i)
            if (o->choices[i].value == (int)parsed)
                return o->choices[i].value;
    }
    return (int)o->defaultValue;
}

/* Map FfxVkMasterScalerId to its canonical config string key. */
static inline const char *ffxVkScalerIdToKey(int id)
{
    const FfxVkScalerModel *m = ffxVkScalerModel(id);
    return m ? m->key : "off";
}

/* Parse canonical scaler key, common friendly alias, or numeric ID string. */
static inline FfxVkMasterScalerId ffxVkScalerKeyToId(const char *str)
{
    if (!str || !str[0])
        return FFX_VK_SCALER_OFF;
    for (int i = 0; i < FFX_VK_SCALER_COUNT; ++i) {
        const FfxVkScalerModel *m = ffxVkScalerModel(i);
        if (m && ffxVkScalerStrCaseEq_(str, m->key))
            return m->id;
    }
    if (ffxVkScalerStrCaseEq_(str, "none") || ffxVkScalerStrCaseEq_(str, "native") ||
        ffxVkScalerStrCaseEq_(str, "q2rtx"))
        return FFX_VK_SCALER_OFF;
    if (ffxVkScalerStrCaseEq_(str, "unified"))
        return FFX_VK_SCALER_UNIFIED_AUTO;
    if (ffxVkScalerStrCaseEq_(str, "fsr3") || ffxVkScalerStrCaseEq_(str, "fsr3_1_4"))
        return FFX_VK_SCALER_FSR3_1_4;
    if (ffxVkScalerStrCaseEq_(str, "fsr316") || ffxVkScalerStrCaseEq_(str, "fsr3_1_5") ||
        ffxVkScalerStrCaseEq_(str, "fsr3_1_6"))
        return FFX_VK_SCALER_FSR3_1_5;
    if (ffxVkScalerStrCaseEq_(str, "fsr412") || ffxVkScalerStrCaseEq_(str, "fsr4_neural"))
        return FFX_VK_SCALER_FSR4_NEURAL;
    if (ffxVkScalerStrCaseEq_(str, "nvidia_nis"))
        return FFX_VK_SCALER_NVIDIA_NIS;
    if (ffxVkScalerStrCaseEq_(str, "d4r") || ffxVkScalerStrCaseEq_(str, "nvidia_dlss"))
        return FFX_VK_SCALER_NVIDIA_DLSS;
    if (ffxVkScalerStrCaseEq_(str, "intel_xess"))
        return FFX_VK_SCALER_INTEL_XESS;
    if (ffxVkScalerStrCaseEq_(str, "qualcomm_sgsr2"))
        return FFX_VK_SCALER_QUALCOMM_SGSR2;

    char *end = NULL;
    long parsed = strtol(str, &end, 10);
    if (end != str && *end == '\0' && parsed >= 0 && parsed < FFX_VK_SCALER_COUNT)
        return (FfxVkMasterScalerId)parsed;
    return FFX_VK_SCALER_OFF;
}

/* Orthogonal post-tone-mapping Neural Rendering (DLSS 5 NR) UI catalog. */
typedef enum FfxVkNeuralRenderModeId {
    FFX_VK_NR_OFF = 0,
    FFX_VK_NR_AUTO = 1,
    FFX_VK_NR_SMALL_FP8 = 2,
    FFX_VK_NR_COUNT = 3
} FfxVkNeuralRenderModeId;

typedef enum FfxVkNeuralRenderOptionId {
    FFX_VK_NR_OPTION_SCALE = 0,
    FFX_VK_NR_OPTION_INTENSITY = 1,
    FFX_VK_NR_OPTION_STYLE = 2,
    FFX_VK_NR_OPTION_TEMPORAL = 3,
    FFX_VK_NR_OPTION_TIER = 4,
    FFX_VK_NR_OPTION_COUNT = 5
} FfxVkNeuralRenderOptionId;

typedef struct FfxVkNeuralRenderMode {
    FfxVkNeuralRenderModeId id;
    const char *key;
    const char *label;
    const char *description;
    unsigned optionMask;
} FfxVkNeuralRenderMode;

static inline const FfxVkNeuralRenderMode *ffxVkNeuralRenderMode(int id)
{
    static const unsigned kAllOptionsMask =
        (1u << FFX_VK_NR_OPTION_SCALE) |
        (1u << FFX_VK_NR_OPTION_INTENSITY) |
        (1u << FFX_VK_NR_OPTION_STYLE) |
        (1u << FFX_VK_NR_OPTION_TEMPORAL) |
        (1u << FFX_VK_NR_OPTION_TIER);
    static const FfxVkNeuralRenderMode modes[] = {
        { FFX_VK_NR_OFF, "off", "Off", "Disable DLSS 5 Neural Rendering post-processing.", 0u },
        { FFX_VK_NR_AUTO, "auto", "Silver Aardwold / Auto", "Card-agnostic DLSS 5 NR (CoopMat FP8 on RDNA4/RTX 50, CoopMat FP16 on RDNA3, Wave32 Software MMA on RDNA2+).", kAllOptionsMask },
        { FFX_VK_NR_SMALL_FP8, "small_fp8", "Small FP8 (Hardware FP8)", "Lightweight FP8 model pack (requires hardware FP8 cooperative matrix).", kAllOptionsMask }
    };
    return id >= 0 && id < FFX_VK_NR_COUNT ? &modes[id] : NULL;
}

static inline const FfxVkScalerOption *ffxVkNeuralRenderOption(int id)
{
    static const FfxVkScalerChoice styles[] = {
        { "Default", 0, "default" },
        { "Natural", 1, "natural" },
        { "Cinematic", 2, "cinematic" }
    };
    static const FfxVkScalerChoice boolean[] = {
        { "Off", 0, "off" }, { "On", 1, "on" }
    };
    static const FfxVkScalerChoice tiers[] = {
        { "Auto (Best For GPU)", 0, "auto" },
        { "CoopMat FP8 (RDNA4 / RTX 50)", 3, "coopmat_fp8" },
        { "CoopMat FP16 (RDNA3 / RTX / Arc)", 2, "coopmat_fp16" },
        { "Wave32 FP16 Software MMA", 1, "wave32_sw" }
    };
    static const FfxVkScalerOption options[] = {
        { (FfxVkScalerOptionId)FFX_VK_NR_OPTION_SCALE, "scale", "model scale (0=auto)", "Internal neural working scale (0 = auto: 0.50 Wave32 / 1.00 CoopMat; manual 0.25..1.00).", FFX_VK_SCALER_OPTION_RANGE, 0.0f, 0.0f, 1.0f, 0.05f, NULL, 0 },
        { (FfxVkScalerOptionId)FFX_VK_NR_OPTION_INTENSITY, "intensity", "intensity", "Blend strength between scene color and neural rendering output.", FFX_VK_SCALER_OPTION_RANGE, 1.0f, 0.0f, 1.0f, 0.05f, NULL, 0 },
        { (FfxVkScalerOptionId)FFX_VK_NR_OPTION_STYLE, "style", "style", "Neural color and look preset: Default, Natural, or Cinematic.", FFX_VK_SCALER_OPTION_ENUM, 0.0f, 0.0f, 2.0f, 1.0f, styles, 3 },
        { (FfxVkScalerOptionId)FFX_VK_NR_OPTION_TEMPORAL, "temporal", "temporal motion", "Reuse previous frame features using motion vectors for temporal stability.", FFX_VK_SCALER_OPTION_BOOL, 1.0f, 0.0f, 1.0f, 1.0f, boolean, 2 },
        { (FfxVkScalerOptionId)FFX_VK_NR_OPTION_TIER, "tier", "compute tier", "Execution tier: Auto picks FP8 CoopMat, FP16 CoopMat, or Wave32 Software MMA.", FFX_VK_SCALER_OPTION_ENUM, 0.0f, 0.0f, 3.0f, 1.0f, tiers, 4 }
    };
    return id >= 0 && id < FFX_VK_NR_OPTION_COUNT ? &options[id] : NULL;
}

static inline bool ffxVkNeuralRenderHasOption(int mode, int option)
{
    const FfxVkNeuralRenderMode *m = ffxVkNeuralRenderMode(mode);
    return m && option >= 0 && option < FFX_VK_NR_OPTION_COUNT &&
        (m->optionMask & (1u << option)) != 0;
}

static inline bool ffxVkNeuralRenderOptionVisible(int mode, int option)
{
    return mode != FFX_VK_NR_OFF && ffxVkNeuralRenderHasOption(mode, option);
}

static inline bool ffxVkNeuralRenderOptionValueValid(int mode, int option, float value)
{
    const FfxVkScalerOption *o = ffxVkNeuralRenderOption(option);
    if (!o || !ffxVkNeuralRenderHasOption(mode, option) || !isfinite(value) ||
        value < o->minimum || value > o->maximum)
        return false;
    if (option == FFX_VK_NR_OPTION_SCALE && value > 0.0f && value < 0.25f)
        return false;
    if (o->type == FFX_VK_SCALER_OPTION_RANGE)
        return true;
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (value == (float)o->choices[i].value)
            return true;
    return false;
}

static inline bool ffxVkNeuralRenderOptionConfigurable(int mode, int option, unsigned readyModes)
{
    return ffxVkNeuralRenderMode(mode) && (readyModes & (1u << mode)) != 0 &&
        ffxVkNeuralRenderOptionVisible(mode, option);
}

static inline const char *ffxVkNeuralRenderModeToKey(int id)
{
    const FfxVkNeuralRenderMode *m = ffxVkNeuralRenderMode(id);
    return m ? m->key : "off";
}

static inline FfxVkNeuralRenderModeId ffxVkNeuralRenderKeyToMode(const char *str)
{
    if (!str || !str[0])
        return FFX_VK_NR_OFF;
    for (int i = 0; i < FFX_VK_NR_COUNT; ++i) {
        const FfxVkNeuralRenderMode *m = ffxVkNeuralRenderMode(i);
        if (m && ffxVkScalerStrCaseEq_(str, m->key))
            return m->id;
    }
    if (ffxVkScalerStrCaseEq_(str, "on"))
        return FFX_VK_NR_AUTO;
    char *end = NULL;
    long parsed = strtol(str, &end, 10);
    if (end != str && *end == '\0' && parsed >= 0 && parsed < FFX_VK_NR_COUNT)
        return (FfxVkNeuralRenderModeId)parsed;
    return FFX_VK_NR_OFF;
}

static inline const char *ffxVkNeuralRenderOptionValueToKey(int optionId, int value)
{
    const FfxVkScalerOption *o = ffxVkNeuralRenderOption(optionId);
    if (!o || !o->choices || o->choiceCount == 0)
        return NULL;
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (o->choices[i].value == value)
            return o->choices[i].key;
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (o->choices[i].value == (int)o->defaultValue)
            return o->choices[i].key;
    return o->choices[0].key;
}

static inline int ffxVkNeuralRenderOptionKeyToValue(int optionId, const char *str)
{
    const FfxVkScalerOption *o = ffxVkNeuralRenderOption(optionId);
    if (!o || !o->choices || o->choiceCount == 0)
        return 0;
    if (!str || !str[0])
        return (int)o->defaultValue;
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (o->choices[i].key && ffxVkScalerStrCaseEq_(str, o->choices[i].key))
            return o->choices[i].value;
    char *end = NULL;
    long parsed = strtol(str, &end, 10);
    if (end != str && *end == '\0') {
        for (size_t i = 0; i < o->choiceCount; ++i)
            if (o->choices[i].value == (int)parsed)
                return o->choices[i].value;
    }
    return (int)o->defaultValue;
}

#endif
