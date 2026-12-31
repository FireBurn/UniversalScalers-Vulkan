/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 */

#include "usvk_catalog.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool str_case_eq(const char *a, const char *b)
{
    if (!a || !b)
        return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b))
            return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static const char *option_value_to_key(const UsVkOptionDescriptor *o, int value)
{
    if (!o || !o->choices || o->choiceCount == 0)
        return NULL;
    for (size_t i = 0; i < o->choiceCount; ++i) {
        if (o->choices[i].value == value)
            return o->choices[i].key;
    }
    for (size_t i = 0; i < o->choiceCount; ++i) {
        if (o->choices[i].value == (int)o->defaultValue)
            return o->choices[i].key;
    }
    return o->choices[0].key;
}

static int option_key_to_value(const UsVkOptionDescriptor *o, const char *str)
{
    if (!o || !o->choices || o->choiceCount == 0)
        return 0;
    if (!str || !str[0])
        return (int)o->defaultValue;
    for (size_t i = 0; i < o->choiceCount; ++i) {
        if (o->choices[i].key && str_case_eq(str, o->choices[i].key))
            return o->choices[i].value;
    }
    char *end = NULL;
    long parsed = strtol(str, &end, 10);
    if (end != str && *end == '\0') {
        for (size_t i = 0; i < o->choiceCount; ++i) {
            if (o->choices[i].value == (int)parsed)
                return o->choices[i].value;
        }
    }
    return (int)o->defaultValue;
}

#ifndef USVK_BUILDING_LIBRARY
const char *usvkGetLibraryDescription(void)
{
    static char text[64];
    snprintf(text, sizeof(text), "%u.%u.%u (built in)", USVK_API_VERSION_MAJOR, USVK_API_VERSION_MINOR, USVK_API_VERSION_PATCH);
    return text;
}
#endif

const UsVkScalerDescriptor *usvkScalerGetDescriptor(UsVkScalerId id)
{
    enum { kAllTemporalOptions =
        (1u << USVK_OPTION_QUALITY) |
        (1u << USVK_OPTION_SHARPNESS) };
    enum { kFrameGenOptions =
        (1u << USVK_OPTION_FRAME_GEN) |
        (1u << USVK_OPTION_FRAME_GEN_BACKEND) |
        (1u << USVK_OPTION_FRAME_GEN_TARGET) |
        (1u << USVK_OPTION_FRAME_GEN_MULTIPLIER) |
        (1u << USVK_OPTION_FRAME_GEN_MIN_FPS) };
    enum { kAutoOptions =
        kAllTemporalOptions |
        kFrameGenOptions |
        (1u << USVK_OPTION_REACTIVE_MASK) };
    enum { kFsr3Options =
        kAllTemporalOptions |
        kFrameGenOptions |
        (1u << USVK_OPTION_REACTIVE_MASK) };
    enum { kFsr4Options =
        kAllTemporalOptions |
        kFrameGenOptions |
        (1u << USVK_OPTION_FSR4_VARIANT) |
        (1u << USVK_OPTION_REACTIVE_MASK) };
    enum { kXessOptions =
        kAllTemporalOptions |
        kFrameGenOptions |
        (1u << USVK_OPTION_XESS_VARIANT) };
    enum { kDlssOptions =
        kAllTemporalOptions |
        kFrameGenOptions |
        (1u << USVK_OPTION_DLSS_BACKEND) |
        (1u << USVK_OPTION_DLSS_PRESET) };
    enum { kDlss5Options =
        kFrameGenOptions |
        (1u << USVK_OPTION_DLSS5_SCALE) |
        (1u << USVK_OPTION_DLSS5_INTENSITY) |
        (1u << USVK_OPTION_DLSS5_STYLE) |
        (1u << USVK_OPTION_DLSS5_TEMPORAL) |
        (1u << USVK_OPTION_DLSS5_TIER) |
        (1u << USVK_OPTION_DLSS5_MODEL) };
    enum { kSgsr2Options =
        kAllTemporalOptions |
        kFrameGenOptions };
    enum { kSpatialOptions =
        kAllTemporalOptions |
        kFrameGenOptions };

    static const UsVkScalerDescriptor kDescs[USVK_SCALER_COUNT] = {
        {
            USVK_SCALER_OFF, "off", "Off (Native)", "Off", "Native",
            "Disable super-resolution upscaling.",
            USVK_FAMILY_OFF, 0u, 0u
        },
        {
            USVK_SCALER_FSR3, "fsr3", "AMD FSR 3.1.6 (SDK 2.4.0)", "FSR 3.1.6", "AMD",
            "Temporal analytical upscaler with Lanczos/RCAS sharpening, reactive mask, and FSR 3 Frame Generation.",
            USVK_FAMILY_TEMPORAL_SPATIAL,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_JITTER |
                USVK_SCALER_FLAG_MOTION_VECTORS | USVK_SCALER_FLAG_DEPTH |
                USVK_SCALER_FLAG_REACTIVE_MASK | USVK_SCALER_FLAG_CUSTOM_SCALE,
            kFsr3Options
        },
        {
            USVK_SCALER_FSR4, "fsr4", "AMD FSR 4.1.2 (Neural INT8 / FP8)", "FSR 4.1.2", "AMD",
            "Neural temporal super resolution (RDNA2 INT8, Lite, RDNA3, RDNA4 FP8) + RDNA4 FSR 4.0.2 ML Frame Generation.",
            USVK_FAMILY_TEMPORAL_AI,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_JITTER |
                USVK_SCALER_FLAG_MOTION_VECTORS | USVK_SCALER_FLAG_DEPTH |
                USVK_SCALER_FLAG_REACTIVE_MASK | USVK_SCALER_FLAG_CUSTOM_SCALE,
            kFsr4Options
        },
        {
            USVK_SCALER_XESS, "xess", "Intel XeSS 2.0.2 (DP4a U-Net / Spatial)", "XeSS 2.0.2", "Intel",
            "Intel XeSS 2.0.2 DP4a U-Net temporal AI upscaler with cross-vendor spatial fallback.",
            USVK_FAMILY_TEMPORAL_AI,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_JITTER |
                USVK_SCALER_FLAG_MOTION_VECTORS | USVK_SCALER_FLAG_DEPTH |
                USVK_SCALER_FLAG_CUSTOM_SCALE,
            kXessOptions
        },
        {
            USVK_SCALER_DLSS, "dlss", "NVIDIA DLSS 4 / 4.5 (Any GPU)", "DLSS 4", "NVIDIA",
            "NVIDIA's models K, L and M. Until their files are here, another scaler stands in.",
            USVK_FAMILY_TEMPORAL_AI,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_JITTER |
                USVK_SCALER_FLAG_MOTION_VECTORS | USVK_SCALER_FLAG_DEPTH |
                USVK_SCALER_FLAG_CUSTOM_SCALE,
            kDlssOptions
        },
        {
            USVK_SCALER_DLSS5, "dlss5", "NVIDIA DLSS 5 (Neural Rendering)", "DLSS 5", "NVIDIA",
            "Card-agnostic DLSS 5 Neural Rendering (FP8 CoopMat, FP16 CoopMat, or Wave32 Software MMA).",
            USVK_FAMILY_NEURAL_RENDER,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_MOTION_VECTORS,
            kDlss5Options
        },
        {
            USVK_SCALER_SGSR2, "sgsr2", "Qualcomm SGSR 2 (Temporal)", "SGSR 2", "Qualcomm",
            "Lightweight 2-pass temporal super-resolution compute pipeline.",
            USVK_FAMILY_TEMPORAL_SPATIAL,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_JITTER |
                USVK_SCALER_FLAG_MOTION_VECTORS | USVK_SCALER_FLAG_DEPTH |
                USVK_SCALER_FLAG_CUSTOM_SCALE,
            kSgsr2Options
        },
        {
            USVK_SCALER_NIS, "nis", "NVIDIA Image Scaling v1.0.3 (Spatial)", "NIS 1.0.3", "NVIDIA",
            "Fast single-pass spatial directional scaler and adaptive sharpener.",
            USVK_FAMILY_SPATIAL,
            USVK_SCALER_FLAG_CUSTOM_SCALE,
            kSpatialOptions
        },
        {
            USVK_SCALER_AUTO, "auto", "Automatic (Best For GPU)", "Auto", "Universal",
            "Automatically select the best supported upscaler and variant for this GPU and installed assets.",
            USVK_FAMILY_AUTO,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_JITTER |
                USVK_SCALER_FLAG_MOTION_VECTORS | USVK_SCALER_FLAG_DEPTH |
                USVK_SCALER_FLAG_REACTIVE_MASK | USVK_SCALER_FLAG_CUSTOM_SCALE,
            kAutoOptions
        },
        {
            USVK_SCALER_FSR1, "fsr1", "AMD FSR 1 (Spatial)", "FSR 1", "AMD",
            "Single-frame edge-aware upscaling with RCAS sharpening. Runs on anything.",
            USVK_FAMILY_SPATIAL,
            USVK_SCALER_FLAG_CUSTOM_SCALE,
            kSpatialOptions
        },
        {
            USVK_SCALER_SGSR1, "sgsr1", "Qualcomm SGSR 1 (Spatial)", "SGSR 1", "Qualcomm",
            "The lightest option: one pass over a single frame, made for phones.",
            USVK_FAMILY_SPATIAL,
            USVK_SCALER_FLAG_CUSTOM_SCALE,
            kSpatialOptions
        },
        {
            USVK_SCALER_ASR, "asr", "Arm ASR 25.06 (Temporal)", "Arm ASR", "Arm",
            "Arm Accuracy Super Resolution, based on FSR 2. Needs no special GPU features.",
            USVK_FAMILY_TEMPORAL_SPATIAL,
            USVK_SCALER_FLAG_TEMPORAL | USVK_SCALER_FLAG_JITTER |
                USVK_SCALER_FLAG_MOTION_VECTORS | USVK_SCALER_FLAG_DEPTH |
                USVK_SCALER_FLAG_REACTIVE_MASK | USVK_SCALER_FLAG_CUSTOM_SCALE,
            kFsr3Options
        }
    };

    if ((int)id < 0 || id >= USVK_SCALER_COUNT)
        return NULL;
    return &kDescs[id];
}

const UsVkOptionDescriptor *usvkScalerOptionGetDescriptor(UsVkScalerOptionId id)
{
    static const UsVkChoiceItem kQualityChoices[] = {
        { "Native AA (1.0x)", USVK_QUALITY_NATIVE_AA, "native" },
        { "Quality (1.5x)", USVK_QUALITY_QUALITY, "quality" },
        { "Balanced (1.7x)", USVK_QUALITY_BALANCED, "balanced" },
        { "Performance (2.0x)", USVK_QUALITY_PERFORMANCE, "performance" },
        { "Ultra Performance (3.0x)", USVK_QUALITY_ULTRA_PERFORMANCE, "ultra_performance" },
        { "Custom Scale", USVK_QUALITY_CUSTOM, "custom" }
    };
    static const UsVkChoiceItem kFsr4Variants[] = {
        { "Auto (Best For GPU)", USVK_FSR4_VARIANT_AUTO, "auto" },
        { "4.1.2 RDNA2 INT8 (Navi2)", USVK_FSR4_VARIANT_412_NAVI2, "412_i8_2" },
        { "4.1.2 Lite INT8 (12-Pass)", USVK_FSR4_VARIANT_412_LITE, "412_lite_i8" },
        { "4.1.2 RDNA3 WMMA/INT8", USVK_FSR4_VARIANT_412_RDNA3, "412_i8" },
        { "4.1.2 RDNA4 FP8 (WMMA)", USVK_FSR4_VARIANT_412_FP8, "412_fp8" }
    };
    static const UsVkChoiceItem kXessVariants[] = {
        { "Auto (Best Available)", USVK_XESS_VARIANT_AUTO, "auto" },
        { "DP4a U-Net (Quality 540p-1080p)", USVK_XESS_VARIANT_DP4A_UNET, "dp4a_unet" },
        { "Spatial Prototype", USVK_XESS_VARIANT_SPATIAL, "spatial" }
    };
    static const UsVkChoiceItem kDlssBackends[] = {
        { "Auto (Best Available)", USVK_DLSS_BACKEND_AUTO, "auto" },
        { "DLSS 4 (Model K)", USVK_DLSS_BACKEND_DLSS4_K, "dlss4_k" },
        { "DLSS 4.5 (Model M)", USVK_DLSS_BACKEND_DLSS45_M, "dlss45_m" },
        { "DLSS 4.5 (Model L)", USVK_DLSS_BACKEND_DLSS45_L, "dlss45_l" },
        { "FSR 4 Stand-in", USVK_DLSS_BACKEND_FSR4_EMULATED, "fsr4_emu" },
        { "XeSS Stand-in", USVK_DLSS_BACKEND_XESS_EMULATED, "xess_emu" },
        { "FSR 3 Stand-in", USVK_DLSS_BACKEND_FSR3_EMULATED, "fsr3_emu" },
        { "Spatial (Not DLSS)", USVK_DLSS_BACKEND_SWIN_DFN, "swin_dfn" }
    };
    static const UsVkChoiceItem kDlssPresets[] = {
        { "Auto", USVK_DLSS_PRESET_AUTO, "auto" },
        { "Balanced", USVK_DLSS_PRESET_CNN_BALANCED, "cnn_balanced" },
        { "Detailed", USVK_DLSS_PRESET_TRANSFORMER_K, "transformer_k" },
        { "Sharp", USVK_DLSS_PRESET_TRANSFORMER_SHARP, "transformer_sharp" }
    };
    static const UsVkChoiceItem kBoolChoices[] = {
        { "Off", 0, "off" },
        { "On", 1, "on" }
    };
    static const UsVkChoiceItem kFgBackends[] = {
        { "Auto (Match The Model)", USVK_FRAMEGEN_CHOICE_AUTO, "auto" },
        { "FSR 3.1.6 (Any GPU)", USVK_FRAMEGEN_CHOICE_FSR3, "fsr3" },
        { "FSR 4.0.2 ML (RDNA4)", USVK_FRAMEGEN_CHOICE_FSR4_ML, "fsr4" },
        { "DLSS (Any GPU)", USVK_FRAMEGEN_CHOICE_DLSS, "dlss" },
        { "XeSS (Any GPU)", USVK_FRAMEGEN_CHOICE_XESS, "xess" }
    };
    static const UsVkChoiceItem kFgTargets[] = {
        { "None (Use The Multiplier)", USVK_FRAMEGEN_TARGET_NONE, "none" },
        { "Match The Display", USVK_FRAMEGEN_TARGET_DISPLAY, "display" },
        { "60 FPS", 60, "60" },
        { "90 FPS", 90, "90" },
        { "120 FPS", 120, "120" },
        { "144 FPS", 144, "144" },
        { "165 FPS", 165, "165" },
        { "240 FPS", 240, "240" }
    };
    static const UsVkChoiceItem kFgMultipliers[] = {
        { "Auto (As The Display Allows)", 0, "auto" },
        { "2x (1 gen)", 2, "2" },
        { "3x (2 gen)", 3, "3" },
        { "4x (3 gen)", 4, "4" },
        { "5x (4 gen)", 5, "5" },
        { "6x (5 gen)", 6, "6" }
    };
    static const UsVkChoiceItem kDlss5Styles[] = {
        { "Default", USVK_NR_STYLE_DEFAULT, "default" },
        { "Natural", USVK_NR_STYLE_NATURAL, "natural" },
        { "Cinematic", USVK_NR_STYLE_CINEMATIC, "cinematic" }
    };
    static const UsVkChoiceItem kDlss5Models[] = {
        { "Full", USVK_NR_AUTO, "auto" },
        { "Small (RDNA4)", USVK_NR_SMALL_FP8, "small_fp8" }
    };
    static const UsVkChoiceItem kDlss5Tiers[] = {
        { "Auto (Best For GPU)", USVK_NR_TIER_AUTO, "auto" },
        { "Wave32 FP16 Software MMA", USVK_NR_TIER_WAVE32_SW, "wave32_sw" },
        { "CoopMat FP16 (RDNA3)", USVK_NR_TIER_COOPMAT_FP16, "coopmat_fp16" },
        { "CoopMat FP8 (RDNA4)", USVK_NR_TIER_COOPMAT_FP8, "coopmat_fp8" },
        { "CoopMat FP16 (Adreno)", USVK_NR_TIER_COOPMAT_ROWS64, "coopmat_rows64" }
    };

    static const UsVkOptionDescriptor kOptions[USVK_OPTION_COUNT] = {
        {
            USVK_OPTION_QUALITY, "quality", "quality preset",
            "Internal rendering resolution scaling preset.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_QUALITY_QUALITY, 0.0f,
            (float)(USVK_QUALITY_COUNT - 1), 1.0f, kQualityChoices,
            sizeof(kQualityChoices) / sizeof(kQualityChoices[0])
        },
        {
            USVK_OPTION_SHARPNESS, "sharpness", "sharpness",
            "Post-upscale sharpening strength (0.0 to 1.0).",
            USVK_OPTION_TYPE_RANGE, 0.25f, 0.0f, 1.0f, 0.05f, NULL, 0u
        },
        {
            USVK_OPTION_FSR4_VARIANT, "fsr4_variant", "FSR 4 model variant",
            "Select FSR 4.1.2 neural model variant or Auto capability selection.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_FSR4_VARIANT_AUTO, 0.0f,
            (float)(USVK_FSR4_VARIANT_COUNT - 1), 1.0f, kFsr4Variants,
            sizeof(kFsr4Variants) / sizeof(kFsr4Variants[0])
        },
        {
            USVK_OPTION_XESS_VARIANT, "xess_variant", "XeSS backend",
            "Select XeSS DP4a U-Net model or spatial reconstruction.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_XESS_VARIANT_AUTO, 0.0f,
            (float)(USVK_XESS_VARIANT_COUNT - 1), 1.0f, kXessVariants,
            sizeof(kXessVariants) / sizeof(kXessVariants[0])
        },
        {
            USVK_OPTION_DLSS_BACKEND, "dlss_backend", "DLSS backend",
            "The real DLSS 4 network, or another scaler standing in for it.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_DLSS_BACKEND_AUTO, 0.0f,
            (float)(USVK_DLSS_BACKEND_COUNT - 1), 1.0f, kDlssBackends,
            sizeof(kDlssBackends) / sizeof(kDlssBackends[0])
        },
        {
            USVK_OPTION_DLSS_PRESET, "dlss_preset", "DLSS preset",
            "Filter preset for the Spatial backend; DLSS 4 itself ignores it.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_DLSS_PRESET_AUTO, 0.0f,
            (float)(USVK_DLSS_PRESET_COUNT - 1), 1.0f, kDlssPresets,
            sizeof(kDlssPresets) / sizeof(kDlssPresets[0])
        },
        {
            USVK_OPTION_REACTIVE_MASK, "reactive_mask", "reactive mask",
            "Supply particles/alpha reactive mask to reduce temporal ghosting.",
            USVK_OPTION_TYPE_BOOL, 1.0f, 0.0f, 1.0f, 1.0f, kBoolChoices, 2u
        },
        {
            USVK_OPTION_FRAME_GEN, "frame_gen", "frame generation",
            "Show generated frames between the rendered ones.",
            USVK_OPTION_TYPE_BOOL, 0.0f, 0.0f, 1.0f, 1.0f, kBoolChoices, 2u
        },
        {
            USVK_OPTION_FRAME_GEN_MULTIPLIER, "frame_gen_multiplier", "multi-frame multiplier",
            "Frames shown per rendered frame. Every method goes up to 6x.",
            USVK_OPTION_TYPE_ENUM, 2.0f, 0.0f, 6.0f, 1.0f, kFgMultipliers,
            sizeof(kFgMultipliers) / sizeof(kFgMultipliers[0])
        },
        {
            USVK_OPTION_FRAME_GEN_MIN_FPS, "frame_gen_min_fps", "frame gen min FPS",
            "Minimum rendered FPS before Frame Generation activates (0 = always allow).",
            USVK_OPTION_TYPE_RANGE, 30.0f, 0.0f, 120.0f, 1.0f, NULL, 0u
        },
        {
            USVK_OPTION_DLSS5_SCALE, "dlss5_scale", "model scale (0=auto)",
            "Internal neural working scale (0 = auto: 0.50 Wave32 and Adreno / 1.00 other CoopMat; manual 0.25..1.00).",
            USVK_OPTION_TYPE_RANGE, 0.0f, 0.0f, 1.0f, 0.05f, NULL, 0u
        },
        {
            USVK_OPTION_DLSS5_INTENSITY, "dlss5_intensity", "intensity",
            "Blend strength between scene color and DLSS 5 neural rendering output.",
            USVK_OPTION_TYPE_RANGE, 1.0f, 0.0f, 1.0f, 0.05f, NULL, 0u
        },
        {
            USVK_OPTION_DLSS5_STYLE, "dlss5_style", "style",
            "Neural color and look preset: Default, Natural, or Cinematic.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_NR_STYLE_DEFAULT, 0.0f,
            (float)(USVK_NR_STYLE_COUNT - 1), 1.0f, kDlss5Styles,
            sizeof(kDlss5Styles) / sizeof(kDlss5Styles[0])
        },
        {
            USVK_OPTION_DLSS5_TEMPORAL, "dlss5_temporal", "temporal motion",
            "Reuse previous frame features using motion vectors for temporal stability.",
            USVK_OPTION_TYPE_BOOL, 1.0f, 0.0f, 1.0f, 1.0f, kBoolChoices, 2u
        },
        {
            USVK_OPTION_DLSS5_TIER, "dlss5_tier", "compute tier",
            "Execution tier: Auto picks FP8 CoopMat, FP16 CoopMat, or Wave32 Software MMA.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_NR_TIER_AUTO, 0.0f,
            (float)(USVK_NR_TIER_COUNT - 1), 1.0f, kDlss5Tiers,
            sizeof(kDlss5Tiers) / sizeof(kDlss5Tiers[0])
        },
        {
            USVK_OPTION_FRAME_GEN_BACKEND, "frame_gen_backend", "frame gen method",
            "Which frame generator to use. All but FSR 3 need files that are downloaded at the first start.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_FRAMEGEN_CHOICE_AUTO, 0.0f,
            (float)(USVK_FRAMEGEN_CHOICE_COUNT - 1), 1.0f, kFgBackends,
            sizeof(kFgBackends) / sizeof(kFgBackends[0])
        },
        {
            USVK_OPTION_DLSS5_MODEL, "dlss5_model", "network",
            "Full runs on every supported card. Small is lighter and needs matrices of 8-bit floats (RDNA 4).",
            USVK_OPTION_TYPE_ENUM, (float)USVK_NR_AUTO, (float)USVK_NR_AUTO,
            (float)USVK_NR_SMALL_FP8, 1.0f, kDlss5Models,
            sizeof(kDlss5Models) / sizeof(kDlss5Models[0])
        },
        {
            USVK_OPTION_FRAME_GEN_TARGET, "frame_gen_target", "frame gen target",
            "Generate only as many frames as it takes to reach this rate, and none above it.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_FRAMEGEN_TARGET_NONE, 0.0f, 240.0f, 1.0f, kFgTargets,
            sizeof(kFgTargets) / sizeof(kFgTargets[0])
        }
    };

    if ((int)id < 0 || id >= USVK_OPTION_COUNT)
        return NULL;
    return &kOptions[id];
}

const char *usvkScalerGetKey(UsVkScalerId id)
{
    const UsVkScalerDescriptor *d = usvkScalerGetDescriptor(id);
    return d ? d->key : "off";
}

UsVkScalerId usvkScalerGetIdByKey(const char *str)
{
    if (!str || !str[0])
        return USVK_SCALER_OFF;

    for (int i = 0; i < USVK_SCALER_COUNT; ++i) {
        const UsVkScalerDescriptor *d = usvkScalerGetDescriptor((UsVkScalerId)i);
        if (d && str_case_eq(str, d->key))
            return d->id;
    }

    if (str_case_eq(str, "none") || str_case_eq(str, "native") ||
        str_case_eq(str, "disabled"))
        return USVK_SCALER_OFF;
    if (str_case_eq(str, "fsr") || str_case_eq(str, "fsr31") ||
        str_case_eq(str, "fsr315") || str_case_eq(str, "fsr316") ||
        str_case_eq(str, "fsr3_1_6") || str_case_eq(str, "fsr3_1_5"))
        return USVK_SCALER_FSR3;
    if (str_case_eq(str, "fsr412") || str_case_eq(str, "fsr4_neural") ||
        str_case_eq(str, "fsr4_1_2"))
        return USVK_SCALER_FSR4;
    if (str_case_eq(str, "intel_xess") || str_case_eq(str, "xess2"))
        return USVK_SCALER_XESS;
    if (str_case_eq(str, "nvidia_dlss") || str_case_eq(str, "d4r") ||
        str_case_eq(str, "dlss4") || str_case_eq(str, "dlss45"))
        return USVK_SCALER_DLSS;
    if (str_case_eq(str, "dlss5") || str_case_eq(str, "dlss_5") ||
        str_case_eq(str, "dlss5_nr") || str_case_eq(str, "dlss_nr") ||
        str_case_eq(str, "neural") || str_case_eq(str, "neural_rendering"))
        return USVK_SCALER_DLSS5;
    if (str_case_eq(str, "qualcomm_sgsr2"))
        return USVK_SCALER_SGSR2;
    if (str_case_eq(str, "nvidia_nis"))
        return USVK_SCALER_NIS;
    if (str_case_eq(str, "amd_fsr1"))
        return USVK_SCALER_FSR1;
    if (str_case_eq(str, "qualcomm_sgsr1"))
        return USVK_SCALER_SGSR1;
    if (str_case_eq(str, "arm_asr"))
        return USVK_SCALER_ASR;
    if (str_case_eq(str, "unified"))
        return USVK_SCALER_AUTO;

    char *end = NULL;
    long parsed = strtol(str, &end, 10);
    if (end != str && *end == '\0' && parsed >= 0 && parsed < USVK_SCALER_COUNT)
        return (UsVkScalerId)parsed;
    return USVK_SCALER_OFF;
}

bool usvkScalerHasOption(UsVkScalerId id, UsVkScalerOptionId option)
{
    const UsVkScalerDescriptor *d = usvkScalerGetDescriptor(id);
    if (!d || (int)option < 0 || option >= USVK_OPTION_COUNT)
        return false;
    return (d->optionMask & (1u << (unsigned)option)) != 0u;
}

bool usvkScalerOptionVisible(UsVkScalerId id, UsVkScalerOptionId option)
{
    return id != USVK_SCALER_OFF && usvkScalerHasOption(id, option);
}

bool usvkScalerOptionValueValid(UsVkScalerId id, UsVkScalerOptionId option, float value)
{
    const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(option);
    if (!o || !usvkScalerHasOption(id, option) || !isfinite(value) ||
        value < o->minimum || value > o->maximum)
        return false;
    if (o->type == USVK_OPTION_TYPE_RANGE) {
        if (option == USVK_OPTION_DLSS5_SCALE && value > 0.0f && value < 0.25f)
            return false;
        return true;
    }
    for (size_t i = 0; i < o->choiceCount; ++i) {
        if (value == (float)o->choices[i].value)
            return true;
    }
    return false;
}

bool usvkScalerOptionConfigurable(UsVkScalerId id, UsVkScalerOptionId option, unsigned readyMask)
{
    const UsVkScalerDescriptor *d = usvkScalerGetDescriptor(id);
    if (!d || (readyMask & (1u << (unsigned)id)) == 0u)
        return false;
    return usvkScalerOptionVisible(id, option);
}

const char *usvkScalerOptionValueToKey(UsVkScalerOptionId option, int value)
{
    return option_value_to_key(usvkScalerOptionGetDescriptor(option), value);
}

int usvkScalerOptionKeyToValue(UsVkScalerOptionId option, const char *str)
{
    if (option == USVK_OPTION_FSR4_VARIANT && str) {
        if (str_case_eq(str, "navi2") || str_case_eq(str, "rdna2") ||
            str_case_eq(str, "i8_2") || str_case_eq(str, "412_navi2"))
            return USVK_FSR4_VARIANT_412_NAVI2;
        if (str_case_eq(str, "lite") || str_case_eq(str, "lite_i8") ||
            str_case_eq(str, "412_lite"))
            return USVK_FSR4_VARIANT_412_LITE;
        if (str_case_eq(str, "rdna3") || str_case_eq(str, "i8") ||
            str_case_eq(str, "412_rdna3"))
            return USVK_FSR4_VARIANT_412_RDNA3;
        if (str_case_eq(str, "fp8") || str_case_eq(str, "rdna4") ||
            str_case_eq(str, "navi4") || str_case_eq(str, "412_fp8"))
            return USVK_FSR4_VARIANT_412_FP8;
    }
    return option_key_to_value(usvkScalerOptionGetDescriptor(option), str);
}

float usvkQualityPresetGetUpscaleFactor(UsVkQualityPreset quality)
{
    switch (quality) {
    case USVK_QUALITY_NATIVE_AA:         return 1.0f;
    case USVK_QUALITY_QUALITY:           return 1.5f;
    case USVK_QUALITY_BALANCED:          return 1.7f;
    case USVK_QUALITY_PERFORMANCE:       return 2.0f;
    case USVK_QUALITY_ULTRA_PERFORMANCE: return 3.0f;
    case USVK_QUALITY_CUSTOM:            return 1.5f;
    default:                             return 1.5f;
    }
}

float usvkQualityPresetGetDefaultMipBias(UsVkQualityPreset quality)
{
    float factor = usvkQualityPresetGetUpscaleFactor(quality);
    if (factor <= 1.0f)
        return 0.0f;
    return -log2f(factor) - 1.0f;
}

const char *usvkQualityPresetGetKey(UsVkQualityPreset quality)
{
    return usvkScalerOptionValueToKey(USVK_OPTION_QUALITY, (int)quality);
}

UsVkQualityPreset usvkQualityPresetFromKey(const char *str)
{
    if (str && (str_case_eq(str, "nativeaa") || str_case_eq(str, "dlaa")))
        return USVK_QUALITY_NATIVE_AA;
    if (str && (str_case_eq(str, "ultraperf") || str_case_eq(str, "ultra")))
        return USVK_QUALITY_ULTRA_PERFORMANCE;
    if (str && str_case_eq(str, "drs"))
        return USVK_QUALITY_CUSTOM;
    return (UsVkQualityPreset)usvkScalerOptionKeyToValue(USVK_OPTION_QUALITY, str);
}

const UsVkNrDescriptor *usvkNrGetDescriptor(UsVkNrModeId id)
{
    enum { kAllNrOptions =
        (1u << USVK_NR_OPTION_SCALE) |
        (1u << USVK_NR_OPTION_INTENSITY) |
        (1u << USVK_NR_OPTION_STYLE) |
        (1u << USVK_NR_OPTION_TEMPORAL) |
        (1u << USVK_NR_OPTION_TIER) };

    static const UsVkNrDescriptor kModes[USVK_NR_MODE_COUNT] = {
        { USVK_NR_OFF, "off", "Off", "Disable DLSS 5 Neural Rendering post-processing.", 0u },
        { USVK_NR_AUTO, "auto", "Silver Aardwold / Auto", "Card-agnostic DLSS 5 NR (CoopMat FP8, CoopMat FP16, or Wave32 Software MMA).", kAllNrOptions },
        { USVK_NR_SMALL_FP8, "small_fp8", "Small FP8 (Hardware FP8)", "Lightweight FP8 model pack (requires hardware FP8 cooperative matrix).", kAllNrOptions }
    };

    if ((int)id < 0 || id >= USVK_NR_MODE_COUNT)
        return NULL;
    return &kModes[id];
}

const UsVkOptionDescriptor *usvkNrOptionGetDescriptor(UsVkNrOptionId id)
{
    static const UsVkChoiceItem kStyles[] = {
        { "Default", USVK_NR_STYLE_DEFAULT, "default" },
        { "Natural", USVK_NR_STYLE_NATURAL, "natural" },
        { "Cinematic", USVK_NR_STYLE_CINEMATIC, "cinematic" }
    };
    static const UsVkChoiceItem kBoolChoices[] = {
        { "Off", 0, "off" },
        { "On", 1, "on" }
    };
    static const UsVkChoiceItem kTiers[] = {
        { "Auto (Best For GPU)", USVK_NR_TIER_AUTO, "auto" },
        { "Wave32 FP16 Software MMA", USVK_NR_TIER_WAVE32_SW, "wave32_sw" },
        { "CoopMat FP16 (RDNA3)", USVK_NR_TIER_COOPMAT_FP16, "coopmat_fp16" },
        { "CoopMat FP8 (RDNA4)", USVK_NR_TIER_COOPMAT_FP8, "coopmat_fp8" },
        { "CoopMat FP16 (Adreno)", USVK_NR_TIER_COOPMAT_ROWS64, "coopmat_rows64" }
    };

    static const UsVkOptionDescriptor kOptions[USVK_NR_OPTION_COUNT] = {
        {
            USVK_NR_OPTION_SCALE, "scale", "model scale (0=auto)",
            "Internal neural working scale (0 = auto: 0.50 Wave32 and Adreno / 1.00 other CoopMat; manual 0.25..1.00).",
            USVK_OPTION_TYPE_RANGE, 0.0f, 0.0f, 1.0f, 0.05f, NULL, 0u
        },
        {
            USVK_NR_OPTION_INTENSITY, "intensity", "intensity",
            "Blend strength between scene color and neural rendering output.",
            USVK_OPTION_TYPE_RANGE, 1.0f, 0.0f, 1.0f, 0.05f, NULL, 0u
        },
        {
            USVK_NR_OPTION_STYLE, "style", "style",
            "Neural color and look preset: Default, Natural, or Cinematic.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_NR_STYLE_DEFAULT, 0.0f,
            (float)(USVK_NR_STYLE_COUNT - 1), 1.0f, kStyles, 3u
        },
        {
            USVK_NR_OPTION_TEMPORAL, "temporal", "temporal motion",
            "Reuse previous frame features using motion vectors for temporal stability.",
            USVK_OPTION_TYPE_BOOL, 1.0f, 0.0f, 1.0f, 1.0f, kBoolChoices, 2u
        },
        {
            USVK_NR_OPTION_TIER, "tier", "compute tier",
            "Execution tier: Auto picks FP8 CoopMat, FP16 CoopMat, or Wave32 Software MMA.",
            USVK_OPTION_TYPE_ENUM, (float)USVK_NR_TIER_AUTO, 0.0f,
            (float)(USVK_NR_TIER_COUNT - 1), 1.0f, kTiers, USVK_NR_TIER_COUNT
        }
    };

    if ((int)id < 0 || id >= USVK_NR_OPTION_COUNT)
        return NULL;
    return &kOptions[id];
}

const char *usvkNrGetKey(UsVkNrModeId id)
{
    const UsVkNrDescriptor *d = usvkNrGetDescriptor(id);
    return d ? d->key : "off";
}

UsVkNrModeId usvkNrGetModeByKey(const char *str)
{
    if (!str || !str[0])
        return USVK_NR_OFF;
    for (int i = 0; i < USVK_NR_MODE_COUNT; ++i) {
        const UsVkNrDescriptor *d = usvkNrGetDescriptor((UsVkNrModeId)i);
        if (d && str_case_eq(str, d->key))
            return d->id;
    }
    if (str_case_eq(str, "on"))
        return USVK_NR_AUTO;
    char *end = NULL;
    long parsed = strtol(str, &end, 10);
    if (end != str && *end == '\0' && parsed >= 0 && parsed < USVK_NR_MODE_COUNT)
        return (UsVkNrModeId)parsed;
    return USVK_NR_OFF;
}

bool usvkNrHasOption(UsVkNrModeId mode, UsVkNrOptionId option)
{
    const UsVkNrDescriptor *d = usvkNrGetDescriptor(mode);
    if (!d || (int)option < 0 || option >= USVK_NR_OPTION_COUNT)
        return false;
    return (d->optionMask & (1u << (unsigned)option)) != 0u;
}

bool usvkNrOptionVisible(UsVkNrModeId mode, UsVkNrOptionId option)
{
    return mode != USVK_NR_OFF && usvkNrHasOption(mode, option);
}

bool usvkNrOptionValueValid(UsVkNrModeId mode, UsVkNrOptionId option, float value)
{
    const UsVkOptionDescriptor *o = usvkNrOptionGetDescriptor(option);
    if (!o || !usvkNrHasOption(mode, option) || !isfinite(value) ||
        value < o->minimum || value > o->maximum)
        return false;
    if (option == USVK_NR_OPTION_SCALE && value > 0.0f && value < 0.25f)
        return false;
    if (o->type == USVK_OPTION_TYPE_RANGE)
        return true;
    for (size_t i = 0; i < o->choiceCount; ++i) {
        if (value == (float)o->choices[i].value)
            return true;
    }
    return false;
}

bool usvkNrOptionConfigurable(UsVkNrModeId mode, UsVkNrOptionId option, unsigned readyModesMask)
{
    if (!usvkNrGetDescriptor(mode) || (readyModesMask & (1u << (unsigned)mode)) == 0u)
        return false;
    return usvkNrOptionVisible(mode, option);
}

const char *usvkNrOptionValueToKey(UsVkNrOptionId option, int value)
{
    return option_value_to_key(usvkNrOptionGetDescriptor(option), value);
}

int usvkNrOptionKeyToValue(UsVkNrOptionId option, const char *str)
{
    return option_key_to_value(usvkNrOptionGetDescriptor(option), str);
}

uint32_t usvkScalerGetCount(void)
{
    return USVK_SCALER_COUNT;
}

uint32_t usvkScalerOptionGetCount(void)
{
    return USVK_OPTION_COUNT;
}

int usvkScalerGetMenuScaler(uint32_t row)
{
    static const UsVkScalerId kOrder[] = {
        USVK_SCALER_OFF, USVK_SCALER_AUTO, USVK_SCALER_FSR1, USVK_SCALER_FSR3, USVK_SCALER_FSR4, USVK_SCALER_XESS,
        USVK_SCALER_DLSS, USVK_SCALER_DLSS5, USVK_SCALER_NIS, USVK_SCALER_ASR, USVK_SCALER_SGSR1, USVK_SCALER_SGSR2
    };
    typedef char every_scaler_has_a_place[sizeof(kOrder) / sizeof(kOrder[0]) == USVK_SCALER_COUNT ? 1 : -1];
    (void)sizeof(every_scaler_has_a_place);
    return row < USVK_SCALER_COUNT ? (int)kOrder[row] : -1;
}

int usvkScalerGetMenuOption(UsVkScalerId id, uint32_t row)
{
    static const UsVkScalerOptionId kOrder[] = {
        USVK_OPTION_QUALITY, USVK_OPTION_SHARPNESS, USVK_OPTION_FSR4_VARIANT, USVK_OPTION_XESS_VARIANT,
        USVK_OPTION_DLSS_BACKEND, USVK_OPTION_DLSS_PRESET, USVK_OPTION_REACTIVE_MASK, USVK_OPTION_FRAME_GEN,
        USVK_OPTION_FRAME_GEN_BACKEND, USVK_OPTION_FRAME_GEN_TARGET, USVK_OPTION_FRAME_GEN_MULTIPLIER,
        USVK_OPTION_FRAME_GEN_MIN_FPS,
        USVK_OPTION_DLSS5_MODEL, USVK_OPTION_DLSS5_SCALE, USVK_OPTION_DLSS5_INTENSITY, USVK_OPTION_DLSS5_STYLE,
        USVK_OPTION_DLSS5_TEMPORAL, USVK_OPTION_DLSS5_TIER
    };
    typedef char every_option_has_a_place[sizeof(kOrder) / sizeof(kOrder[0]) == USVK_OPTION_COUNT ? 1 : -1];
    (void)sizeof(every_option_has_a_place);
    for (size_t i = 0; i < sizeof(kOrder) / sizeof(kOrder[0]); ++i) {
        if (usvkScalerHasOption(id, kOrder[i]) && row-- == 0u)
            return (int)kOrder[i];
    }
    return -1;
}

UsVkScalerStage usvkScalerGetStage(UsVkScalerId id)
{
    const UsVkScalerDescriptor *d = usvkScalerGetDescriptor(id);
    if (!d || d->family == USVK_FAMILY_OFF)
        return USVK_STAGE_NONE;
    return d->family == USVK_FAMILY_NEURAL_RENDER ? USVK_STAGE_AFTER_TONE_MAPPING : USVK_STAGE_BEFORE_TONE_MAPPING;
}

void usvkSettingsInit(UsVkSettings *settings, const char *scalerKey)
{
    if (!settings)
        return;
    memset(settings, 0, sizeof(*settings));
    settings->scaler = usvkScalerGetIdByKey(scalerKey);
    for (int i = 0; i < USVK_OPTION_COUNT; ++i)
        settings->values[i] = usvkScalerOptionGetDescriptor((UsVkScalerOptionId)i)->defaultValue;
}

void usvkSettingsSet(UsVkSettings *settings, UsVkScalerOptionId option, const char *text)
{
    const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(option);
    if (!settings || !o)
        return;
    if (o->type != USVK_OPTION_TYPE_RANGE) {
        settings->values[option] = (float)(option == USVK_OPTION_QUALITY && text && text[0]
            ? (int)usvkQualityPresetFromKey(text) : usvkScalerOptionKeyToValue(option, text));
        return;
    }
    char *end = NULL;
    float value = text ? strtof(text, &end) : 0.0f;
    if (!text || end == text || !isfinite(value))
        value = o->defaultValue;
    if (value < o->minimum)
        value = o->minimum;
    if (value > o->maximum)
        value = o->maximum;
    if (option == USVK_OPTION_DLSS5_SCALE && value > 0.0f && value < 0.25f)
        value = 0.25f;
    settings->values[option] = value;
}

void usvkSettingsGetText(const UsVkSettings *settings, UsVkScalerOptionId option, char *outText, uint32_t textSize)
{
    const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(option);
    if (!outText || !textSize)
        return;
    outText[0] = '\0';
    if (!settings || !o)
        return;
    const char *key = o->type == USVK_OPTION_TYPE_RANGE ? NULL : option_value_to_key(o, (int)settings->values[option]);
    if (key)
        snprintf(outText, textSize, "%s", key);
    else
        snprintf(outText, textSize, "%g", (double)settings->values[option]);
}

bool usvkSettingsShowOption(const UsVkSettings *settings, UsVkScalerOptionId option)
{
    if (!settings || !usvkScalerOptionVisible(settings->scaler, option))
        return false;
    if (option == USVK_OPTION_FRAME_GEN_MULTIPLIER &&
        settings->values[USVK_OPTION_FRAME_GEN_TARGET] != (float)USVK_FRAMEGEN_TARGET_NONE)
        return false;
    if (option == USVK_OPTION_FRAME_GEN_BACKEND || option == USVK_OPTION_FRAME_GEN_MULTIPLIER ||
        option == USVK_OPTION_FRAME_GEN_MIN_FPS || option == USVK_OPTION_FRAME_GEN_TARGET)
        return settings->values[USVK_OPTION_FRAME_GEN] != 0.0f;
    return true;
}

bool usvkSettingsNeedNewUpscaler(const UsVkSettings *from, const UsVkSettings *to)
{
    if (!from || !to || from->scaler != to->scaler)
        return true;
    for (int i = 0; i < USVK_OPTION_COUNT; ++i) {
        switch (i) {
        case USVK_OPTION_SHARPNESS:
        case USVK_OPTION_FRAME_GEN:
        case USVK_OPTION_FRAME_GEN_BACKEND:
        case USVK_OPTION_FRAME_GEN_MULTIPLIER:
        case USVK_OPTION_FRAME_GEN_MIN_FPS:
        case USVK_OPTION_FRAME_GEN_TARGET:
        case USVK_OPTION_DLSS5_INTENSITY:
        case USVK_OPTION_DLSS5_STYLE:
            continue;
        default:
            if (usvkScalerHasOption(to->scaler, (UsVkScalerOptionId)i) && from->values[i] != to->values[i])
                return true;
        }
    }
    return false;
}

bool usvkSettingsGetFrameGen(const UsVkSettings *settings, float displayHz, UsVkFrameGenSettings *outFrameGen)
{
    UsVkFrameGenSettings result;
    memset(&result, 0, sizeof(result));
    result.multiplier = 1u;
    if (settings && usvkScalerHasOption(settings->scaler, USVK_OPTION_FRAME_GEN) &&
        settings->values[USVK_OPTION_FRAME_GEN] != 0.0f) {
        const float most = usvkScalerOptionGetDescriptor(USVK_OPTION_FRAME_GEN_MULTIPLIER)->maximum;
        const float target = settings->values[USVK_OPTION_FRAME_GEN_TARGET];
        float multiplier = settings->values[USVK_OPTION_FRAME_GEN_MULTIPLIER];
        result.enabled = true;
        result.minFps = fmaxf(settings->values[USVK_OPTION_FRAME_GEN_MIN_FPS], 0.0f);
        result.targetFps = target == (float)USVK_FRAMEGEN_TARGET_DISPLAY ? displayHz : target;
        if (!(result.targetFps > 0.0f) || !isfinite(result.targetFps))
            result.targetFps = 0.0f;
        if (result.targetFps > 0.0f)
            multiplier = result.minFps > 0.0f ? ceilf(result.targetFps / result.minFps - 0.01f) : most;
        else if (multiplier == 0.0f && displayHz > 0.0f)
            multiplier = most;
        result.multiplier = (uint32_t)fminf(fmaxf(multiplier, 2.0f), most);
    }
    if (outFrameGen)
        *outFrameGen = result;
    return result.enabled;
}

static size_t append(char *text, size_t size, size_t used, const char *key, const char *value)
{
    const size_t room = used < size ? size - used : 0u;
    return used + (size_t)snprintf(room ? text + used : NULL, room, "%s%s=%s", used ? ";" : "", key, value);
}

uint32_t usvkSettingsToString(const UsVkSettings *settings, char *outText, uint32_t textSize)
{
    if (!outText)
        textSize = 0u;
    if (textSize)
        outText[0] = '\0';
    if (!settings)
        return 0u;
    size_t used = append(outText, textSize, 0u, "scaler", usvkScalerGetKey(settings->scaler));
    for (int i = 0; i < USVK_OPTION_COUNT; ++i) {
        char value[64];
        usvkSettingsGetText(settings, (UsVkScalerOptionId)i, value, sizeof(value));
        used = append(outText, textSize, used, usvkScalerOptionGetDescriptor((UsVkScalerOptionId)i)->key, value);
    }
    return (uint32_t)used;
}

/* Finds `key` in "a=1;b=2" and copies what it is. */
static bool find_value(const char *text, const char *key, char *out, size_t size)
{
    const size_t length = strlen(key);
    while (text && *text) {
        const char *const end = strchr(text, ';');
        const size_t whole = end ? (size_t)(end - text) : strlen(text);
        if (whole > length && text[length] == '=' && !strncmp(text, key, length)) {
            const size_t count = whole - length - 1u < size - 1u ? whole - length - 1u : size - 1u;
            memcpy(out, text + length + 1u, count);
            out[count] = '\0';
            return true;
        }
        text = end ? end + 1 : NULL;
    }
    return false;
}

void usvkSettingsFromString(UsVkSettings *settings, const char *text)
{
    char value[64];
    if (!settings)
        return;
    if (find_value(text, "scaler", value, sizeof(value)))
        usvkSettingsInit(settings, value);
    for (int i = 0; i < USVK_OPTION_COUNT; ++i)
        if (find_value(text, usvkScalerOptionGetDescriptor((UsVkScalerOptionId)i)->key, value, sizeof(value)))
            usvkSettingsSet(settings, (UsVkScalerOptionId)i, value);
}
