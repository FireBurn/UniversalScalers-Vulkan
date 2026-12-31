use crate::static_text;
use std::ffi::CString;
use usvk_sys as sys;

macro_rules! catalog_enum {
    ($(#[$meta:meta])* $name:ident: $raw:ident { $($(#[$doc:meta])* $variant:ident = $value:ident),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name { $($(#[$doc])* $variant),* }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),*];

            pub fn to_raw(self) -> sys::$raw {
                match self { $(Self::$variant => sys::$raw::$value),* }
            }

            pub fn from_raw(raw: sys::$raw) -> Option<Self> {
                match raw { $(sys::$raw::$value => Some(Self::$variant),)* _ => None }
            }
        }
    };
}
pub(crate) use catalog_enum;

catalog_enum!(Scaler: UsVkScalerId {
    Off = USVK_SCALER_OFF,
    Auto = USVK_SCALER_AUTO,
    Fsr1 = USVK_SCALER_FSR1,
    Fsr3 = USVK_SCALER_FSR3,
    Fsr4 = USVK_SCALER_FSR4,
    Xess = USVK_SCALER_XESS,
    Dlss = USVK_SCALER_DLSS,
    /// Neural Rendering: run it with `NeuralRenderer`, not `Upscaler`.
    Dlss5 = USVK_SCALER_DLSS5,
    Nis = USVK_SCALER_NIS,
    Asr = USVK_SCALER_ASR,
    Sgsr1 = USVK_SCALER_SGSR1,
    Sgsr2 = USVK_SCALER_SGSR2,
});
catalog_enum!(Quality: UsVkQualityPreset {
    NativeAa = USVK_QUALITY_NATIVE_AA,
    Quality = USVK_QUALITY_QUALITY,
    Balanced = USVK_QUALITY_BALANCED,
    Performance = USVK_QUALITY_PERFORMANCE,
    UltraPerformance = USVK_QUALITY_ULTRA_PERFORMANCE,
    Custom = USVK_QUALITY_CUSTOM,
});
catalog_enum!(Fsr4Variant: UsVkFsr4Variant {
    Auto = USVK_FSR4_VARIANT_AUTO,
    Navi2 = USVK_FSR4_VARIANT_412_NAVI2,
    Lite = USVK_FSR4_VARIANT_412_LITE,
    Rdna3 = USVK_FSR4_VARIANT_412_RDNA3,
    Fp8 = USVK_FSR4_VARIANT_412_FP8,
});
catalog_enum!(XessVariant: UsVkXessVariant {
    Auto = USVK_XESS_VARIANT_AUTO,
    Dp4aUnet = USVK_XESS_VARIANT_DP4A_UNET,
    Spatial = USVK_XESS_VARIANT_SPATIAL,
});
catalog_enum!(DlssBackend: UsVkDlssBackend {
    Auto = USVK_DLSS_BACKEND_AUTO,
    Dlss4K = USVK_DLSS_BACKEND_DLSS4_K,
    Dlss45M = USVK_DLSS_BACKEND_DLSS45_M,
    Dlss45L = USVK_DLSS_BACKEND_DLSS45_L,
    Fsr4Emulated = USVK_DLSS_BACKEND_FSR4_EMULATED,
    XessEmulated = USVK_DLSS_BACKEND_XESS_EMULATED,
    Fsr3Emulated = USVK_DLSS_BACKEND_FSR3_EMULATED,
    SwinDfn = USVK_DLSS_BACKEND_SWIN_DFN,
});
catalog_enum!(DlssPreset: UsVkDlssPreset {
    Auto = USVK_DLSS_PRESET_AUTO,
    CnnBalanced = USVK_DLSS_PRESET_CNN_BALANCED,
    TransformerK = USVK_DLSS_PRESET_TRANSFORMER_K,
    TransformerSharp = USVK_DLSS_PRESET_TRANSFORMER_SHARP,
});
catalog_enum!(NrMode: UsVkNrModeId {
    Off = USVK_NR_OFF,
    Auto = USVK_NR_AUTO,
    SmallFp8 = USVK_NR_SMALL_FP8,
});
catalog_enum!(NrTier: UsVkNrTier {
    Auto = USVK_NR_TIER_AUTO,
    Wave32Software = USVK_NR_TIER_WAVE32_SW,
    CoopMatFp16 = USVK_NR_TIER_COOPMAT_FP16,
    CoopMatFp8 = USVK_NR_TIER_COOPMAT_FP8,
    CoopMatRows64 = USVK_NR_TIER_COOPMAT_ROWS64,
});
catalog_enum!(NrStyle: UsVkNrStyle {
    Default = USVK_NR_STYLE_DEFAULT,
    Natural = USVK_NR_STYLE_NATURAL,
    Cinematic = USVK_NR_STYLE_CINEMATIC,
});
catalog_enum!(OptionKind: UsVkScalerOptionType {
    Enum = USVK_OPTION_TYPE_ENUM,
    Range = USVK_OPTION_TYPE_RANGE,
    Bool = USVK_OPTION_TYPE_BOOL,
});
catalog_enum!(ScalerOption: UsVkScalerOptionId {
    Quality = USVK_OPTION_QUALITY,
    Sharpness = USVK_OPTION_SHARPNESS,
    Fsr4Variant = USVK_OPTION_FSR4_VARIANT,
    XessVariant = USVK_OPTION_XESS_VARIANT,
    DlssBackend = USVK_OPTION_DLSS_BACKEND,
    DlssPreset = USVK_OPTION_DLSS_PRESET,
    ReactiveMask = USVK_OPTION_REACTIVE_MASK,
    FrameGen = USVK_OPTION_FRAME_GEN,
    FrameGenMultiplier = USVK_OPTION_FRAME_GEN_MULTIPLIER,
    FrameGenMinFps = USVK_OPTION_FRAME_GEN_MIN_FPS,
    Dlss5Scale = USVK_OPTION_DLSS5_SCALE,
    Dlss5Intensity = USVK_OPTION_DLSS5_INTENSITY,
    Dlss5Style = USVK_OPTION_DLSS5_STYLE,
    Dlss5Temporal = USVK_OPTION_DLSS5_TEMPORAL,
    Dlss5Tier = USVK_OPTION_DLSS5_TIER,
    FrameGenBackend = USVK_OPTION_FRAME_GEN_BACKEND,
    Dlss5Model = USVK_OPTION_DLSS5_MODEL,
    FrameGenTarget = USVK_OPTION_FRAME_GEN_TARGET,
});

/// One choice of an option, for a menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub label: &'static str,
    /// The text to store in a config file.
    pub key: &'static str,
    pub value: i32,
}

impl Scaler {
    fn descriptor(self) -> Option<&'static sys::UsVkScalerDescriptor> {
        // SAFETY: returns null or a pointer to a constant table.
        unsafe { sys::usvkScalerGetDescriptor(self.to_raw()).as_ref() }
    }

    /// The text to store in a config file.
    pub fn key(self) -> &'static str {
        // SAFETY: takes any id and returns a string literal.
        static_text(unsafe { sys::usvkScalerGetKey(self.to_raw()) })
    }

    /// Reads a config key or one of its aliases. Unknown text gives `None`.
    pub fn from_key(key: &str) -> Option<Self> {
        let text = CString::new(key).ok()?;
        // SAFETY: `text` is a valid C string for the call.
        let scaler = Self::from_raw(unsafe { sys::usvkScalerGetIdByKey(text.as_ptr()) })?;
        // The library reads text it does not know as "off".
        let means_off = ["off", "none", "native", "disabled"]
            .iter()
            .any(|word| key.eq_ignore_ascii_case(word));
        (scaler != Self::Off || means_off).then_some(scaler)
    }

    pub fn label(self) -> &'static str {
        self.descriptor().map_or("", |d| static_text(d.label))
    }

    pub fn vendor(self) -> &'static str {
        self.descriptor().map_or("", |d| static_text(d.vendor))
    }

    pub fn description(self) -> &'static str {
        self.descriptor().map_or("", |d| static_text(d.description))
    }

    fn has_flag(self, flag: u32) -> bool {
        self.descriptor().is_some_and(|d| d.flags & flag != 0)
    }

    pub fn needs_motion_vectors(self) -> bool {
        self.has_flag(sys::USVK_SCALER_FLAG_MOTION_VECTORS)
    }

    pub fn needs_depth(self) -> bool {
        self.has_flag(sys::USVK_SCALER_FLAG_DEPTH)
    }

    pub fn needs_jitter(self) -> bool {
        self.has_flag(sys::USVK_SCALER_FLAG_JITTER)
    }

    pub fn takes_reactive_mask(self) -> bool {
        self.has_flag(sys::USVK_SCALER_FLAG_REACTIVE_MASK)
    }

    /// The options a menu should show for this scaler.
    pub fn options(self) -> impl Iterator<Item = ScalerOption> {
        ScalerOption::ALL.iter().copied().filter(move |option| {
            // SAFETY: takes any pair of ids.
            unsafe { sys::usvkScalerOptionVisible(self.to_raw(), option.to_raw()) }
        })
    }
}

impl Quality {
    pub fn key(self) -> &'static str {
        // SAFETY: takes any preset and returns a string literal.
        static_text(unsafe { sys::usvkQualityPresetGetKey(self.to_raw()) })
    }

    /// Output size divided by render size, along one side.
    pub fn upscale_factor(self) -> f32 {
        // SAFETY: takes any preset.
        unsafe { sys::usvkQualityPresetGetUpscaleFactor(self.to_raw()) }
    }

    /// What to add to the texture LOD bias at this render size.
    pub fn mip_bias(self) -> f32 {
        // SAFETY: takes any preset.
        unsafe { sys::usvkQualityPresetGetDefaultMipBias(self.to_raw()) }
    }
}

impl ScalerOption {
    fn descriptor(self) -> Option<&'static sys::UsVkOptionDescriptor> {
        // SAFETY: returns null or a pointer to a constant table.
        unsafe { sys::usvkScalerOptionGetDescriptor(self.to_raw()).as_ref() }
    }

    pub fn key(self) -> &'static str {
        self.descriptor().map_or("", |d| static_text(d.key))
    }

    pub fn label(self) -> &'static str {
        self.descriptor().map_or("", |d| static_text(d.label))
    }

    pub fn description(self) -> &'static str {
        self.descriptor().map_or("", |d| static_text(d.description))
    }

    pub fn kind(self) -> Option<OptionKind> {
        OptionKind::from_raw(self.descriptor()?.type_)
    }

    pub fn default_value(self) -> f32 {
        self.descriptor().map_or(0.0, |d| d.defaultValue)
    }

    /// Lowest value, highest value and step.
    pub fn range(self) -> (f32, f32, f32) {
        self.descriptor()
            .map_or((0.0, 0.0, 0.0), |d| (d.minimum, d.maximum, d.step))
    }

    pub fn choices(self) -> Vec<Choice> {
        let Some(descriptor) = self.descriptor().filter(|d| !d.choices.is_null()) else {
            return Vec::new();
        };
        // SAFETY: the table holds `choiceCount` constant entries.
        unsafe { std::slice::from_raw_parts(descriptor.choices, descriptor.choiceCount) }
            .iter()
            .map(|choice| Choice {
                label: static_text(choice.label),
                key: static_text(choice.key),
                value: choice.value,
            })
            .collect()
    }
}
