use ash::vk;
use usvk::{render_extent, AssetLoader, OptionKind, Quality, Scaler, ScalerOption};

const FULL_HD: vk::Extent2D = vk::Extent2D {
    width: 1920,
    height: 1080,
};

#[test]
fn the_crate_knows_every_scaler_and_option_in_the_library() {
    use usvk::sys;
    assert_eq!(
        Scaler::ALL.len() as u32,
        sys::UsVkScalerId::USVK_SCALER_COUNT.0
    );
    assert_eq!(
        ScalerOption::ALL.len() as u32,
        sys::UsVkScalerOptionId::USVK_OPTION_COUNT.0
    );
    assert_eq!(
        Quality::ALL.len() as u32,
        sys::UsVkQualityPreset::USVK_QUALITY_COUNT.0
    );
}

#[test]
fn keys_survive_a_round_trip() {
    for &scaler in Scaler::ALL {
        assert!(!scaler.label().is_empty(), "{scaler:?} has no label");
        assert_eq!(Scaler::from_key(scaler.key()), Some(scaler));
    }
}

#[test]
fn unknown_keys_are_not_mistaken_for_off() {
    assert_eq!(Scaler::from_key("warp-drive"), None);
    assert_eq!(Scaler::from_key(""), None);
    assert_eq!(Scaler::from_key("fsr3\0"), None);
    assert_eq!(Scaler::from_key("None"), Some(Scaler::Off));
}

#[test]
fn spatial_scaling_needs_no_motion() {
    assert!(!Scaler::Nis.needs_motion_vectors());
    assert!(Scaler::Fsr3.needs_motion_vectors());
    assert!(Scaler::Fsr3.needs_depth());
}

#[test]
fn options_have_what_a_menu_needs() {
    let options: Vec<_> = Scaler::Fsr3.options().collect();
    assert!(options.contains(&ScalerOption::Quality));
    for option in options {
        assert!(!option.label().is_empty(), "{option:?} has no label");
        if option.kind() == Some(OptionKind::Enum) {
            assert!(!option.choices().is_empty(), "{option:?} has no choices");
        }
    }
}

#[test]
fn render_size_follows_the_preset() {
    let extent = render_extent(Scaler::Fsr3, Quality::Quality, 0.0, FULL_HD).unwrap();
    assert_eq!((extent.width, extent.height), (1280, 720));
    let native = render_extent(Scaler::Fsr3, Quality::NativeAa, 0.0, FULL_HD).unwrap();
    assert_eq!((native.width, native.height), (1920, 1080));
}

#[test]
fn an_empty_directory_has_no_models() {
    let loader = AssetLoader::directory(env!("CARGO_MANIFEST_DIR")).unwrap();
    assert!(loader.contains("Cargo.toml"));
    assert!(!loader.installed().raw.hasDlssWeightsK);
    assert!(AssetLoader::directory("x".repeat(600)).is_err());
}
