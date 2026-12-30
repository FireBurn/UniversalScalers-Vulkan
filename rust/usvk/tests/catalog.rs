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
    for (row, scaler) in Scaler::ALL.iter().enumerate() {
        // SAFETY: takes any row.
        let id = unsafe { sys::usvkScalerGetMenuScaler(row as u32) };
        assert_eq!(id as u32, scaler.to_raw().0);
    }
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
fn asset_loaders_outlive_what_made_them() {
    let folder = std::env::temp_dir().join(format!("usvk-rust-{}", std::process::id()));
    std::fs::create_dir_all(folder.join("own")).unwrap();
    std::fs::write(folder.join("own/file"), "x").unwrap();
    let copy = AssetLoader::directory(folder.join("own")).unwrap().clone();
    assert!(copy.contains("file") && !copy.contains("other"));

    std::env::set_var("USVK_DATA_DIR", &folder);
    let set = folder.join("models/xess/2.0.2-1");
    std::fs::create_dir_all(&set).unwrap();
    std::fs::write(set.join("xess-quality-1.xessvk"), "x").unwrap();
    let mut shared = usvk::SharedAssets::open("test", None).unwrap();
    assert_eq!(shared.poll(), None);
    assert_eq!(shared.folder("xess"), Some(set));
    let loader = shared.loader();
    drop(shared);
    assert!(loader.contains("xess/xess-quality-1.xessvk"));
    assert!(loader.installed().raw.hasXessQuality1);
    drop(loader);
    std::fs::remove_dir_all(&folder).unwrap();
    assert!(usvk::library_description().starts_with("2."));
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
