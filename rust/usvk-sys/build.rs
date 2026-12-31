use std::path::Path;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for path in [
        "CMakeLists.txt",
        "include",
        "src",
        "shaders",
        "upstream",
        "cmake",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
    println!("cargo:rerun-if-env-changed=CXXSTDLIB");

    let neural_render = std::env::var_os("CARGO_FEATURE_NEURAL_RENDER").is_some();
    let on_off = |on: bool| if on { "ON" } else { "OFF" };
    let build = cmake::Config::new(&root)
        // The networks are unusably slow to set up without optimisation.
        .profile("Release")
        .define("USVK_BUILD_TESTS", "OFF")
        .define("USVK_BUILD_PROBE", "OFF")
        .define("USVK_BUILD_EXAMPLES", "OFF")
        .define("USVK_BUILD_SETUP", "ON")
        .define("USVK_BUILD_SHARED", "OFF")
        .define("USVK_BUILD_DLSS_NR", on_off(neural_render))
        .build_target("usvk_vulkan")
        .build()
        .join("build");

    // Multi-configuration generators add a directory for the configuration.
    println!("cargo:rustc-link-search=native={}", build.display());
    println!(
        "cargo:rustc-link-search=native={}",
        build.join("Release").display()
    );
    println!("cargo:rustc-link-lib=static=usvk_vulkan");
    println!("cargo:include={}", root.join("include").display());
    if neural_render {
        println!(
            "cargo:dlssnr_shaders={}",
            build.join("dlssnr_shaders").display()
        );
    }

    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    println!(
        "cargo:rustc-link-lib={}",
        if os == "windows" {
            "vulkan-1"
        } else {
            "vulkan"
        }
    );
    match os.as_str() {
        "windows" => println!("cargo:rustc-link-lib=winhttp"),
        "android" => println!("cargo:rustc-link-lib=log"),
        _ => {}
    }
    if let Some(library) = cxx_standard_library(&os) {
        println!("cargo:rustc-link-lib={library}");
    }
}

/// The C++ library the compiler uses, asked of the compiler because a Linux
/// system may default to either. `CXXSTDLIB` overrides it.
fn cxx_standard_library(os: &str) -> Option<String> {
    if let Ok(name) = std::env::var("CXXSTDLIB") {
        return (!name.is_empty()).then_some(name);
    }
    match os {
        "windows" if std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "msvc") => None,
        "macos" | "ios" | "freebsd" | "openbsd" => Some("c++".into()),
        "android" => Some("c++_shared".into()),
        _ => {
            let probe = Path::new(&std::env::var_os("OUT_DIR")?).join("stdlib_probe.cpp");
            std::fs::write(&probe, "#include <cstddef>\nUSVK_LIBCPP=_LIBCPP_VERSION\n").ok()?;
            let expanded = cc::Build::new().cpp(true).file(&probe).try_expand().ok()?;
            let is_libcxx =
                !String::from_utf8_lossy(&expanded).contains("USVK_LIBCPP=_LIBCPP_VERSION");
            Some(if is_libcxx { "c++" } else { "stdc++" }.into())
        }
    }
}
