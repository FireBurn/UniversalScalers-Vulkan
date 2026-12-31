//! `cargo run -p usvk-bindgen` rewrites `usvk-sys/src/bindings.rs`;
//! with `-- --check` it only reports whether the file is up to date.

use bindgen::callbacks::{DeriveTrait, ImplementsTrait, ParseCallbacks};
use std::path::Path;
use std::process::ExitCode;

/// Only reached through types that come from `ash`.
const UNUSED: &str = "VkMemory(Heap|Type)(Flags)?|VkDevice(Queue)?Create(Info|Flags)|VkDeviceSize\
    |VkInternalAllocationType|VkSystemAllocationScope|VkFlags|PFN_vk.*([Aa]llocation|Free)(Function|Notification)?";

/// Vulkan types taken from `ash`. The other Vulkan structs the headers use
/// are newer than ash 0.38, so they are generated.
const HANDLES: &[&str] = &[
    "Buffer",
    "CommandBuffer",
    "Device",
    "Fence",
    "Image",
    "ImageView",
    "Instance",
    "PhysicalDevice",
    "Queue",
    "Semaphore",
    "SwapchainKHR",
];
const PLAIN: &[&str] = &[
    "ColorSpaceKHR",
    "Format",
    "ImageLayout",
    "PhysicalDeviceFeatures",
    "PhysicalDeviceMemoryProperties",
    "PresentModeKHR",
    "Result",
    "StructureType",
];
const FLAGS: &[(&str, &str)] = &[
    ("VkImageUsageFlags", "ImageUsageFlags"),
    ("VkMemoryPropertyFlags", "MemoryPropertyFlags"),
];
const WITH_LIFETIME: &[&str] = &[
    "AllocationCallbacks",
    "DeviceCreateInfo",
    "PhysicalDeviceCooperativeMatrixFeaturesKHR",
    "PhysicalDeviceShaderImageAtomicInt64FeaturesEXT",
    "PhysicalDeviceVulkan11Features",
    "PhysicalDeviceVulkan12Features",
    "PhysicalDeviceVulkan13Features",
];

#[derive(Debug)]
struct AshTypes;

impl ParseCallbacks for AshTypes {
    fn blocklisted_type_implements_trait(
        &self,
        _name: &str,
        derive: DeriveTrait,
    ) -> Option<ImplementsTrait> {
        match derive {
            DeriveTrait::Copy | DeriveTrait::Debug | DeriveTrait::Default => {
                Some(ImplementsTrait::Yes)
            }
            _ => Some(ImplementsTrait::No),
        }
    }
}

fn main() -> ExitCode {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let include = here.join("../../include");
    let target = here.join("../usvk-sys/src/bindings.rs");

    let mut builder = bindgen::Builder::default()
        .header(include.join("usvk.h").display().to_string())
        .clang_arg(format!("-I{}", include.display()))
        .parse_callbacks(Box::new(AshTypes))
        .allowlist_function("usvk.*")
        .allowlist_type("UsVk.*")
        .allowlist_var("USVK_.*")
        .default_enum_style(bindgen::EnumVariation::NewType {
            is_bitfield: false,
            is_global: false,
        })
        // The unnamed enums are bit flags.
        .constified_enum("_bindgen_ty_.*|.*unnamed.*|.*anonymous.*")
        .prepend_enum_name(false)
        .derive_default(true)
        .generate_comments(false)
        .rust_target(bindgen::RustTarget::stable(77, 0).expect("supported Rust version"))
        .raw_line("use ash::vk;")
        .blocklist_type(UNUSED)
        .blocklist_type("PFN_vkGetDeviceProcAddr")
        .raw_line("pub type PFN_vkGetDeviceProcAddr = Option<vk::PFN_vkGetDeviceProcAddr>;")
        .blocklist_type("VkBool32")
        .raw_line("pub type VkBool32 = vk::Bool32;");
    for name in HANDLES {
        builder = builder
            .blocklist_type(format!("Vk{name}(_T)?"))
            .raw_line(format!("pub type Vk{name} = vk::{name};"));
    }
    for name in PLAIN {
        builder = builder
            .blocklist_type(format!("Vk{name}"))
            .raw_line(format!("pub type Vk{name} = vk::{name};"));
    }
    for (c_name, ash_name) in FLAGS {
        builder = builder
            .blocklist_type(c_name)
            .raw_line(format!("pub type {c_name} = vk::{ash_name};"));
    }
    for name in WITH_LIFETIME {
        builder = builder
            .blocklist_type(format!("Vk{name}"))
            .raw_line(format!("pub type Vk{name} = vk::{name}<'static>;"));
    }

    let text = match builder.generate() {
        Ok(bindings) => bindings.to_string(),
        Err(error) => {
            eprintln!("bindgen failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if std::env::args().any(|arg| arg == "--check") {
        if std::fs::read_to_string(&target).is_ok_and(|old| old == text) {
            println!("bindings.rs is up to date");
            return ExitCode::SUCCESS;
        }
        eprintln!("bindings.rs is out of date: run `cargo run -p usvk-bindgen`");
        return ExitCode::FAILURE;
    }
    if let Err(error) = std::fs::write(&target, text) {
        eprintln!("cannot write {}: {error}", target.display());
        return ExitCode::FAILURE;
    }
    println!("wrote {}", target.display());
    ExitCode::SUCCESS
}
