//! Rust interface to UniversalScalers-Vulkan.
//!
//! * [`Scaler`], [`Quality`] and [`ScalerOption`] describe the scalers, enough
//!   to build a settings menu.
//! * [`GpuCapabilities`] and [`DeviceFeatures`] say what a GPU can run and what
//!   to enable when creating the `VkDevice`.
//! * [`Upscaler`] and [`FrameGenerator`] record work into your command buffers,
//!   as does `NeuralRenderer` with the `neural-render` feature.
//!
//! Vulkan handles come from [`ash`]. Calls that use them are `unsafe`: the
//! library cannot check that a handle is alive or that the GPU has finished.
//!
//! What this crate does not wrap, such as frame pacing for generated frames,
//! is in [`sys`].

mod assets;
mod capabilities;
mod catalog;
mod error;
mod framegen;
mod image;
#[cfg(feature = "neural-render")]
mod neural;
mod setup;
mod upscaler;

pub use assets::{AssetLoader, InstalledAssets};
pub use capabilities::{Availability, DeviceFeatures, GpuCapabilities};
pub use catalog::{
    Choice, DlssBackend, DlssPreset, Fsr4Variant, NrMode, NrStyle, NrTier, OptionKind, Quality,
    Scaler, ScalerOption, XessVariant,
};
pub use error::{Error, Result};
pub use framegen::{
    FrameGenBackend, FrameGenCamera, FrameGenChoice, FrameGenColor, FrameGenConfig,
    FrameGenDispatch, FrameGenImage, FrameGenPrepare, FrameGenTransfer, FrameGenerator,
};
pub use image::Image;
#[cfg(feature = "neural-render")]
pub use neural::{Motion, NeuralConfig, NeuralFrame, NeuralRenderer};
pub use setup::{FetchEvent, SharedAssets};
pub use upscaler::{
    camera_cut, dynamic_resolution_scale, jitter_offset, jitter_phase_count, render_extent,
    CameraState, UpscaleFrame, Upscaler, UpscalerConfig, UpscalerStatus,
};
pub use usvk_sys as sys;

/// The version of the library in use and where it is from. It may be newer than
/// the one this crate was built with.
pub fn library_description() -> &'static str {
    // SAFETY: always callable.
    static_text(unsafe { sys::usvkGetLibraryDescription() })
}

/// Text the library owns for the life of the program.
fn static_text(text: *const std::ffi::c_char) -> &'static str {
    if text.is_null() {
        return "";
    }
    // SAFETY: only called on string literals returned by the library.
    unsafe { std::ffi::CStr::from_ptr(text) }
        .to_str()
        .unwrap_or_default()
}

/// Text in a fixed-size field of a C struct.
fn field_text(field: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = field
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
