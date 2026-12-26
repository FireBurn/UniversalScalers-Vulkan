//! Raw bindings to the UniversalScalers-Vulkan C API. Vulkan types are the
//! ones from [`ash`]. Use the `usvk` crate for a safer interface.
//!
//! `bindings.rs` is generated: `cargo run -p usvk-bindgen`. It is for 64-bit
//! targets only.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
#![allow(clippy::all)]

#[cfg(not(target_pointer_width = "64"))]
compile_error!("usvk-sys supports 64-bit targets only");

include!("bindings.rs");
