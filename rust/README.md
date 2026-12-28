# Rust crates

| Crate | Purpose |
| --- | --- |
| `usvk` | The interface to use: scaler catalogue, GPU checks, upscaling, frame generation and DLSS 5 Neural Rendering. |
| `usvk-sys` | Raw bindings. Its build script compiles the C library with CMake. |
| `usvk-bindgen` | Regenerates the bindings after a header changes. |

Vulkan types come from [`ash`](https://crates.io/crates/ash) 0.38. 64-bit targets only.

## Use

```toml
[dependencies]
usvk = { path = "extern/UniversalScalers-Vulkan/rust/usvk" }
```

Building needs CMake, a C and C++20 compiler, and the Vulkan headers and loader. The
`neural-render` feature also compiles the DLSS 5 shaders, which takes a few minutes the first time.

```rust
// Creating the device. Set your renderer's own features through `features`:
// Vulkan allows only one of each feature struct.
let mut features = usvk::DeviceFeatures::query(&instance, physical_device)?;
features.vulkan13().dynamic_rendering = vk::TRUE;
extensions.extend(features.extension_names().iter().map(|name| name.as_ptr()));
let info = features.attach(device_info.enabled_extension_names(&extensions));
let device = instance.create_device(physical_device, &info, None)?;
let capabilities = usvk::GpuCapabilities::query(physical_device)?.enabled_by(&info);

// Setting up.
let scaler = usvk::Scaler::Fsr3;
let render = usvk::render_extent(scaler, usvk::Quality::Quality, 0.0, output_size).unwrap();
let mut config = usvk::UpscalerConfig::new(scaler, render, output_size);
config.capabilities = Some(capabilities);
let mut upscaler =
    usvk::Upscaler::new(&instance, physical_device, &device, queue, queue_family, &config)?;

// Each frame.
let mut frame = usvk::UpscaleFrame::new(color, output);
frame.depth = Some(depth);
frame.motion_vectors = Some(motion);
frame.jitter = jitter;
frame.index = frame_index;
frame.reset = camera_cut;
upscaler.dispatch(command_buffer, &frame)?;
```

The spatial scalers (NIS, FSR 1, SGSR 1) need only a color image. Every other scaler also needs depth and motion vectors.
FSR 4, XeSS, DLSS and frame generation other than FSR 3 need files that cannot be shipped. `SharedAssets` downloads and
converts them, into a folder that every game shares:

```rust
let mut assets = usvk::SharedAssets::open("my-game", Some(&folder_with_usvk_setup))?;
if assets.needs_fetch(&capabilities) {
    assets.fetch(&capabilities)?;
}
config.assets = Some(assets.loader());
// Each frame.
while let Some(event) = assets.poll() { /* show it; look again at what is installed when it has finished */ }
```

`usvk-setup` is built by CMake, not by Cargo: `cmake --build build --target usvk_setup`. The
[integration guide](../INTEGRATION_GUIDE.md) has the rest.

## Check

```bash
cargo test
cargo test -p usvk --test gpu -- --ignored --nocapture   # upscales on a real GPU
cargo run -p usvk-bindgen -- --check                     # bindings match the headers
```

`USVK_TEST_GPU=1` picks the second GPU. With `--features neural-render`, set `USVK_TEST_MODELS` to
the directory holding the extracted DLSS 5 weights.
