# UniversalScalers-Vulkan v2.0.0

Card-agnostic Vulkan library providing unified super resolution, frame generation, and neural rendering behind a clean C11 public API.

## Architecture & Targets

The repository exports **two public CMake targets**:

| Target | Vulkan Required | Purpose |
| --- | --- | --- |
| `UniversalScalers::Catalog` | No | Pure C11 scaler catalog, UI options, quality ratios, config key mapping (`include/usvk_catalog.h`). |
| `UniversalScalers::Vulkan` | Yes | Unified upscaler context, GPU capability probing, FSR 3.1.6, FSR 4.1.2, XeSS 2.0.2, DLSS 4.5, SGSR2, NIS, FrameGen 3.1.6, and DLSS 5 Neural Rendering (`include/usvk.h`). |

## Public Headers

- [usvk.h](include/usvk.h) — umbrella header
- [usvk_catalog.h](include/usvk_catalog.h) — zero-Vulkan metadata catalog (`UsVkScalerId`, quality presets, option descriptors, keys/aliases)
- [usvk_types.h](include/usvk_types.h) — `UsVkResult`, `UsVkImage`, `UsVkBuffer`, `UsVkAssetLoader`, memory selection, depth math, temporal camera-cut helpers
- [usvk_capabilities.h](include/usvk_capabilities.h) — `usvkQueryDeviceCapabilities`, `usvkQueryRequiredDeviceFeatures`, `usvkIntersectEnabledCapabilities`, `usvkProbeInstalledAssets`, variant availability & auto-selection
- [usvk_fsr4.h](include/usvk_fsr4.h) — FSR 4.1.2 schedule, shader loader, and Vulkan backend (`412_i8_2` Navi2, `412_lite_i8` Lite, `412_i8` RDNA3, `412_fp8` RDNA4)
- [usvk_upscaler.h](include/usvk_upscaler.h) — `UsVkUpscalerContext` owning all 6 scalers + `AUTO`
- [usvk_framegen.h](include/usvk_framegen.h) — AMD FSR 3.1.6 Frame Generation + swapchain pacing policy
- [usvk_neural_render.h](include/usvk_neural_render.h) — Card-agnostic DLSS 5 Neural Rendering (`Wave32 Software MMA`, `CoopMat FP16`, `CoopMat FP8`)

## Rust

The [`rust`](rust/README.md) directory has a `usvk` crate built on [`ash`](https://crates.io/crates/ash).

## Supported Scalers

| Scaler Key | Technology | Execution Notes |
| --- | --- | --- |
| `auto` | Automatic | Selects best verified scaler/variant for the active Vulkan device and installed assets. |
| `fsr4` | AMD FSR 4.1.2 | External runtime SPIR-V models (`412_i8_2`, `412_lite_i8`, `412_i8`, `412_fp8`) converted from AMD's driver. |
| `fsr3` | AMD FSR 3.1.6 | Self-contained embedded SPIR-V from FidelityFX SDK (`upstream/ffx-2.3.0`). |
| `xess` | Intel XeSS 2.0.2 | Recovered DP4a U-Net (`xess/xess-quality-1.xessvk`) for Quality 540p/720p/1080p, or embedded spatial fallback. |
| `dlss` | NVIDIA DLSS 4.5 / Cross-Vendor | Transformer K weights (`dlss_models/dlss_k.bin`), Swin+DFN embedded SPIR-V, or cross-vendor emulation via FSR4/XeSS/FSR3. |
| `sgsr2` | Qualcomm SGSR 2 | Embedded 2-pass temporal compute pipeline. |
| `nis` | NVIDIA Image Scaling v1.0.3 | Embedded single-pass spatial directional scaler/sharpener. |

## Build & Verify

```bash
cmake -S . -B build -DCMAKE_C_STANDARD=11 -DCMAKE_C_EXTENSIONS=OFF
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/usvk_capability_probe
```
