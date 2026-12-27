# UniversalScalers-Vulkan v2.0.0

Card-agnostic Vulkan library providing unified super resolution, frame generation, and neural rendering behind a clean C11 public API.

## Architecture & Targets

The repository exports **two public CMake targets**:

| Target | Vulkan Required | Purpose |
| --- | --- | --- |
| `UniversalScalers::Catalog` | No | Pure C11 scaler catalog, UI options, quality ratios, config key mapping (`include/usvk_catalog.h`). |
| `UniversalScalers::Vulkan` | Yes | Unified upscaler context, GPU capability probing, FSR 3.1.6, FSR 4.1.2, XeSS 2.0.2, DLSS 4 and 4.5, Arm ASR, SGSR 1 and 2, FSR 1, NIS, four kinds of frame generation, and DLSS 5 Neural Rendering (`include/usvk.h`). |

## Public Headers

- [usvk.h](include/usvk.h) — umbrella header
- [usvk_catalog.h](include/usvk_catalog.h) — zero-Vulkan metadata catalog (`UsVkScalerId`, quality presets, option descriptors, keys/aliases)
- [usvk_types.h](include/usvk_types.h) — `UsVkResult`, `UsVkImage`, `UsVkBuffer`, `UsVkAssetLoader`, memory selection, depth math, temporal camera-cut helpers
- [usvk_capabilities.h](include/usvk_capabilities.h) — `usvkQueryDeviceCapabilities`, `usvkQueryRequiredDeviceFeatures`, `usvkIntersectEnabledCapabilities`, `usvkProbeInstalledAssets`, variant availability & auto-selection
- [usvk_fsr4.h](include/usvk_fsr4.h) — FSR 4.1.2 schedule, shader loader, and Vulkan backend (`412_i8_2` Navi2, `412_lite_i8` Lite, `412_i8` RDNA3, `412_fp8` RDNA4)
- [usvk_upscaler.h](include/usvk_upscaler.h) — `UsVkUpscalerContext` owning all 6 scalers + `AUTO`
- [usvk_framegen.h](include/usvk_framegen.h) — frame generation (FSR 3.1.6, FSR 4 ML, DLSS, XeSS) + swapchain pacing policy
- [usvk_neural_render.h](include/usvk_neural_render.h) — Card-agnostic DLSS 5 Neural Rendering (`Wave32 Software MMA`, `CoopMat FP16`, `CoopMat FP8`)

## Rust

The [`rust`](rust/README.md) directory has a `usvk` crate built on [`ash`](https://crates.io/crates/ash).

## Supported Scalers

| Scaler Key | Technology | Execution Notes |
| --- | --- | --- |
| `auto` | Automatic | Selects best verified scaler/variant for the active Vulkan device and installed assets. |
| `fsr4` | AMD FSR 4.1.2 | External runtime SPIR-V models (`412_i8_2`, `412_lite_i8`, `412_i8`, `412_fp8`) converted from AMD's driver. |
| `fsr3` | AMD FSR 3.1.6 | Self-contained embedded SPIR-V from FidelityFX SDK (`upstream/ffx-2.3.0`), the same version SDK 2.4.0 ships. |
| `xess` | Intel XeSS 2.0.2 | Recovered DP4a U-Net (`xess/xess-quality-1.xessvk`) at every preset and resolution, including one that changes every frame. Without the file, an embedded spatial fallback. XeSS SDK 3.0.2 still ships upscaler 2.0.2. |
| `dlss` | NVIDIA DLSS 4 (model K) and 4.5 (models L and M) | The real networks, on any Vulkan 1.2 GPU with FP16 and 16-bit storage. Need `dlss4_models/k`, `l` or `m`, converted from your own `nvngx_dlss.dll`. M looks best for its cost and L is the slowest. Without them FSR 4, XeSS or FSR 3 stands in; `swin_dfn` is a spatial approximation, not DLSS. |
| `asr` | Arm ASR 25.06 | Embedded temporal scaler, based on FSR 2. |
| `sgsr2` | Qualcomm SGSR 2 | Embedded 2-pass temporal compute pipeline. |
| `fsr1` | AMD FSR 1 | Embedded spatial scaler (EASU and RCAS). |
| `sgsr1` | Qualcomm SGSR 1 | Embedded single-pass spatial scaler with edge direction. |
| `nis` | NVIDIA Image Scaling v1.0.3 | Embedded single-pass spatial directional scaler/sharpener. |

## Frame Generation

`UsVkFrameGenCreateInfo::backend` picks the method. It does not have to match the scaler.

| Backend | Generated frames per real one | Needs |
| --- | --- | --- |
| FSR 3.1.6 | 1 to 5 | Nothing extra |
| FSR 4 ML | 1 to 5 | FP8 cooperative matrices, and `fsr4_mlfg_shaders/`, converted from AMD's DLL |
| DLSS (Lite) | 1 to 5 | `dlssg_models/lite`, converted from your own `nvngx_dlssg.dll` |
| XeSS 1.3 | 1 to 5 | `xefg_models/`, converted from your own `libxess_fg.dll` with [`tools/xefg`](tools/xefg/README.md). Any card with INT8 dot products |

## DLSS on Any Card

DLSS 4 and 4.5, DLSS frame generation and DLSS 5 use NVIDIA's networks but none of its hardware features. Tested on RDNA4, RDNA3 and Vega (Renoir). The reason a card cannot run one is in the `reason` text of its availability check.

| DLSS 5 tier | Cards |
| --- | --- |
| `coopmat_fp8` | RDNA4 |
| `coopmat_fp16` | RDNA3 |
| `wave32_sw` | Any card with FP16, 32- or 64-lane subgroups and 32 KB of compute shared memory. NVIDIA and Intel cards use this one, as the other two rely on AMD's matrix layout. Older Intel GPUs and drivers get the same shaders with fewer registers (`generic_lowreg`), chosen by `needsSmallShaders` |

DLSS 4 and 4.5 weights are unpacked by the DLL while it runs, and DLSS frame generation weights need one capture of it running. The library has no tool for either yet. DLSS 5 weights come from `nvngx_dlssnr.dll`. None of these files may be redistributed.

## Build & Verify

```bash
cmake -S . -B build -DCMAKE_C_STANDARD=11 -DCMAKE_C_EXTENSIONS=OFF
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/usvk_capability_probe
# Picture quality on a real GPU, with validation. ASSETS holds the optional files.
./build/usvk_upscale_quality xess ASSETS --device NAME --render 640x360 --output 1280x720
./build/usvk_framegen_quality dlss ASSETS --device NAME --generated 3
```
