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
| `fsr4` | AMD FSR 4.1.2 | External runtime SPIR-V models (`412_i8_2`, `412_lite_i8`, `412_i8`, `412_fp8`) from AMD's public SDK 2.4.0. `usvk-setup` downloads and converts them. |
| `fsr3` | AMD FSR 3.1.6 | Self-contained embedded SPIR-V from FidelityFX SDK (`upstream/ffx-2.3.0`), the same version SDK 2.4.0 ships. |
| `xess` | Intel XeSS 2.0.2 | Recovered DP4a U-Net (`xess/xess-quality-1.xessvk`) at every preset and resolution, including one that changes every frame. `usvk-setup` downloads and converts it. Without the file, an embedded spatial fallback. XeSS SDK 3.0.2 still ships upscaler 2.0.2. |
| `dlss` | NVIDIA DLSS 4 (model K) and 4.5 (models L and M) | The real networks, on any Vulkan 1.2 GPU with FP16 and 16-bit storage. Need `dlss4_models/k`, `l` or `m`, which `usvk-setup` downloads and converts. M looks best for its cost and L is the slowest. Without them FSR 4, XeSS or FSR 3 stands in; `swin_dfn` is a spatial approximation, not DLSS. |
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
| FSR 4 ML | 1 to 5 | FP8 cooperative matrices, and `fsr4_mlfg_shaders/`, which `usvk-setup` downloads and converts |
| DLSS (Lite) | 1 to 5 | `dlssg_models/lite`, which `usvk-setup` downloads and converts |
| XeSS 1.3 | 1 to 5 | `xefg_models/`, which `usvk-setup` downloads and converts. Any card with INT8 dot products |

## DLSS on Any Card

DLSS 4 and 4.5, DLSS frame generation and DLSS 5 use NVIDIA's networks but none of its hardware features. Tested on RDNA4, RDNA3 and Vega (Renoir). The reason a card cannot run one is in the `reason` text of its availability check.

| DLSS 5 tier | Cards |
| --- | --- |
| `coopmat_fp8` | RDNA4 |
| `coopmat_fp16` | RDNA3 |
| `wave32_sw` | Any card with FP16, 32- or 64-lane subgroups and 32 KB of compute shared memory. NVIDIA and Intel cards use this one, as the other two rely on AMD's matrix layout. Older Intel GPUs and drivers get the same shaders with fewer registers (`generic_lowreg`), chosen by `needsSmallShaders` |

DLSS 5 is fetched too. NVIDIA does not offer `nvngx_dlssnr.dll` for download, so it comes from a copy that players keep, and is only used if its checksum is that of the file NVIDIA signed.

## Files the Vendors Do Not Let Us Ship

`usvk-setup` downloads the vendors' own DLLs from their GitHub repositories, checks them, and converts the parts this library needs. It is a native program with no dependencies except [glslang](https://github.com/KhronosGroup/glslang) for DLSS 4 and its frame generation, looked for beside it and in `PATH`. Everything takes about 15 seconds on a fast connection. The results hold the vendors' code and data: do not redistribute them.

A game does the same in the background with [`usvk_setup.h`](include/usvk_setup.h).

```text
usvk-setup                        show what is there and which games use it
usvk-setup fetch [SET...]         download and convert: fsr4 fsr4_mlfg xess xefg dlss dlssg
usvk-setup import FILE...         convert a DLL that you already have
usvk-setup install-library FILE   use this build of the library in every game that has an older one
usvk-setup remove-library         let games use their own again
usvk-setup clean                  remove what no game needs
```

Games share one folder, `~/.local/share/universal-scalers` or `%LOCALAPPDATA%\UniversalScalers`, or the one in `USVK_DATA_DIR`. Each set has a version, so two games with different versions of this library can use it side by side. Fetching also removes versions that a newer one replaces and nothing has open, those no game has used for 90 days, and what interrupted runs left.

## Replacing the Library Inside a Game

A game contains this library, but its functions go through a table, as in SDL, so that a newer build can take over without touching the game:

```bash
cmake --build build
build/usvk-setup install-library build/libuniversal_scalers.so
```

From its next start, every game with an older version uses that one. `USVK_LIBRARY=/path/to/libuniversal_scalers.so` picks one for a single run and `USVK_LIBRARY=builtin` the game's own. `usvkGetLibraryDescription()` says which it is.

This needs the same `USVK_ABI_VERSION`. See its comment in [`usvk_catalog.h`](include/usvk_catalog.h) before changing a public structure or function: `usvk_setup_test` and `usvk_public_functions_listed` fail if a change would break older games.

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
