# Where each part comes from

## AMD FidelityFX SDK (`upstream/ffx-2.3.0`)
- Used for native Vulkan FSR 3.1.6 Super Resolution and FSR 3.1.6 Optical Flow + Frame Generation.
- Compared with SDK 2.4.0 on 2026-12-26: same upscaler; its frame generation separates two rectangles that are always equal here, and shrinks the optical flow motion fields to the eighth-size grid they use and clears them with a separate command. Our setup pass already clears that grid at any render size above an eighth of the display.
- Compiled with `tools/generate_fsr3_*.sh` to `src/shaders/fsr3_upscaler_spv.h` and `src/shaders/fsr3_framegen_spv.h`.

## AMD FSR 4.1.2 (`src/setup/fsr4.cpp`)
- Runtime SPIR-V models (`412_i8_2` Navi2 INT8, `412_lite_i8` 12-pass Lite INT8, `412_i8` RDNA3 INT8/WMMA, `412_fp8` RDNA4 FP8 WMMA) are converted locally from the DLL in SDK 2.4.0 or the driver, and never committed.

## AMD FSR 1 and Qualcomm SGSR 1 (`src/usvk_spatial.cpp`, `shaders/spatial/`)
- FSR 1 uses `ffx_fsr1.h` from the FidelityFX SDK above. SGSR 1 follows the edge-direction shader in `snapdragon-gsr`. Both read texels directly instead of gathering.

## NVIDIA DLSS 4 and Frame Generation (`src/usvk_dlss4.cpp`, `src/usvk_dlss45.cpp`, `src/usvk_dlssg.cpp`)
- Host code and the network shaders in `shaders/dlss4/` and `shaders/dlssg/` are ours. Weights and the image shaders are converted locally from `nvngx_dlss.dll` and `nvngx_dlssg.dll` of DLSS 310.9.16 by `src/setup/dlss.cpp` and `src/setup/ptx.cpp`, and never committed.

## NVIDIA DLSS 5 Neural Rendering (`src/dlssnr/`, `shaders/dlssnr/`)
- Based on MIT-licensed `DLSSNR-AMD` 0.1.2 (Copyright (c) 2026 mochizuki0323), extended with card-agnostic Wave32 Software MMA, FP16 Cooperative Matrix, and FP8 Cooperative Matrix compute tiers.

## Intel XeSS (`src/usvk_xess_recovered.cpp`)
- DP4a U-Net from `libxess.dll` 2.0.2.68, the version in XeSS SDK 3.0.2. Converted locally by `src/setup/xess.cpp`, and never committed.
- Frame generation (`src/usvk_xefg.cpp`): host code is ours. Shaders and weights are converted locally from `libxess_fg.dll` in SDK 3.0.2 by the same file or `tools/xefg`, and never committed.

## Arm ASR (`upstream/arm-asr-25.06`, `shaders/asr/`, `src/usvk_asr.cpp`)
- Arm Accuracy Super Resolution 25.06, MIT. Built with 32-bit maths, so it needs no optional GPU features.
- One change, in `ffxm_fsr2_callbacks_glsl.h`: Arm's GLSL reads each quad of texels upside down (its HLSL does not) and assumes every texture is exactly the render size. Fixing it gained 3 to 4 dB.

## Qualcomm SGSR 2 & NVIDIA Image Scaling (`src/usvk_sgsr2.c`, `src/usvk_nis.c`)
- MIT / BSD-3-Clause self-contained SPIR-V compute implementations bundled directly in `src/shaders/`.
- NIS 1.0.3 matches NVIDIA's shader, tables and settings.
- SGSR 2 follows `SnapdragonGameStudios/snapdragon-gsr` commit `d926f07` (2-pass compute), with two changes noted in `shaders/sgsr2/sgsr2_upscale.comp`: the overshoot margin shrinks where few samples land, and the kernel width has an upper limit.

## Shader converter (`upstream/dxil-spirv`, `src/setup/dxil.cpp`)
- The library part of `HansKristian-Work/dxil-spirv` commit `7ce4a2d2aa`, with `doitsujin/dxbc-spirv` `ffb2ce3d07`. One change: calls whose arguments create several ids create them in separate statements, as GCC and Clang evaluate arguments in different orders and the shaders must be the same from both. MIT and BSD; see `LICENSES.txt` there, which has to go with the game.
- `CMakeLists.txt` and `usvk_dxil_names.h` there are ours. The latter renames its functions, as a game may hold another copy.

## Zstandard (`upstream/zstd-1.6.0`)
- `common/`, `decompress/` and the two headers of release 1.6.0. One line is added in `common/zstd_common.c` for `usvk_zstd_names.h`, which renames its functions. BSD-3-Clause. XeSS keeps its shaders compressed with it.

## glslang (`upstream/glslang-16.7.0`, `src/setup/glsl.cpp`)
- The GLSL to SPIR-V part of release 16.7.0 (Vulkan SDK 1.4.370.0), unmodified: no HLSL, SPIR-V tools or C interface. BSD-3-Clause and others; see `LICENSE.txt` there, which has to go with the game.
- `CMakeLists.txt` and `usvk_glslang_names.h` there are ours, and `glslang/build_info.h` is made from the release's template. It is used for DLSS's image shaders and frame generation.
