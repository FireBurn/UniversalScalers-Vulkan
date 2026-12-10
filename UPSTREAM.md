# Upstream Provenance

## AMD FidelityFX SDK (`upstream/ffx-2.3.0`)
- Used for native Vulkan FSR 3.1.6 Super Resolution and FSR 3.1.6 Optical Flow + Frame Generation.
- Precompiled SPIR-V header bundles reside under `generated/ffx-2.3.0/` with SHA-256 verification manifests (`verify_sha256.cmake` and `validate_spirv_manifest.cmake`).

## AMD FSR 4.1.2 (`tools/extract_fsr412_vk.py`)
- Runtime SPIR-V models (`412_i8_2` Navi2 INT8, `412_lite_i8` 12-pass Lite INT8, `412_i8` RDNA3 INT8/WMMA, `412_fp8` RDNA4 FP8 WMMA) are extracted locally from user-supplied driver/SDK binaries and never committed to git.

## NVIDIA DLSS 5 Neural Rendering (`src/dlssnr/`, `shaders/dlssnr/`)
- Based on MIT-licensed `DLSSNR-AMD` (Copyright (c) 2026 mochizuki0323), extended with card-agnostic Wave32 Software MMA, FP16 Cooperative Matrix, and FP8 Cooperative Matrix compute tiers.

## Qualcomm SGSR 2 & NVIDIA Image Scaling (`src/usvk_sgsr2.c`, `src/usvk_nis.c`)
- MIT / BSD-3-Clause self-contained SPIR-V compute implementations bundled directly in `src/shaders/`.
