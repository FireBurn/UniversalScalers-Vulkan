# Licences and notices

`LICENSE.txt` covers this project's own code, headers, examples, tests and documentation. Code from other projects is
listed below. `UPSTREAM.md` says which version each part is and what was changed.

The source tree holds no vendor's DLLs, weights or converted models. The library (`src/setup/`) downloads those to
the user's computer and converts them there, and the results must not be redistributed.

## AMD FidelityFX SDK 2.3.0 — MIT

`upstream/ffx-2.3.0/` is used for FSR 3 upscaling, optical flow and frame generation. The copyright and MIT notices are
in each file: keep them.

## Qualcomm Snapdragon Game Super Resolution 1 and 2 (SGSR) — BSD-3-Clause

The SGSR 1 shader (`shaders/spatial/sgsr1.hlsl`) follows Qualcomm's SGSR 1, Copyright (c) 2025,
Qualcomm Innovation Center, Inc., under the same terms as SGSR 2 below.

The SGSR 2 compute implementation (`shaders/sgsr2/`, `src/internal/usvk_sgsr2.h`,
`src/usvk_sgsr2.c`) derives from Qualcomm Innovation Center, Inc.'s SGSR 2:

Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.

## Arm Accuracy Super Resolution 25.06 — MIT

`upstream/arm-asr-25.06/` is Arm's code, itself based on AMD FSR 2. The licence and copyright notices are in
`upstream/arm-asr-25.06/LICENSE-MIT.txt`. `src/usvk_asr.cpp` follows its host code.

## AMD FidelityFX Super Resolution 1 — MIT

`shaders/spatial/fsr1_*.hlsl` use `ffx_fsr1.h` from the FidelityFX SDK in `upstream/ffx-2.3.0/`.

## NVIDIA Image Scaling SDK v1.0.3 (NIS) — MIT

The NIS compute implementation (`shaders/nis/`, `src/internal/usvk_nis.h`,
`src/usvk_nis.c`) derives from NVIDIA Image Scaling SDK v1.0.3:

Copyright(c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: MIT

## DLSS 5 Neural Rendering Compute Adaptation (`DLSSNR-AMD`) — MIT

The card-agnostic DLSS 5 Neural Rendering compute shaders (`shaders/dlssnr/`),
runtime/graph core (`src/dlssnr/`), and model converter
(`src/setup/dlss5.cpp`) adapt work from `mochizuki0323/DLSSNR-AMD`
(`https://gitlab.com/mochizuki0323/DLSSNR-AMD`, commit
`abefa733b86ade1a494f1a1d333a01c81adf4720`):

Copyright (c) 2026 mochizuki0323
SPDX-License-Identifier: MIT

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Note: All adapted DLSS 5 Neural Rendering code originates exclusively from the
MIT-licensed `mochizuki0323/DLSSNR-AMD` repository and clean-room Wave32
software-MMA / bridge additions. No proprietary NVIDIA DLLs or `.bin` weights
are redistributed in this repository; the library extracts the weights on the
user's machine from `nvngx_dlssnr.dll`, which it downloads from a third party.

## Zstandard 1.6.0 (`upstream/zstd-1.6.0/`) — BSD-3-Clause

Only the decompressor. Built into the library, with which `upstream/zstd-1.6.0/LICENSE` has to go.

## glslang 16.7.0 (`upstream/glslang-16.7.0/`) — BSD-3-Clause and others

Built into the library, with which `upstream/glslang-16.7.0/LICENSE.txt` has to go.
