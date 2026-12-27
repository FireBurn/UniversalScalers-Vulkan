// Copyright (c) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// FSR 1 upscaling pass, around AMD's MIT-licensed ffx_fsr1.h.

#include "spatial_common.hlsli"

#define FFX_GPU 1
#define FFX_HLSL 1
#include "ffx_core.h"

// Stands in for the three gathers, in the same texel order.
#define EASU_GATHER(channel) \
    const int2 base = int2(floor(p * float2(constants.inputSize) - 0.5 + 1.0 / 64.0)); \
    return float4(loadPerceptual(base + int2(0, 1)).channel, loadPerceptual(base + int2(1, 1)).channel, \
                  loadPerceptual(base + int2(1, 0)).channel, loadPerceptual(base).channel)

#define FFX_FSR_EASU_FLOAT 1
FfxFloat32x4 FsrEasuRF(FfxFloat32x2 p) { EASU_GATHER(r); }
FfxFloat32x4 FsrEasuGF(FfxFloat32x2 p) { EASU_GATHER(g); }
FfxFloat32x4 FsrEasuBF(FfxFloat32x2 p) { EASU_GATHER(b); }
#include "ffx_fsr1.h"

[numthreads(8, 8, 1)]
void main(uint2 position : SV_DispatchThreadID)
{
    if (any(position >= constants.outputSize))
        return;
    FfxUInt32x4 con0, con1, con2, con3;
    ffxFsrPopulateEasuConstants(con0, con1, con2, con3,
        constants.inputSize.x, constants.inputSize.y, constants.inputSize.x, constants.inputSize.y,
        constants.outputSize.x, constants.outputSize.y);
    float3 colour;
    ffxFsrEasuFloat(colour, position, con0, con1, con2, con3);
    outputTexture[position] = float4(constants.lastPass != 0 ? fromPerceptual(colour) : colour, 1.0);
}
