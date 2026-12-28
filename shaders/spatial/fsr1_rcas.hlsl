// Copyright (c) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// FSR 1 sharpening pass, around AMD's MIT-licensed ffx_fsr1.h.

#include "spatial_common.hlsli"

#define FFX_GPU 1
#define FFX_HLSL 1
#include "ffx_core.h"

#define FSR_RCAS_F 1
FfxFloat32x4 FsrRcasLoadF(FfxInt32x2 p)
{
    return inputTexture.Load(int3(clamp(p, int2(0, 0), int2(constants.outputSize) - 1), 0));
}
void FsrRcasInputF(inout FfxFloat32 r, inout FfxFloat32 g, inout FfxFloat32 b) {}
#include "ffx_fsr1.h"

[numthreads(8, 8, 1)]
void main(uint2 position : SV_DispatchThreadID)
{
    if (any(position >= constants.outputSize))
        return;
    // AMD counts sharpness downwards, in stops: 0 is the most.
    // FsrRcasCon() in this SDK takes its result by value and so never sets it.
    const FfxUInt32x4 con = FfxUInt32x4(asuint(exp2(-2.0 * (1.0 - constants.sharpness))), 0, 0, 0);
    float3 colour;
    FsrRcasF(colour.r, colour.g, colour.b, position, con);
    outputTexture[position] = float4(fromPerceptual(colour), 1.0);
}
