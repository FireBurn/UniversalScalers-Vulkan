//============================================================================================================
//
//                  Copyright (c) 2025, Qualcomm Innovation Center, Inc. All rights reserved.
//                              SPDX-License-Identifier: BSD-3-Clause
//
//============================================================================================================
//
// Snapdragon GSR 1 with edge direction, as a compute shader. The filter follows
// sgsr1_shader_mobile_edge_direction.frag; texel loads replace the gathers.

#include "spatial_common.hlsli"

static const float kEdgeThreshold = 8.0 / 255.0;

float fastLanczos2(float x)
{
    float wA = x - 4.0;
    const float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}

float2 weightY(float dx, float dy, float c, float3 data)
{
    const float edgeDistance = dx * data.z + dy * data.y;
    const float x = dx * dx + dy * dy + edgeDistance * edgeDistance * (saturate(c * c * data.x) * 0.7 - 1.0);
    const float w = fastLanczos2(x);
    return float2(w, w * c);
}

float2 edgeDirection(float4 left, float4 right)
{
    const float rxLz = right.x - left.z;
    const float rwLy = right.w - left.y;
    const float2 delta = float2(rxLz + rwLy, rxLz - rwLy);
    return delta * rsqrt(delta.x * delta.x + 3.075740e-05 + delta.y * delta.y);
}

float luma(int2 position)
{
    return loadPerceptual(position).g;
}

[numthreads(8, 8, 1)]
void main(uint2 position : SV_DispatchThreadID)
{
    if (any(position >= constants.outputSize))
        return;

    const float2 source = (float2(position) + 0.5) * float2(constants.inputSize) / float2(constants.outputSize);

    const float2 corner = floor(source - 0.5);
    const float2 part = source - 0.5 - corner;
    const int2 c = int2(corner);
    float3 colour = lerp(
        lerp(loadPerceptual(c), loadPerceptual(c + int2(1, 0)), part.x),
        lerp(loadPerceptual(c + int2(0, 1)), loadPerceptual(c + int2(1, 1)), part.x), part.y);

    const float2 imageCoord = source + float2(-0.5, 0.5);
    const float2 imagePixel = floor(imageCoord);
    const float2 pl = imageCoord - imagePixel;
    const int2 b = int2(imagePixel);
    float4 left = float4(luma(b + int2(-1, 0)), luma(b), luma(b + int2(0, -1)), luma(b + int2(-1, -1)));

    const float edgeVote = abs(left.z - left.y) + abs(colour.g - left.y) + abs(colour.g - left.z);
    if (edgeVote > kEdgeThreshold)
    {
        float4 right = float4(luma(b + int2(1, 0)), luma(b + int2(2, 0)), luma(b + int2(2, -1)), luma(b + int2(1, -1)));
        float4 upDown = float4(luma(b + int2(0, -2)), luma(b + int2(1, -2)), luma(b + int2(1, 1)), luma(b + int2(0, 1)));

        const float mean = (left.y + left.z + right.x + right.w) * 0.25;
        left -= mean;
        right -= mean;
        upDown -= mean;
        const float centre = colour.g - mean;

        const float sum = dot(abs(left), 1.0) + dot(abs(right), 1.0) + dot(abs(upDown), 1.0);
        const float sumMean = 1.014185e+01 / max(sum, 1e-6);
        const float3 data = float3(sumMean * sumMean, edgeDirection(left, right));

        float2 total = weightY(pl.x, pl.y + 1.0, upDown.x, data);
        total += weightY(pl.x - 1.0, pl.y + 1.0, upDown.y, data);
        total += weightY(pl.x - 1.0, pl.y - 2.0, upDown.z, data);
        total += weightY(pl.x, pl.y - 2.0, upDown.w, data);
        total += weightY(pl.x + 1.0, pl.y - 1.0, left.x, data);
        total += weightY(pl.x, pl.y - 1.0, left.y, data);
        total += weightY(pl.x, pl.y, left.z, data);
        total += weightY(pl.x + 1.0, pl.y, left.w, data);
        total += weightY(pl.x - 1.0, pl.y - 1.0, right.x, data);
        total += weightY(pl.x - 2.0, pl.y - 1.0, right.y, data);
        total += weightY(pl.x - 2.0, pl.y, right.z, data);
        total += weightY(pl.x - 1.0, pl.y, right.w, data);

        const float finalY = total.y / total.x;
        const float maxY = max(max(left.y, left.z), max(right.x, right.w));
        const float minY = min(min(left.y, left.z), min(right.x, right.w));
        // Full sharpness is the value Qualcomm ships.
        const float edgeSharpness = 1.0 + constants.sharpness;
        float delta = clamp(edgeSharpness * finalY, minY, maxY) - centre;
        delta = clamp(delta, -23.0 / 255.0, 23.0 / 255.0);
        colour = saturate(colour + delta);
    }

    outputTexture[position] = float4(fromPerceptual(colour), 1.0);
}
