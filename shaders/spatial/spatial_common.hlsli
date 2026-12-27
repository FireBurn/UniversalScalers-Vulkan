// Copyright (c) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Both scalers expect display-ready colour from 0 to 1. Linear HDR is squeezed
// into that range first and opened up again after the last pass.

struct Constants
{
    uint2 inputSize;
    uint2 outputSize;
    float sharpness;
    float preExposure;
    uint hdr;
    uint lastPass;
};
[[vk::push_constant]] Constants constants;

[[vk::binding(0), vk::combinedImageSampler]] Texture2D<float4> inputTexture;
[[vk::binding(0), vk::combinedImageSampler]] SamplerState inputSampler;
[[vk::binding(1), vk::image_format("rgba16f")]] RWTexture2D<float4> outputTexture;

float3 toPerceptual(float3 colour)
{
    if (constants.hdr == 0)
        return saturate(colour);
    colour = max(colour, 0.0) / constants.preExposure;
    return sqrt(colour / (1.0 + max(colour.r, max(colour.g, colour.b))));
}

float3 fromPerceptual(float3 colour)
{
    if (constants.hdr == 0)
        return colour;
    colour = saturate(colour);
    colour *= colour;
    // Half float stops at 65504, and so does the largest input this can return.
    const float room = max(1.0 - max(colour.r, max(colour.g, colour.b)), 1.0 / 65504.0);
    return min(colour / room * constants.preExposure, 65504.0);
}

float3 loadPerceptual(int2 position)
{
    position = clamp(position, int2(0, 0), int2(constants.inputSize) - 1);
    return toPerceptual(inputTexture.Load(int3(position, 0)).rgb);
}
