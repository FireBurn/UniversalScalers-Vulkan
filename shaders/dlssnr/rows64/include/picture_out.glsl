// The network's answer to the picture, as at the end of fp16/fswin_t.comp, which explains it.
// SPDX-License-Identifier: MIT
#ifdef NR_TEMPORAL_HISTORY
layout(set = 0, binding = 5, std430) readonly buffer NrTemporal { vec4 nr_temporal[3]; };
layout(set = 0, binding = 6) uniform writeonly image2D nr_out0;
#ifdef NR_HIST_F16
layout(set = 0, binding = 7, rgba16f) uniform writeonly image2D nr_out1;
#else
layout(set = 0, binding = 7, rgba32f) uniform writeonly image2D nr_out1;
#endif
layout(set = 0, binding = 8) uniform sampler2D nr_src;
layout(set = 0, binding = 9) uniform sampler2D nr_motion;
layout(set = 0, binding = 10) uniform sampler2D nr_history;
#include "temporal_history.glsl"
#else
layout(set = 0, binding = 5) uniform writeonly image2D nr_out0;
layout(set = 0, binding = 7) uniform sampler2D nr_src;
#endif
#ifdef NR_STYLE_GRADE
#include "nr_style_grade.glsl"
#define PICTURE_WEIGHTS (pc.image_w_off & 0x0FFFFFFFu)
#else
#define PICTURE_WEIGHTS (pc.image_w_off & 0x3FFFFFFFu)
#endif

void writePicture(ivec2 pixel, vec4 net)
{
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, imageSize(nr_out0))))
        return;
    const vec2 uv = (vec2(pixel) + 0.5) / vec2(textureSize(nr_src, 0));
    const vec4 source = textureLod(nr_src, uv, 0.0);
    const vec3 base = source.rgb;
    vec3 rgb = clamp(base + net.rgb * 0.25, vec3(0.0), vec3(1.0));
#ifdef NR_TEMPORAL_HISTORY
    float w = 0.0;
    if (nr_temporal[0].x != 0.0) {
        const vec2 mv = textureLod(nr_motion, uv * nr_temporal[2].xy + nr_temporal[2].zw, 0.0).xy * nr_temporal[0].yz;
        const vec2 extent = nr_temporal[1].xy;
        const vec3 hist = nr_history_5tap(nr_history, (uv + mv) * extent, vec2(0.5), extent - 0.5, 1.0 / extent);
        w = clamp(1.0 / (1.0 + exp(-net.w)) * clamp(nr_temporal[0].w, 0.0, 1.0), 0.0, 1.0);
        rgb = mix(rgb, hist, w);
    }
    imageStore(nr_out1, pixel, vec4(rgb, w));
#endif
    rgb = clamp(fma(vec3(min(pc.image_intensity, 1.0)), rgb - base, base), vec3(0.0), vec3(1.0));
    if (pc.image_intensity > 1.0) {
        const float fl = 1.0 / 512.0, guard = 2.0;
        const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
        const float ratio = (dot(rgb, luma) + fl) / (dot(base, luma) + fl);
        const float amp = clamp(pow(max(ratio, 1e-6), pc.image_intensity), 1.0 / guard, guard);
        rgb = clamp(rgb * (amp / max(ratio, 1e-6)), vec3(0.0), vec3(1.0));
    }
#ifdef NR_STYLE_GRADE
    const uint style = (pc.image_w_off >> 28u) & 3u;
    if (style != 0u)
        rgb = nr_style_grade(style, base, rgb, pc.image_intensity);
#endif
    vec4 result = vec4(rgb, 1.0);
    if ((pc.image_w_off & 0x80000000u) != 0u) {
        if ((pc.image_w_off & 0x40000000u) != 0u) {
            const vec3 p = clamp(rgb, vec3(0.0), vec3(1.0)) * 255.0;
            result.rgb = (floor(p) + step(vec3(0.5), fract(p))) / 255.0;
        }
        result.a = source.a;
    }
    imageStore(nr_out0, pixel, result);
}
