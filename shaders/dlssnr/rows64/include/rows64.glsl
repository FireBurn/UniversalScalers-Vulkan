// Matrices of 64 x 16 and 16 x 16 binary16 values for one subgroup of 64 invocations.
// SPDX-License-Identifier: MIT
//
// An invocation holds the row of the 64-row matrices that has its own number, so a layer
// fills them straight from its own values: invocation = row = token. The driver decides
// that order. nr_gpu_arch.hpp offers these shaders only where it is known.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#include "e4m3_emul.glsl"

// Subgroups in a workgroup. Mesa's driver has room in shared memory for the matrices of two.
#ifndef SUBGROUPS
#define SUBGROUPS 1
#endif
layout(local_size_x = 64 * SUBGROUPS) in;

// B is a buffer or shared array: element (k, n) at offset + n * stride + k for BY_COLUMN,
// at offset + k * stride + n for BY_ROW. The network's weights, [n][k] in tiles of 16 x 16,
// are BY_COLUMN with a stride of 16.
#ifndef EMULATE_MATRICES
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#define ROWS coopmat<float16_t, gl_ScopeSubgroup, 64, 16, gl_MatrixUseA>
#define SUMS coopmat<float16_t, gl_ScopeSubgroup, 64, 16, gl_MatrixUseAccumulator>
#define ZERO SUMS(0.0hf)
#define BY_ROW gl_CooperativeMatrixLayoutRowMajor
#define BY_COLUMN gl_CooperativeMatrixLayoutColumnMajor
#define MUL(sum, a, from, offset, stride, order) { \
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b_; \
    coopMatLoad(b_, from, offset, stride, order); \
    sum = coopMatMulAdd(a, b_, sum); }
#else
// The same in plain code, to test on cards without such matrices. Slow.
#define ROWS float16_t[16]
#define SUMS float16_t[16]
#define ZERO float16_t[16](0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, \
    0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf)
#define BY_ROW 0
#define BY_COLUMN 1
#define MUL(sum, a, from, offset, stride, order) { \
    const uint o_ = (offset), s_ = (stride); \
    for (uint n_ = 0u; n_ < 16u; ++n_) \
        for (uint k_ = 0u; k_ < 16u; ++k_) \
            sum[n_] += a[k_] * from[order == BY_ROW ? o_ + k_ * s_ + n_ : o_ + n_ * s_ + k_]; }
#endif

#define CLEAR(sums, count) for (uint z_ = 0u; z_ < count; ++z_) sums[z_] = ZERO;

// The compiler moves the loads of an unrolled loop to its front, and runs out of registers.
#define LOOP [[dont_unroll]]

f16vec2 quant(f16vec2 v) { return nr_e4m3_round_pair(v); }

f16vec2 activation(f16vec2 x)
{
    const f16vec2 t = clamp(x, f16vec2(-4.0hf), f16vec2(4.0hf));
    const f16vec2 u = fma(f16vec2(-0.055908203125hf), abs(t), f16vec2(0.447265625hf));
    return x * fma(t, u, f16vec2(0.89453125hf));
}

// Shared memory is too small for the widest layers' values as binary16; e4m3 has all of
// their precision. Only for values that are quantised already.
uint packE4m3(f16vec4 v)
{
    const u16vec4 h = float16BitsToUint16(v);
    const u16vec4 size = h & u16vec4(0x7fffus);
    const u16vec4 small = u16vec4(abs(v) * 512.0hf);
    const uvec4 c = uvec4(mix((size >> 7us) - u16vec4(64us), small, lessThan(size, u16vec4(0x2400us)))
        | ((h >> 8us) & u16vec4(0x80us)));
    return c.x | c.y << 8 | c.z << 16 | c.w << 24;
}
f16vec4 unpackE4m3(uint p)
{
    const u16vec4 c = u16vec4(uvec4(p, p >> 8, p >> 16, p >> 24) & 0xffu);
    const u16vec4 size = c & u16vec4(0x7fus);
    const f16vec4 v = mix(uint16BitsToFloat16((size + u16vec4(64us)) << 7us),
        f16vec4(size) * (1.0hf / 512.0hf), lessThan(size, u16vec4(8us)));
    return uint16BitsToFloat16(float16BitsToUint16(v) | ((c & u16vec4(0x80us)) << 8us));
}
