// The matrices of layer_matrix.comp and layer45_matrix.comp: binary16, of
// MATRIX_ROWS x 16 and 16 x 16. They only ever pass through memory, as every
// driver keeps their elements in an order of its own.
// SPDX-License-Identifier: MIT
//
// 16 rows: subgroups of 32 (AMD, NVIDIA). 64 rows: subgroups of 64 (Adreno).
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require

#ifndef MATRIX_ROWS
#define MATRIX_ROWS 16
#endif
const uint HEIGHT = MATRIX_ROWS;
const uint HALVES = HEIGHT == 16u ? 2u : 1u; // invocations that share a row
const bool TALL = HEIGHT == 64u;

layout(local_size_x = 64 * HALVES) in;

// Adreno has 192 words of registers an invocation, too few for a layer's tokens and sums
// together. With 64 rows the tokens stay in shared memory, and the loops over them stay
// loops, as drivers move the loads of unrolled ones to the front.
#if MATRIX_ROWS == 64
#define INNER_LOOP [[dont_unroll]]
#define HOLD(k) coopMatLoad(a[0], tokens, (k) * 8u, C2, ROWS);
#else
#define INNER_LOOP [[unroll]]
#define HOLD(k)
#endif

void subgroupSync()
{
    subgroupMemoryBarrierShared();
    subgroupBarrier();
}

float wholeRow(float v) { return HALVES == 2u ? v + subgroupShuffleXor(v, 16u) : v; }

#ifndef EMULATE_MATRICES
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#define OPERAND_A coopmat<float16_t, gl_ScopeSubgroup, MATRIX_ROWS, 16, gl_MatrixUseA>
#define OPERAND_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define SUM coopmat<float16_t, gl_ScopeSubgroup, MATRIX_ROWS, 16, gl_MatrixUseAccumulator>
#define ZERO SUM(0.0hf)
const int ROWS = gl_CooperativeMatrixLayoutRowMajor;
const int COLUMNS = gl_CooperativeMatrixLayoutColumnMajor;
#else
// The same in plain code, to test 64 rows on cards without such matrices. Slow.
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_EXT_shader_subgroup_extended_types_float16 : require
struct TallMatrix { f16vec2 v[8]; };
struct SmallMatrix { f16vec2 v[8]; };
#define OPERAND_A TallMatrix
#define OPERAND_B SmallMatrix
#define SUM TallMatrix
#define ZERO TallMatrix(f16vec2[8](f16vec2(0.0hf), f16vec2(0.0hf), f16vec2(0.0hf), f16vec2(0.0hf), \
    f16vec2(0.0hf), f16vec2(0.0hf), f16vec2(0.0hf), f16vec2(0.0hf)))
const int ROWS = 0;
const int COLUMNS = 1;
uint rowOf(TallMatrix m) { return gl_SubgroupInvocationID; }
uint rowOf(SmallMatrix m) { return gl_SubgroupInvocationID & 15u; }
#define coopMatLoad(m, from, offset, stride, order) { \
    const uint r_ = rowOf(m), o_ = (offset), s_ = (stride); \
    [[unroll]] for (uint n_ = 0u; n_ < 8u; ++n_) { \
        if (order == ROWS) (m).v[n_] = from[o_ + r_ * s_ + n_]; \
        else (m).v[n_] = f16vec2(from[o_ + 2u * n_ * s_ + r_ / 2u][r_ & 1u], \
            from[o_ + (2u * n_ + 1u) * s_ + r_ / 2u][r_ & 1u]); } }
#define coopMatStore(m, to, offset, stride, order) { \
    const TallMatrix m_ = (m); \
    const uint r_ = rowOf(m_), o_ = (offset), s_ = (stride); \
    [[unroll]] for (uint n_ = 0u; n_ < 8u; ++n_) { \
        if (order == ROWS) to[o_ + r_ * s_ + n_] = m_.v[n_]; \
        else { to[o_ + 2u * n_ * s_ + r_ / 2u][r_ & 1u] = m_.v[n_].x; \
            to[o_ + (2u * n_ + 1u) * s_ + r_ / 2u][r_ & 1u] = m_.v[n_].y; } } }
TallMatrix coopMatMulAdd(TallMatrix a, SmallMatrix b, TallMatrix sum)
{
    [[unroll]] for (uint n = 0u; n < 8u; ++n) {
        [[unroll]] for (uint k = 0u; k < 16u; ++k)
            sum.v[n] += a.v[k / 2u][k & 1u] * subgroupBroadcast(b.v[n], k);
    }
    return sum;
}
#endif
