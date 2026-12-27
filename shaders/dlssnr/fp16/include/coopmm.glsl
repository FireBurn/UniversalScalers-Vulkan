// MIT License - Copyright (c) 2026 mochizuki0323 (https://gitlab.com/mochizuki0323/DLSSNR-AMD)
// Adapted for UniversalScalers-Vulkan with card-agnostic Wave32 software MMA (NR_SOFT_MMA).
//
// The only file in this project that names a cooperative matrix or an element type.
//
// RDNA3 (gfx11, RX 7000) and Card-Agnostic Wave32 counterpart of fp8/include/coopmm.glsl.
// When NR_SOFT_MMA == 0 (RDNA3 / CoopMat FP16), 16x16x16 WMMA uses GL_KHR_cooperative_matrix.
// When NR_SOFT_MMA == 1 (any GPU with FP16 and 32- or 64-lane subgroups), 16x16x16 FP16->FP32 MMA
// runs via portable constant subgroupShuffleXor over the identical Wave32 accumulator layout.
#include "coherent_act.glsl"
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#ifndef NR_SOFT_MMA
#define NR_SOFT_MMA 0
#endif
#ifndef NR_LDS_BYTES
#if NR_SOFT_MMA && (NR_C == 256 || (NR_C == 128 && defined(NR_WIDE_UPS_PROJECT)))
#define NR_LDS_BYTES 1
#else
#define NR_LDS_BYTES 0
#endif
#endif

#if NR_SOFT_MMA
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#else
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#endif

#define NR_MMA_M 16
#define NR_MMA_N 16
#define NR_MMA_K 16

#define NR_E4M3 float16_t
#define NR_F16  float16_t
#if NR_LDS_BYTES
#define NR_LDS_T uint8_t
#else
#define NR_LDS_T NR_E4M3
#endif
#ifndef NR_ROUND_HALF_UP
#define NR_ROUND_HALF_UP 0
#endif

// Operands are FP16 whatever the network's type: an e4m3 value is an FP16 value.
#define NR_OPERAND NR_F16

#if NR_SOFT_MMA
#define NR_FRAG_A     f16vec2[8]
#define NR_FRAG_B     f16vec2[8]
// A GPU whose narrowest subgroup is 64 lanes runs each half as a wave of its own: lane numbers are
// taken modulo 32, and a value that is one per wave is not one per subgroup.
#define NR_LANE (gl_SubgroupInvocationID & 31u)
#define NR_WAVE_CONST(v) (gl_SubgroupSize > 32u ? (v) : subgroupBroadcastFirst(v))
#define NR_WAVE_SHUFFLE(v, l) subgroupShuffle((v), (gl_SubgroupInvocationID & ~31u) | (l))
// Operand component k as an lvalue: the software fragments pack two to a register.
#define NR_OPC(f, k) (f)[(k) / 2][(k) % 2]
#define NR_FRAG_ACC   float[8]
#define NR_FRAG_A16   f16vec2[8]
#define NR_FRAG_B16   f16vec2[8]
#define NR_FRAG_ACC16 float16_t[8]
#define NR_FRAG_E4M3  float16_t[8]

#define NR_ACC_ZERO     float[8](0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0)
#define NR_ACC16_ZERO   float16_t[8](NR_F16(0.0),NR_F16(0.0),NR_F16(0.0),NR_F16(0.0),NR_F16(0.0),NR_F16(0.0),NR_F16(0.0),NR_F16(0.0))
#define NR_FRAG_A_ZERO f16vec2[8](f16vec2(0.0hf),f16vec2(0.0hf),f16vec2(0.0hf),f16vec2(0.0hf),f16vec2(0.0hf),f16vec2(0.0hf),f16vec2(0.0hf),f16vec2(0.0hf))
#define NR_FRAG_B_ZERO  NR_FRAG_A_ZERO

float16_t[8] nr_narrow_acc(const float acc[8]) {
    float16_t r[8];
    for (int i = 0; i < 8; ++i) r[i] = float16_t(acc[i]);
    return r;
}
float16_t[8] nr_narrow_acc(const float16_t acc[8]) { return acc; }
float[8] nr_widen_acc(const float16_t acc[8]) {
    float r[8];
    for (int i = 0; i < 8; ++i) r[i] = float(acc[i]);
    return r;
}
float[8] nr_widen_acc(const float acc[8]) { return acc; }

#define NR_NARROW_ACC(acc) nr_narrow_acc(acc)
#define NR_WIDEN_ACC(acc)  nr_widen_acc(acc)
#define NR_WIDEN_A16(a)    (a)

// Every value the network keeps in shared memory is already on the e4m3 grid. NR_LDS_BYTES stores it as
// its code byte, which halves the 64 KB the widest layers need: many GPUs offer 48 KB, and some 32. Exact, and
// free of f16 subnormals, which a GPU may flush.
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
f16vec2 nr_e4m3_unpack(u16vec2 code) {
    const u16vec2 m = code & 0x7Fus;
    const f16vec2 v = mix(uint16BitsToFloat16((m << 7us) + 0x2000us), f16vec2(m) * 0.001953125hf, lessThan(m, u16vec2(8us)));
    return uint16BitsToFloat16(float16BitsToUint16(v) | ((code & 0x80us) << 8us));
}
uint8_t nr_e4m3_pack(float16_t v) {
    const uint16_t u = float16BitsToUint16(v), a = u & 0x7FFFus;
    const uint16_t m = a < 0x2400us ? uint16_t(uint16BitsToFloat16(a) * 512.0hf) : (a - 0x2000us) >> 7us;
    return uint8_t(m | ((u >> 8us) & 0x80us));
}
f16vec2 nr_get2(float16_t x, float16_t y) { return f16vec2(x, y); }
f16vec2 nr_get2(uint8_t x, uint8_t y) { return nr_e4m3_unpack(u16vec2(x, y)); }
float16_t nr_get1(float16_t x) { return x; }
float nr_get1(float x) { return x; }
void nr_put(out float16_t d, float16_t v) { d = v; }
void nr_put(out float d, float v) { d = v; }
void nr_put(out uint8_t d, float16_t v) { d = nr_e4m3_pack(v); }

#define NR_LOAD_A(frag, arr, off, stride) do { \
    const uint nr_r_ = NR_LANE & 15u; \
    const uint nr_base_ = uint(off) + nr_r_ * uint(stride); \
    for (uint nr_k_ = 0u; nr_k_ < 8u; ++nr_k_) (frag)[nr_k_] = nr_get2((arr)[nr_base_ + 2u * nr_k_], (arr)[nr_base_ + 2u * nr_k_ + 1u]); \
} while (false)

#define NR_LOAD_A_COL(frag, arr, off, stride) do { \
    const uint nr_r_ = NR_LANE & 15u; \
    const uint nr_base_ = uint(off) + nr_r_; \
    const uint nr_st_ = uint(stride); \
    for (uint nr_k_ = 0u; nr_k_ < 8u; ++nr_k_) (frag)[nr_k_] = nr_get2((arr)[nr_base_ + (2u * nr_k_) * nr_st_], (arr)[nr_base_ + (2u * nr_k_ + 1u) * nr_st_]); \
} while (false)

#define NR_LOAD_B(frag, arr, off, stride) do { \
    const uint nr_c_ = NR_LANE & 15u; \
    const uint nr_base_ = uint(off) + nr_c_ * uint(stride); \
    for (uint nr_k_ = 0u; nr_k_ < 8u; ++nr_k_) (frag)[nr_k_] = nr_get2((arr)[nr_base_ + 2u * nr_k_], (arr)[nr_base_ + 2u * nr_k_ + 1u]); \
} while (false)

#define NR_LOAD_B_ROW(frag, arr, off, stride) do { \
    const uint nr_c_ = NR_LANE & 15u; \
    const uint nr_base_ = uint(off) + nr_c_; \
    const uint nr_st_ = uint(stride); \
    for (uint nr_k_ = 0u; nr_k_ < 8u; ++nr_k_) (frag)[nr_k_] = nr_get2((arr)[nr_base_ + (2u * nr_k_) * nr_st_], (arr)[nr_base_ + (2u * nr_k_ + 1u) * nr_st_]); \
} while (false)

#define NR_LOAD_ACC(frag, arr, off, stride) do { \
    const uint nr_c_ = NR_LANE & 15u; \
    const uint nr_p_ = NR_LANE >> 4; \
    const uint nr_base_ = uint(off) + nr_c_; \
    const uint nr_st_ = uint(stride); \
    for (uint nr_i_ = 0u; nr_i_ < 8u; ++nr_i_) (frag)[nr_i_] = nr_get1((arr)[nr_base_ + (2u * nr_i_ + nr_p_) * nr_st_]); \
} while (false)

#define NR_LOAD_ACC_COL(frag, arr, off, stride) do { \
    const uint nr_c_ = NR_LANE & 15u; \
    const uint nr_p_ = NR_LANE >> 4; \
    const uint nr_base_ = uint(off) + nr_c_ * uint(stride) + nr_p_; \
    for (uint nr_i_ = 0u; nr_i_ < 8u; ++nr_i_) (frag)[nr_i_] = nr_get1((arr)[nr_base_ + 2u * nr_i_]); \
} while (false)

#define NR_STORE_ACC(frag, arr, off, stride) do { \
    const uint nr_c_ = NR_LANE & 15u; \
    const uint nr_p_ = NR_LANE >> 4; \
    const uint nr_base_ = uint(off) + nr_c_; \
    const uint nr_st_ = uint(stride); \
    for (uint nr_i_ = 0u; nr_i_ < 8u; ++nr_i_) nr_put((arr)[nr_base_ + (2u * nr_i_ + nr_p_) * nr_st_], (frag)[nr_i_]); \
} while (false)

#define NR_STORE_ACC_COL(frag, arr, off, stride) do { \
    const uint nr_c_ = NR_LANE & 15u; \
    const uint nr_p_ = NR_LANE >> 4; \
    const uint nr_base_ = uint(off) + nr_c_ * uint(stride) + nr_p_; \
    for (uint nr_i_ = 0u; nr_i_ < 8u; ++nr_i_) nr_put((arr)[nr_base_ + 2u * nr_i_], (frag)[nr_i_]); \
} while (false)

#define fe4m3vec2 f16vec2
#define fe4m3vec4 f16vec4

#define NR_ACC_ROW_LANES 16u
#define NR_ACC_ROW(lane, c) (2u * uint(c) + ((lane) >> 4))
#define NR_ACC_COL(lane)    ((lane) & 15u)
#define NR_ACC_ROW_REDUCE(v) { \
    (v) += subgroupShuffleXor((v), 1u); \
    (v) += subgroupShuffleXor((v), 2u); \
    (v) += subgroupShuffleXor((v), 4u); \
    (v) += subgroupShuffleXor((v), 8u); }

// 1: sum a product's eight k pairs in FP16 before the FP32 accumulator (packed, two sums an
// instruction). 0: FP32 throughout, 40-60% slower. Against the FP16 matrix picture: RMS 0.0029 and
// 0.0016, where the FP8 and FP16 matrix versions differ by 0.0021.
#ifndef NR_SOFT_ACC16
#define NR_SOFT_ACC16 1
#endif
#if NR_SOFT_ACC16
#define NR_SOFT_T f16vec2
#define NR_SOFT_ADD(t, r) t = fma(unpackFloat2x16(r), nr_b, t);
#define NR_SOFT_SUM(t) (float((t).x) + float((t).y))
#else
#define NR_SOFT_T float
#define NR_SOFT_ADD(t, r) { const f16vec2 nr_v = unpackFloat2x16(r); \
    t = fma(float(nr_v.y), float(nr_b.y), fma(float(nr_v.x), float(nr_b.x), t)); }
#define NR_SOFT_SUM(t) (t)
#endif
#define NR_SOFT_K(k) { \
    const f16vec2 nr_b = b[k]; \
    uint nr_r = packFloat2x16(a[k]); \
    const uint nr_o = subgroupShuffleXor(nr_r, 1u); \
    nr_r = nr_odd ? nr_o : nr_r; \
    NR_SOFT_ADD(t0, nr_r) \
    NR_SOFT_ADD(t1, subgroupShuffleXor(nr_r, 2u)) \
    NR_SOFT_ADD(t2, subgroupShuffleXor(nr_r, 4u)) \
    NR_SOFT_ADD(t3, subgroupShuffleXor(nr_r, 6u)) \
    NR_SOFT_ADD(t4, subgroupShuffleXor(nr_r, 8u)) \
    NR_SOFT_ADD(t5, subgroupShuffleXor(nr_r, 10u)) \
    NR_SOFT_ADD(t6, subgroupShuffleXor(nr_r, 12u)) \
    NR_SOFT_ADD(t7, subgroupShuffleXor(nr_r, 14u)) }
#define NR_SOFT_SWAP(f, x, y) { const float nr_p = x, nr_q = y; x = (f) ? nr_q : nr_p; y = (f) ? nr_p : nr_q; }

// One 16x16x16 product, laid out as the hardware's: lane l = 16h + n of a wave accumulates column n
// of rows 2i + h, i = 0..7, from lane half h's OWN A rows and OWN B columns. The halves may hold
// their k pairs in different orders (NR_OP_KSWAP), so A must never be read from the other half.
//
// Every exchange is a constant XOR, which is one permute or swizzle instruction on every GPU
// that has them, where a computed subgroupShuffle index is a loop over lanes on some. Step i
// therefore holds row 2(i ^ (n >> 1)) + h, and the three swap rounds put the rows in order.
//
// NR_LOW_REGISTERS keeps the operands out of registers and the code small, for compilers that cannot
// allocate the unrolled version (Mesa's older Intel one). Same bits, up to twice the time on RADV.
//
// The condition is always true. It keeps the exchanged operands out of common subexpression
// elimination: a fragment is multiplied several times over, and sharing its 64 exchanged pairs
// between the products kept them all live. RADV spilled thousands of registers, for 2-3x the time.
void nr_soft_mma_f32(inout float acc[8], const f16vec2 a[8], const f16vec2 b[8]) {
    [[dont_flatten]] if (gl_NumWorkGroups.x != 0xffffffffu) {
        const uint nr_l = NR_LANE;
        const bool nr_odd = ((nr_l ^ (nr_l >> 4)) & 1u) != 0u;
        NR_SOFT_T t0 = NR_SOFT_T(0.0), t1 = t0, t2 = t0, t3 = t0, t4 = t0, t5 = t0, t6 = t0, t7 = t0;
#if NR_LOW_REGISTERS
        [[dont_unroll]] for (int nr_k = 0; nr_k < 8; ++nr_k) NR_SOFT_K(nr_k)
#else
        NR_SOFT_K(0) NR_SOFT_K(1) NR_SOFT_K(2) NR_SOFT_K(3)
        NR_SOFT_K(4) NR_SOFT_K(5) NR_SOFT_K(6) NR_SOFT_K(7)
#endif
        float u0 = NR_SOFT_SUM(t0), u1 = NR_SOFT_SUM(t1), u2 = NR_SOFT_SUM(t2), u3 = NR_SOFT_SUM(t3),
              u4 = NR_SOFT_SUM(t4), u5 = NR_SOFT_SUM(t5), u6 = NR_SOFT_SUM(t6), u7 = NR_SOFT_SUM(t7);
        const bool nr_f0 = (nr_l & 2u) != 0u, nr_f1 = (nr_l & 4u) != 0u, nr_f2 = (nr_l & 8u) != 0u;
        NR_SOFT_SWAP(nr_f0, u0, u1) NR_SOFT_SWAP(nr_f0, u2, u3) NR_SOFT_SWAP(nr_f0, u4, u5) NR_SOFT_SWAP(nr_f0, u6, u7)
        NR_SOFT_SWAP(nr_f1, u0, u2) NR_SOFT_SWAP(nr_f1, u1, u3) NR_SOFT_SWAP(nr_f1, u4, u6) NR_SOFT_SWAP(nr_f1, u5, u7)
        NR_SOFT_SWAP(nr_f2, u0, u4) NR_SOFT_SWAP(nr_f2, u1, u5) NR_SOFT_SWAP(nr_f2, u2, u6) NR_SOFT_SWAP(nr_f2, u3, u7)
        acc[0] += u0; acc[1] += u1; acc[2] += u2; acc[3] += u3;
        acc[4] += u4; acc[5] += u5; acc[6] += u6; acc[7] += u7;
    }
}

#define NR_MMA(acc, a, b) nr_soft_mma_f32((acc), (a), (b))

#else
#define NR_OPC(f, k) (f)[k]
#define nr_put(d, v) (d) = (v)
#define NR_LANE gl_SubgroupInvocationID
#define NR_WAVE_CONST(v) subgroupBroadcastFirst(v)
#define NR_WAVE_SHUFFLE(v, l) subgroupShuffle((v), (l))
#define NR_FRAG_A   coopmat<NR_OPERAND, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define NR_FRAG_B   coopmat<NR_OPERAND, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

#define NR_FRAG_ACC coopmat<float,   gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define NR_ACC_ZERO NR_FRAG_ACC(0.0)

#define NR_FRAG_A16   coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define NR_FRAG_B16   coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define NR_FRAG_ACC16 coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define NR_ACC16_ZERO  NR_FRAG_ACC16(0.0hf)
#define NR_FRAG_A_ZERO NR_FRAG_A(0.0hf)
#define NR_FRAG_B_ZERO NR_FRAG_B(0.0hf)
#define NR_NARROW_ACC(acc) NR_FRAG_ACC16(acc)
#define NR_WIDEN_ACC(acc)  NR_FRAG_ACC(acc)

#define NR_LOAD_A(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)
#define NR_LOAD_B(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)
#define NR_LOAD_B_ROW(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)
#define NR_STORE_ACC(frag, arr, off, stride) \
    coopMatStore(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)
#define NR_LOAD_ACC(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)
#define NR_LOAD_A_COL(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)
#define NR_LOAD_ACC_COL(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)
#define NR_STORE_ACC_COL(frag, arr, off, stride) \
    coopMatStore(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)

#define fe4m3vec2 f16vec2
#define fe4m3vec4 f16vec4

#define NR_FRAG_E4M3 coopmat<NR_E4M3, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

#if defined(NR_I4) || defined(NR_I4_OUT) || (defined(NR_I4_SIDE) && NR_I4_SIDE)
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#define NR_FRAG_I8A  coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define NR_FRAG_I8B  coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define NR_FRAG_IACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define NR_IACC_ZERO NR_FRAG_IACC(0)
#define NR_I4_MMA2(c, a, b) { (c) = coopMatMulAdd((a), (b), (c)); \
    (c) = coopMatMulAdd((a), (b), (c), gl_MatrixOperandsSaturatingAccumulation); }
#endif

#define NR_ACC_ROW_LANES 16u
#define NR_ACC_ROW(lane, c) (2u * uint(c) + ((lane) >> 4))
#define NR_ACC_COL(lane)    ((lane) & 15u)
#define NR_ACC_ROW_REDUCE(v) { \
    (v) += subgroupShuffleXor((v), 1u); \
    (v) += subgroupShuffleXor((v), 2u); \
    (v) += subgroupShuffleXor((v), 4u); \
    (v) += subgroupShuffleXor((v), 8u); }

#define NR_WIDEN_A16(a) NR_FRAG_A16(a)

#define NR_MMA(acc, a, b) acc = coopMatMulAdd(a, b, acc)
#endif

// Compile-time unrolling, because nothing else does it. Measured on the first
// kernel written against this header: a `for (int i = 0; i < 4; ++i)` over an
// array of accumulator fragments is left as a real loop by glslang, by
// glslang's own -Os, and by ACO, so the array is dynamically indexed and lands
// in **scratch** - 98 scratch_store_b128 in a 465-instruction shader, the whole
// register-blocking scheme silently undone. Constant indices are the entire
// difference, so the indices are generated here rather than hoped for.
//
// Two independent families so a row loop can contain a column loop; a macro
// cannot nest inside itself. Bodies take the index as a literal, and an inner
// body picks up the outer index from a `const int` in the enclosing block,
// which GLSL treats as a constant expression.
#define NR_PASTE2(a, b) a##b
#define NR_PASTE(a, b) NR_PASTE2(a, b)

// 6 is here because the QKV projection tiles 96 rows as one N block of six
// fragments; the counts are not required to be powers of two.
#define NR_I_1(X)  X(0)
#define NR_I_2(X)  X(0) X(1)
#define NR_I_3(X)  X(0) X(1) X(2)
#define NR_I_4(X)  X(0) X(1) X(2) X(3)
#define NR_I_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_I_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_J_1(X)  X(0)
#define NR_J_2(X)  X(0) X(1)
#define NR_J_3(X)  X(0) X(1) X(2)
#define NR_J_4(X)  X(0) X(1) X(2) X(3)
#define NR_J_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_J_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_K_1(X)  X(0)
#define NR_K_2(X)  X(0) X(1)
#define NR_K_3(X)  X(0) X(1) X(2)
#define NR_K_4(X)  X(0) X(1) X(2) X(3)
#define NR_K_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_K_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_K_16(X) NR_K_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_K_32(X) NR_K_16(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) \
                              X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)

#define NR_V_1(X)  X(0)
#define NR_V_2(X)  X(0) X(1)
#define NR_V_4(X)  X(0) X(1) X(2) X(3)
#define NR_V_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_V_16(X) NR_V_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_S_1(X)  X(0)
#define NR_S_2(X)  X(0) X(1)
#define NR_S_4(X)  X(0) X(1) X(2) X(3)
#define NR_S_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_S_16(X) NR_S_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_T_1(X)  X(0)
#define NR_T_2(X)  X(0) X(1)
#define NR_T_4(X)  X(0) X(1) X(2) X(3)
#define NR_T_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_T_16(X) NR_T_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)

#define NR_FOR_I(n, X) NR_PASTE(NR_I_, n)(X)
#define NR_FOR_J(n, X) NR_PASTE(NR_J_, n)(X)
#define NR_FOR_K(n, X) NR_PASTE(NR_K_, n)(X)
#define NR_FOR_V(n, X) NR_PASTE(NR_V_, n)(X)
#define NR_FOR_S(n, X) NR_PASTE(NR_S_, n)(X)
#define NR_FOR_T(n, X) NR_PASTE(NR_T_, n)(X)

// How many contiguous elements one lane moves per memory instruction group.
// Eight f16 is 16 bytes, which is a full buffer_load_b128 per lane and 512 B
// per wave; eight e4m3 is one ds_write_b64. The number that matters is not the
// width but that the addresses are compile-time adjacent, so the loads issue
// together instead of the loop waiting once per element.
#define NR_VEC 8


// ---- quantisation onto the e4m3 grid --------------------------------------
//
// Round to nearest even, saturate at +-448 (infinity included), NaN stays NaN - the semantics
// of `cvt.rn.satfinite.e4m3x2.f16x2`, in integer and f32 arithmetic. Checked exhaustively
// against the host's reference over all 65536 f16 inputs. The f32 entry points round
// directly; an f16 input is already on f16's grid, so it is the same function.
#include "e4m3_emul.glsl"

f16vec2 nr_quant_pair(f16vec2 v) { return nr_e4m3_round_pair(v); }
f16vec2 nr_quant_pair32(vec2 x)  { return f16vec2(nr_quant_e4m3(x.x), nr_quant_e4m3(x.y)); }
f16vec2 nr_quant_pair_bare(f16vec2 v) { return nr_quant_pair(v); }
#define NR_HAVE_QUANT_PAIR32 1
#define NR_QUANT_PAIRED (NR_ACC_F16 == 0)

// Whole-fragment form of the above, for a conversion that was `NR_FRAG_E4M3(acc)`. Per-component
// work is coordinate-free, so it is valid whatever the layout.
#define NR_QUANT_FRAG(dst, src) { \
    for (uint nr_qi = 0u; nr_qi < uint((dst).length()); ++nr_qi) \
        (dst)[nr_qi] = nr_quant_e4m3(float((src)[nr_qi])); }

// `cc_vit_1d_ffn_expand_fp8`, where removing it takes the gold score from
// 98.35% to 0.06%.
float nr_mp_cubic_silu(float x) {
    const float t = clamp(x, -4.0, 4.0);
    return x * (-0.055908203125 * abs(t) * t + 0.447265625 * t + 0.89453125);
}

// Round an f32 to f16 precision and keep it in f32, round-to-nearest-even.
//
// Written on the bits because **the natural spellings do not survive this
// toolchain**. `float(float16_t(x))` is deleted outright, and so is
// `float(uint16BitsToFloat16(float16BitsToUint16(float16_t(x))))` - the
// bitcasts are no-ops in NIR, so ACO still sees f2f32(f2f16(x)) and folds it.
// A cooperative matrix conversion down and back is folded too, which is worth
// knowing because it looks like it should survive - an f16-accumulator probe
// reports it identical to the unrounded accumulator in 256 of 256 components.
// This is ours, not the hardware's: ROCm's clang compiled the same round trip
// for gfx1201 as `s_cvt_f16_f32` followed by `s_cvt_f32_f16`, both present.
// Measured, not suspected: two builds of gemm1x1 differing only in three such
// round trips produced **byte-identical ISA and byte-identical output**. A
// reference model that leans on an intermediate rounding therefore stops being
// that model without anything in the source changing.
//
// This is validation machinery. Our own paths deliberately carry f32 to the
// single narrowing the trained graph asks for; this exists to reproduce
// NVIDIA's f16 accumulator when the question is what *they* computed - the
// split-K f16 atomics and the attention softmax will both want it.
//
// Overflow past f16's range goes to infinity rather than saturating, which is
// what an f16 rounding does; the e4m3 quantiser saturates separately.
// The same rounding in four instructions, for the one place that can prove it
// does not need the other twenty-six: an FP8 matmul accumulator on its way to
// an e4m3 output.
//
// Adding 0x0FFF plus the surviving bit's own lsb and then clearing the low
// thirteen bits is exact round-to-nearest-even onto f16's ten mantissa bits,
// including the carry into the exponent. What it does not do is renormalise
// into f16's denormals or overflow to infinity, and here neither can be
// observed:
//
//   denormals  f16's smallest normal is 6.1e-05 and e4m3's smallest denormal is
//              1.95e-03, so everything this path keeps more precisely than f16
//              would is quantised to an e4m3 zero either way.
//   overflow   f16 stops at 65504 and e4m3 saturates at 448, so an infinity and
//              a large finite value both leave as 448.
//
// So this is not an approximation of nr_round_f16 in this context - it is the
// same function on the reachable domain. Anywhere the result is not immediately
// quantised to e4m3, use nr_round_f16 instead.
float nr_round_f16_e4m3(float x) {
    const uint u = floatBitsToUint(x);
#if NR_ROUND_HALF_UP
    // Two instructions instead of three: drop the `(u >> 13) & 1` term, which
    // exists only to break exact ties toward even. Round-half-away-from-zero
    // and round-half-even differ on precisely the inputs whose low thirteen
    // bits are 0x1000 and nowhere else - about one accumulator component in
    // 8192 for a sum with no particular alignment. The claim that this is free
    // is a claim about a score, so it is measured rather than argued.
    //
    // **It is measured, and it is not free. Default 0 and leave it there.**
    // The tie-break is biased - it always rounds away from zero - so unlike an
    // unbiased error it accumulates along a reduction instead of cancelling,
    // and the cost therefore grows with how much summing a kernel does:
    //
    //   fswin_t C=32   kernel/gold 91.3% -> 91.4%   (2 k-steps a rounding)
    //   fswin_t C=64               83.9% -> 83.8%
    //   fswin_t C=128              75.0% -> 74.6%
    //   ffwd3   C=512   per group  95.1/92.4/95.0/95.6/91.0/94.8/94.5/95.1
    //                          ->  93.2/89.1/92.8/93.2/87.0/92.8/92.4/93.2
    //                              and over-4-ulp components 602 -> 1327
    //
    // Two points a group on the three-stage chain is not a rounding detail.
    // What makes it tempting is that it is worth **1.88x on fswin_t at C=256**
    // (309.8 us -> 164.5 at the 1080p window count) and 1.25x at C=64, because
    // that kernel is dominated by this function. But C=256 is the one width
    // with no whole-block gold in the corpus, so the width where the win is
    // largest is the width where the error cannot be checked - and the trend
    // above says a longer reduction is where it gets worse, not better.
    // **Revisit only once an NVIDIA capture has a C=256 fused-Swin reference.**
    return uintBitsToFloat((u + 0x1000u) & 0xFFFFE000u);
#else
    return uintBitsToFloat((u + 0x0FFFu + ((u >> 13) & 1u)) & 0xFFFFE000u);
#endif
}

// The same rounding the hardware already has, in two instructions.
//
// gfx1201 has `v_cvt_f16_f32` and `v_cvt_f32_f16`, both round-to-nearest-even
// and both handling denormals and overflow exactly as f16 defines them - which
// is `nr_round_f16`'s entire 26-instruction body. The reason this project has
// a hand-written one at all is that **ACO deletes the round trip**: an f32 ->
// f16 -> f32 sequence is a no-op to an optimiser that is not told the narrowing
// is semantically required, and two builds of `gemm1x1` differing only in three
// such round trips came out byte-identical in ISA.
//
// `OpQuantizeToF16` is the SPIR-V operation that means exactly "round this f32
// to f16 precision and keep it an f32", and it is defined to be non-removable.
// glslang emits it for `unpackHalf2x16(packHalf2x16(v)).x`... but `packHalf2x16`
// on this part is `v_cvt_pkrtz_f16_f32`, round-toward-**zero**, so that spelling
// is the wrong function. The one that works is a round trip through a variable
// the optimiser cannot see through.
//
// Whether any spelling survives is a codegen question, not a language one, so
// NR_ROUND_MODE selects it and the fswin benchmark measures the result:
//   0  nr_round_f16_e4m3, the 3-instruction bit twiddle (default, measured)
//   1  the hardware converter via float16_t
//   2  nr_round_f16, the exact 26-instruction reference
//   3  a round trip through the **f16 Accumulator fragment type**, which is
//      packed two components to a VGPR - so if ACO emits it at all it is four
//      instructions for eight components rather than forty. Mode 1 showed the
//      scalar round trip gets deleted; a coopmat type conversion is a different
//      thing and may not be. NR_RND_FRAG below is the whole-fragment form,
//      because this one cannot be expressed per component.
#ifndef NR_ROUND_MODE
#define NR_ROUND_MODE 0
#endif
float nr_round_f16_hw(float x) {
    return float(float16_t(x));
}

float nr_round_f16(float x) {
    const uint u = floatBitsToUint(x);
    const uint sgn = u & 0x80000000u;
    const int  e   = int((u >> 23) & 0xFFu) - 127;
    if (e >= 128) return x;                                   // inf or NaN
    if (e > 15)   return uintBitsToFloat(sgn | 0x7F800000u);  // out of f16 range
    const int shift = (e < -14) ? (-1 - e) : 13;              // 13 + (-14 - e)
    if (shift > 24) return uintBitsToFloat(sgn);              // rounds to zero
    const uint m24  = (u & 0x7FFFFFu) | 0x800000u;
    const uint keep = m24 >> shift;
    const uint rest = m24 & ((1u << uint(shift)) - 1u);
    const uint tie = 1u << uint(shift - 1);
    const uint r = keep + ((rest > tie || (rest == tie && (keep & 1u) != 0u)) ? 1u : 0u);
    // Rounding a finite value can carry into the half infinity encoding.
    if (e == 15 && r == 2048u) return uintBitsToFloat(sgn | 0x7F800000u);
    // r has at most 12 bits and ldexp by a small exponent is exact, so the
    // reconstruction introduces no rounding of its own. A carry out of the
    // significand needs no renormalisation: the value it denotes is unchanged.
    const float v = ldexp(float(r), e - 23 + shift);
    return sgn != 0u ? -v : v;
}
