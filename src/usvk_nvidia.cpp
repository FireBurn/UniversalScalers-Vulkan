// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#include "internal/usvk_nvidia.h"
#include "usvk_types.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

uint32_t usvkNvidiaFixes = USVK_NVIDIA_BY_CARD;

namespace {

enum : uint32_t {
    OpTypeFloat = 22, OpTypeVector = 23, OpConstant = 43, OpLoad = 61, OpAccessChain = 65, OpDecorate = 71,
    OpCompositeConstruct = 80, OpCopyObject = 83, OpBitcast = 124, OpIMul = 132, OpFMul = 133, OpUDiv = 134,
    OpShiftLeftLogical = 196, OpBitwiseOr = 197, OpBitwiseAnd = 199, OpLoopMerge = 246,
    BuiltIn = 11, WorkgroupId = 26, Unroll = 1, DontUnroll = 2,
};

constexpr uint32_t start(uint32_t op, uint32_t size) { return size << 16 | op; }

struct Shader {
    const uint32_t *words;
    std::map<uint32_t, size_t> made; /* where each value is calculated */
    std::map<uint32_t, uint32_t> constants;

    const uint32_t *find(uint32_t id, uint32_t op) const
    {
        const auto at = made.find(id);
        return at != made.end() && (words[at->second] & 0xffffu) == op ? words + at->second : nullptr;
    }
    bool is(uint32_t id, uint32_t value) const
    {
        const auto constant = constants.find(id);
        return constant != constants.end() && constant->second == value;
    }
    /* The half that `id`, a word, holds twice, or 0. It is put together from a pair (half, 0). */
    uint32_t copiedHalf(uint32_t id, uint32_t pairType) const
    {
        const uint32_t *const both = find(id, OpBitwiseOr);
        const uint32_t *const low = both ? find(both[3], OpBitwiseAnd) : nullptr;
        const uint32_t *const high = both ? find(both[4], OpShiftLeftLogical) : nullptr;
        if (!low || !high || low[3] != high[3] || !is(low[4], 0xffffu) || !is(high[4], 16))
            return 0;
        const uint32_t *const word = find(low[3], OpBitcast);
        const uint32_t *const pair = word ? find(word[3], OpCompositeConstruct) : nullptr;
        return pair && pair[1] == pairType ? pair[3] : 0;
    }
};

} // namespace

uint32_t usvkNvidiaGetFixes(uint32_t vendorId)
{
    if (usvkNvidiaFixes != USVK_NVIDIA_BY_CARD)
        return usvkNvidiaFixes;
    return vendorId == USVK_VENDOR_NVIDIA ? USVK_NVIDIA_FIX_LOOPS | USVK_NVIDIA_FIX_COPIES : 0u;
}

uint32_t *usvkNvidiaFixShader(const uint32_t *words, size_t count, uint32_t fixes, size_t *outCount)
{
    if (count < 5)
        return nullptr;
    Shader shader{words, {}, {}};
    std::map<uint32_t, uint32_t> zeros; /* by type */
    uint32_t workgroup = 0, halfType = 0, pairType = 0;
    for (size_t at = 5; at < count;) {
        const uint32_t size = words[at] >> 16, op = words[at] & 0xffffu, *w = words + at;
        if (!size || size > count - at)
            return nullptr;
        if (op == OpDecorate && size == 4 && w[2] == BuiltIn && w[3] == WorkgroupId)
            workgroup = w[1];
        else if (op == OpTypeFloat && size == 3 && w[2] == 16)
            halfType = w[1];
        else if (op == OpTypeVector && halfType && w[2] == halfType && w[3] == 2)
            pairType = w[1];
        else if (op == OpConstant && size == 4) {
            shader.constants[w[2]] = w[3];
            if (!w[3])
                zeros[w[1]] = w[2];
        } else if ((size == 5 && (op == OpAccessChain || op == OpCompositeConstruct || op == OpIMul || op == OpFMul ||
                       op == OpShiftLeftLogical || op == OpBitwiseOr || op == OpBitwiseAnd)) ||
            (size == 4 && op == OpBitcast))
            shader.made[w[2]] = at;
        at += size;
    }

    std::vector<uint32_t> out(words, words + 5);
    out.reserve(count + 256);
    bool changed = false;
    for (size_t at = 5; at < count; at += words[at] >> 16) {
        const uint32_t size = words[at] >> 16, op = words[at] & 0xffffu, *w = words + at;
        std::vector<uint32_t> code;
        if (op == OpLoad && size == 4 && fixes & USVK_NVIDIA_FIX_LOOPS) {
            /* Every dispatch is one workgroup deep, so its number in z is 0. */
            const uint32_t *const part = shader.find(w[3], OpAccessChain);
            if (part && workgroup && part[3] == workgroup && shader.is(part[4], 2) && zeros.count(w[1]))
                code = {start(OpCopyObject, 4), w[1], w[2], zeros[w[1]]};
        } else if (op == OpUDiv && size == 5 && fixes & USVK_NVIDIA_TRY_INDICES) {
            const uint32_t *const product = shader.find(w[3], OpIMul);
            for (uint32_t i = 3; product && i < 5; ++i)
                if (shader.is(w[4], 4) && shader.is(product[i], 4))
                    code = {start(OpCopyObject, 4), w[1], w[2], product[7 - i]};
        } else if (op == OpLoopMerge && size == 4 && fixes & (USVK_NVIDIA_TRY_UNROLL | USVK_NVIDIA_TRY_NO_UNROLL)) {
            code = {w[0], w[1], w[2], uint32_t(fixes & USVK_NVIDIA_TRY_UNROLL ? Unroll : DontUnroll)};
        } else if (op == OpBitcast && size == 4 && pairType && w[1] == pairType && fixes & USVK_NVIDIA_FIX_COPIES) {
            const uint32_t half = shader.copiedHalf(w[3], pairType);
            const uint32_t *const product = half && fixes & USVK_NVIDIA_TRY_PRODUCTS ? shader.find(half, OpFMul) : nullptr;
            if (product) {
                const uint32_t a = out[3]++, b = out[3]++;
                code = {start(OpCompositeConstruct, 5), pairType, a, product[3], product[3],
                    start(OpCompositeConstruct, 5), pairType, b, product[4], product[4],
                    start(OpFMul, 5), pairType, w[2], a, b};
            } else if (half) {
                code = {start(OpCompositeConstruct, 5), pairType, w[2], half, half};
            }
        }
        if (code.empty()) {
            out.insert(out.end(), w, w + size);
        } else {
            out.insert(out.end(), code.begin(), code.end());
            changed = true;
        }
    }
    uint32_t *const copy = changed ? static_cast<uint32_t *>(std::malloc(out.size() * 4)) : nullptr;
    if (!copy)
        return nullptr;
    std::memcpy(copy, out.data(), out.size() * 4);
    *outCount = out.size();
    return copy;
}
