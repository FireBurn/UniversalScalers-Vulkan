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
    OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpConstant = 43, OpLoad = 61, OpAccessChain = 65,
    OpDecorate = 71, OpCompositeConstruct = 80, OpCompositeExtract = 81, OpCopyObject = 83, OpFConvert = 115,
    OpBitcast = 124, OpFAdd = 129, OpFDiv = 136, OpShiftRightLogical = 194,
    BuiltIn = 11, WorkgroupId = 26,
};
constexpr uint32_t One = 0x3f800000u;

struct Constant { uint32_t type, value; };

} // namespace

uint32_t usvkNvidiaGetFixes(uint32_t vendorId)
{
    if (usvkNvidiaFixes != USVK_NVIDIA_BY_CARD)
        return usvkNvidiaFixes;
    return vendorId == USVK_VENDOR_NVIDIA ? USVK_NVIDIA_FIX_LOOPS | USVK_NVIDIA_FIX_SUMS : 0u;
}

uint32_t *usvkNvidiaFixShader(const uint32_t *words, size_t count, uint32_t fixes, size_t *outCount)
{
    std::map<uint32_t, Constant> constants;
    std::map<uint32_t, size_t> adds;     /* where each float addition is */
    std::map<uint32_t, uint32_t> number; /* pointers into the workgroup's number, and which part */
    std::vector<uint32_t> divisors;
    std::map<uint32_t, uint32_t> halves; /* float to its half */
    struct Lane { uint32_t pair, lane; };
    std::map<uint32_t, Lane> lanes;      /* half to the pair that holds it */
    uint32_t workgroup = 0, floatType = 0, halfType = 0, pairType = 0, uintType = 0;
    if (count < 5)
        return nullptr;
    for (size_t at = 5; at < count;) {
        const uint32_t size = words[at] >> 16, op = words[at] & 0xffffu, *w = words + at;
        if (!size || size > count - at)
            return nullptr;
        if (op == OpDecorate && size == 4 && w[2] == BuiltIn && w[3] == WorkgroupId)
            workgroup = w[1];
        else if (op == OpTypeFloat && size == 3 && w[2] == 32)
            floatType = w[1];
        else if (op == OpTypeFloat && size == 3 && w[2] == 16)
            halfType = w[1];
        else if (op == OpTypeInt && w[2] == 32 && !w[3])
            uintType = w[1];
        else if (op == OpTypeVector && halfType && w[2] == halfType && w[3] == 2)
            pairType = w[1];
        else if (op == OpFConvert && w[1] == halfType)
            halves[w[3]] = w[2];
        else if (op == OpCompositeConstruct && size == 5 && w[1] == pairType) {
            lanes.insert({w[3], {w[2], 0}});
            lanes.insert({w[4], {w[2], 1}});
        }
        else if (op == OpConstant && size == 4)
            constants[w[2]] = {w[1], w[3]};
        else if (op == OpAccessChain && size == 5 && workgroup && w[3] == workgroup && constants.count(w[4]))
            number[w[2]] = constants[w[4]].value;
        else if (op == OpFAdd && w[1] == floatType)
            adds[w[2]] = at;
        else if (op == OpFDiv && w[1] == floatType && constants.count(w[3]) && constants[w[3]].value == One)
            divisors.push_back(w[4]);
        at += size;
    }

    std::vector<uint32_t> out(words, words + count);
    bool changed = false;
    if (fixes & USVK_NVIDIA_FIX_LOOPS)
        for (size_t at = 5; at < count; at += words[at] >> 16) {
            /* Every dispatch is one workgroup deep, so its number in z is 0. */
            const uint32_t *w = words + at;
            if ((w[0] & 0xffffu) != OpLoad || w[0] >> 16 != 4 || !number.count(w[3]) || number[w[3]] != 2)
                continue;
            for (const auto &[id, constant] : constants)
                if (constant.type == w[1] && !constant.value) {
                    out[at] = 4u << 16 | OpCopyObject;
                    out[at + 3] = id;
                    changed = true;
                    break;
                }
        }

    /* Rather than as a chain of floats, add the weights up in the pairs of halves that the shader has them in. */
    uint32_t sixteen = 0;
    for (const auto &[id, constant] : constants)
        if (constant.value == 16)
            sixteen = id;
    std::map<size_t, std::vector<uint32_t>> replacements;
    if (fixes & USVK_NVIDIA_FIX_SUMS && pairType && uintType && sixteen)
        for (uint32_t sum : divisors) {
            std::vector<Lane> terms;
            uint32_t rest = sum;
            for (auto add = adds.find(sum); add != adds.end(); add = adds.find(rest)) {
                const auto half = halves.find(words[add->second + 4]);
                /* The first weight is added to a constant 0, in the other order. */
                const auto first = halves.find(words[add->second + 3]);
                const auto lane = lanes.find(half != halves.end() ? half->second : first != halves.end() ? first->second : 0);
                if (lane == lanes.end())
                    break;
                terms.push_back(lane->second);
                rest = words[add->second + 3];
            }
            if (terms.size() < 4 || adds.count(rest))
                continue;
            std::vector<uint32_t> code;
            uint32_t total = terms.back().pair;
            for (size_t i = terms.size() - 1; i--;) {
                code.insert(code.end(), {5u << 16 | OpFAdd, pairType, out[3], total, terms[i].pair});
                total = out[3]++;
            }
            const auto convert = [&](uint32_t op, uint32_t type, uint32_t from) {
                code.insert(code.end(), {4u << 16 | op, type, out[3], from});
                return out[3]++;
            };
            uint32_t bits = convert(OpBitcast, uintType, total);
            if (terms[0].lane) {
                code.insert(code.end(), {5u << 16 | OpShiftRightLogical, uintType, out[3], bits, sixteen});
                bits = out[3]++;
            }
            const uint32_t pair = convert(OpBitcast, pairType, bits), half = out[3]++;
            code.insert(code.end(), {5u << 16 | OpCompositeExtract, halfType, half, pair, 0u,
                4u << 16 | OpFConvert, floatType, sum, half});
            replacements[adds[sum]] = code;
        }
    for (auto place = replacements.rbegin(); place != replacements.rend(); ++place) {
        const auto at = out.begin() + ptrdiff_t(place->first);
        out.insert(out.erase(at, at + 5), place->second.begin(), place->second.end());
        changed = true;
    }
    if (!changed)
        return nullptr;
    uint32_t *copy = static_cast<uint32_t *>(std::malloc(out.size() * 4));
    if (!copy)
        return nullptr;
    std::memcpy(copy, out.data(), out.size() * 4);
    *outCount = out.size();
    return copy;
}
