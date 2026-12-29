// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// The shader changes for NVIDIA, on the smallest modules that have what they look for.
#include "internal/usvk_nvidia.h"
#include "usvk_types.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "failed: %s\n", what);
        ++failures;
    }
}

struct Module {
    std::vector<uint32_t> words{0x07230203u, 0x10500u, 0u, 200u, 0u};
    void add(uint32_t op, std::initializer_list<uint32_t> rest)
    {
        words.push_back(uint32_t(rest.size() + 1) << 16 | op);
        words.insert(words.end(), rest);
    }
    std::vector<uint32_t> fixed(uint32_t fixes, size_t count) const
    {
        size_t size = 0;
        uint32_t *const out = usvkNvidiaFixShader(words.data(), count, fixes, &size);
        std::vector<uint32_t> result;
        if (out)
            result.assign(out, out + size);
        std::free(out);
        return result;
    }
    std::vector<uint32_t> fixed(uint32_t fixes) const { return fixed(fixes, words.size()); }
};

uint32_t count(const std::vector<uint32_t> &words, uint32_t op)
{
    uint32_t found = 0;
    for (size_t at = 5; at < words.size() && words[at] >> 16; at += words[at] >> 16)
        found += (words[at] & 0xffffu) == op;
    return found;
}

/* Loads part `z` of the workgroup's number. */
Module loops(uint32_t z)
{
    Module m;
    m.add(71, {1, 11, 26});     /* WorkgroupId */
    m.add(21, {2, 32, 0});      /* uint */
    m.add(43, {2, 3, 0});
    m.add(43, {2, 4, z});
    m.add(65, {5, 6, 1, 4});    /* access chain */
    m.add(61, {2, 7, 6});       /* load */
    return m;
}

/* A product of halves, put into both halves of a word by way of (product, 0). */
Module copies(uint32_t shift)
{
    Module m;
    m.add(21, {1, 32, 0});
    m.add(22, {3, 16});
    m.add(23, {4, 3, 2});
    m.add(43, {1, 5, 0xffffu});
    m.add(43, {1, 6, shift});
    m.add(43, {3, 7, 0});
    m.add(133, {3, 10, 7, 7});
    m.add(80, {4, 11, 10, 7});
    m.add(124, {1, 12, 11});
    m.add(199, {1, 13, 12, 5});
    m.add(196, {1, 14, 12, 6});
    m.add(197, {1, 15, 13, 14});
    m.add(124, {4, 16, 15});
    return m;
}

} // namespace

int main()
{
    const std::vector<uint32_t> z = loops(2).fixed(USVK_NVIDIA_FIX_LOOPS);
    expect(z.size() == loops(2).words.size() && !count(z, 61) && count(z, 83) == 1 && z.back() == 3, "z becomes the constant 0");
    expect(loops(1).fixed(USVK_NVIDIA_FIX_LOOPS).empty(), "y is left alone");
    expect(loops(2).fixed(USVK_NVIDIA_FIX_COPIES).empty(), "only the fixes asked for");

    const std::vector<uint32_t> pair = copies(16).fixed(USVK_NVIDIA_FIX_COPIES);
    expect(pair.size() > 5 && std::vector<uint32_t>(pair.end() - 5, pair.end()) == std::vector<uint32_t>{5u << 16 | 80, 4, 16, 10, 10},
        "the pair is made directly");
    expect(count(copies(16).fixed(USVK_NVIDIA_FIX_COPIES | USVK_NVIDIA_TRY_PRODUCTS), 133) == 2, "both copies are multiplied");
    expect(copies(8).fixed(USVK_NVIDIA_FIX_COPIES).empty(), "other shifts are left alone");

    for (const Module &m : {loops(2), copies(16)})
        for (size_t size = 0; size < m.words.size(); ++size)
            m.fixed(63, size); /* cut short */

    expect(usvkNvidiaGetFixes(USVK_VENDOR_NVIDIA) == 3 && !usvkNvidiaGetFixes(USVK_VENDOR_AMD), "only on NVIDIA");
    return failures ? 1 : 0;
}
