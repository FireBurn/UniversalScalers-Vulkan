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

/* 1 / (0 + the second halves of `terms` pairs) */
Module sums(uint32_t terms)
{
    Module m;
    m.add(21, {1, 32, 0});
    m.add(22, {2, 32});
    m.add(22, {3, 16});
    m.add(23, {4, 3, 2});
    m.add(43, {2, 5, 0x3f800000u});
    m.add(43, {2, 6, 0});
    m.add(43, {1, 7, 16});
    m.add(43, {3, 8, 0});
    uint32_t total = 6;
    for (uint32_t i = 0; i < terms; ++i) {
        const uint32_t value = 20 + i * 5;
        m.add(83, {2, value, 5});
        m.add(115, {3, value + 1, value});
        m.add(80, {4, value + 2, 8, value + 1});
        if (i)
            m.add(129, {2, value + 3, total, value});
        else
            m.add(129, {2, value + 3, value, total});
        total = value + 3;
    }
    m.add(136, {2, 150, 5, total});
    return m;
}

} // namespace

int main()
{
    const std::vector<uint32_t> z = loops(2).fixed(USVK_NVIDIA_FIX_LOOPS);
    expect(z.size() == loops(2).words.size() && !count(z, 61) && count(z, 83) == 1 && z.back() == 3, "z becomes the constant 0");
    expect(loops(1).fixed(USVK_NVIDIA_FIX_LOOPS).empty(), "y is left alone");
    expect(loops(2).fixed(USVK_NVIDIA_FIX_SUMS).empty(), "only the fixes asked for");

    const std::vector<uint32_t> s = sums(9).fixed(USVK_NVIDIA_FIX_SUMS);
    expect(count(s, 129) == 8 + 8 && count(s, 194) == 1 && count(s, 81) == 1 && s[3] > 200, "the last addition becomes a sum of pairs");
    expect(sums(2).fixed(USVK_NVIDIA_FIX_SUMS).empty(), "short sums are left alone");

    for (const Module &m : {loops(2), sums(9)})
        for (size_t size = 0; size < m.words.size(); ++size)
            m.fixed(3, size); /* cut short */

    expect(usvkNvidiaGetFixes(USVK_VENDOR_NVIDIA) == 3 && !usvkNvidiaGetFixes(USVK_VENDOR_AMD), "only on NVIDIA");
    return failures ? 1 : 0;
}
