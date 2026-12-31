/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * DLSS 4.5 frame setup and weight order, without NVIDIA's data or a GPU.
 */

#include "internal/usvk_dlss45.h"
#include "internal/usvk_native.h"

#include <cstdio>
#include <cstring>
#include <vector>

static int failures;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)

static void testLayers()
{
    UsVkDlss45Layer even[USVK_DLSS45_LAYERS], odd[USVK_DLSS45_LAYERS];
    usvkDlss45GetLayers({640, 360}, 0, even);
    usvkDlss45GetLayers({640, 360}, 1, odd);
    CHECK(even[0].width == 640 && even[0].height == 384 && even[0].groupsX == 81 && even[0].groupsY == 49);
    CHECK(even[1].width == 320 && even[1].height == 192 && even[3].width == 80 && even[3].height == 48);
    CHECK(even[3].shiftX == 2 && even[3].shiftY == 2 && odd[3].shiftX == 0 && odd[3].shiftY == 2);
    CHECK(even[4].shiftX == 0 && even[4].shiftY == 0 && odd[4].shiftX == 2 && odd[4].shiftY == 0);
    CHECK(even[11].width == 640 && even[11].groupsX == 80 && odd[11].groupsX == 81);
    const UsVkExtent2D big = usvkDlss45GetReconstructionExtent({1281, 720});
    CHECK(big.width == 1922 && big.height == 1080);
}

static void testWeights(UsVkDlss45Model model, uint32_t matrices, size_t total)
{
    size_t stored = 0;
    for (uint32_t i = 0; i < USVK_DLSS45_LAYERS; ++i)
        stored += (usvkDlss45GetStoredBytes(model, i) + 255u) / 256u * 256u;
    CHECK(stored == total);

    /* Every weight the network uses must land in exactly one place: 0x38 is 1.0 as an 8-bit
       float, and 0x3838 as a 16-bit one stays itself. */
    std::vector<uint8_t> from(stored, 0x38);
    std::vector<uint16_t> to(stored + 128, 0xFFFF);
    uint32_t offsets[USVK_DLSS45_LAYERS];
    const size_t bytes = usvkDlss45PackWeights(model, matrices, from.data(), to.data(), offsets);
    CHECK(bytes <= 2 * stored);
    size_t ones = 0, vectors = 0;
    for (size_t i = 0; i < bytes / 2; ++i) {
        ones += to[i] == 0x3C00;
        vectors += to[i] == 0x3838;
        CHECK(to[i] == 0x3C00 || to[i] == 0x3838 || to[i] == 0);
    }
    const size_t fromOnes = ones, fromVectors = vectors;
    CHECK(offsets[0] == 0 && offsets[1] % 256 == 0);
    CHECK(to[bytes / 2] == 0xFFFF);
    if (model == USVK_DLSS45_L) {
        size_t used = 0;
        for (uint32_t i = 0; i < USVK_DLSS45_LAYERS; ++i)
            used += usvkDlss45GetStoredBytes(model, i);
        CHECK(fromOnes + 2 * fromVectors == used - USVK_DLSS45_DITHER_BYTES);
    }

    /* The 8-bit float's smallest value and its largest. */
    std::memset(from.data(), 0x01, from.size());
    usvkDlss45PackWeights(model, matrices, from.data(), to.data(), offsets);
    CHECK(to[0] == 0x1800 || to[0] == 0x0101);
    std::memset(from.data(), 0xFE, from.size());
    usvkDlss45PackWeights(model, matrices, from.data(), to.data(), offsets);
    CHECK(to[0] == 0xDF00 || to[0] == 0xFEFE);
}

static void testMatrixShapes()
{
    const auto entry = [](uint32_t m, uint32_t n, uint32_t k, VkComponentTypeKHR operand, VkComponentTypeKHR sum) {
        VkCooperativeMatrixPropertiesKHR p{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
        p.MSize = m;
        p.NSize = n;
        p.KSize = k;
        p.AType = p.BType = operand;
        p.CType = p.ResultType = sum;
        p.scope = VK_SCOPE_SUBGROUP_KHR;
        return p;
    };
    const VkComponentTypeKHR f16 = VK_COMPONENT_TYPE_FLOAT16_KHR, f32 = VK_COMPONENT_TYPE_FLOAT32_KHR;
    const VkCooperativeMatrixPropertiesKHR amd[] = {entry(16, 16, 16, f16, f32), entry(16, 16, 16, f16, f16)};
    const VkCooperativeMatrixPropertiesKHR adreno[] = {entry(64, 32, 16, f16, f16), entry(64, 64, 16, f16, f16),
        entry(64, 16, 8, f32, f32), entry(64, 16, 16, f16, f16)};
    CHECK(usvk::chooseMatrixShape(amd, 2, 32, 64).rows == 16 && usvk::chooseMatrixShape(amd, 2, 32, 64).lanes == 32);
    CHECK(usvk::chooseMatrixShape(adreno, 4, 64, 128).rows == 64 && usvk::chooseMatrixShape(adreno, 4, 64, 128).lanes == 64);
    CHECK(!usvk::chooseMatrixShape(adreno, 3, 64, 128).rows); /* no 64x16x16 */
    CHECK(!usvk::chooseMatrixShape(adreno, 4, 128, 128).rows);
    CHECK(!usvk::chooseMatrixShape(amd, 1, 32, 64).rows);
    CHECK(!usvk::chooseMatrixShape(nullptr, 0, 32, 64).rows);
}

int main()
{
    testLayers();
    testMatrixShapes();
    for (const uint32_t matrices : {0u, 16u, 64u}) {
        testWeights(USVK_DLSS45_M, matrices, 1598720);
        testWeights(USVK_DLSS45_L, matrices, 1632512);
    }
    if (!failures)
        std::puts("usvk_dlss45_test: passed");
    return failures != 0;
}
