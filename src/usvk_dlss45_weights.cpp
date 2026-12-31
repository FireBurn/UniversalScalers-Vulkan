/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Rearranges DLSS 4.5 weights for shaders/dlss4/layer45.comp. NGX stores
 * matrices as fragments of 8-bit floats in the order NVIDIA's tensor cores
 * read them; the shader wants plain rows of 16-bit floats.
 */

#include "internal/usvk_dlss45.h"

#include <cstring>
#include <vector>

namespace {

enum Kind { ENCODER, MIDDLE, DECODER, FIRST, LAST, MERGE, EXPAND };

struct Shape {
    Kind kind;
    uint32_t channels, heads, other;
};

constexpr uint32_t kHeadValues = 18;

Shape shapeOf(UsVkDlss45Model model, uint32_t layer)
{
    if (layer == 0)
        return model == USVK_DLSS45_L ? Shape{FIRST, 32, 2, 64} : Shape{MERGE, 32, 0, 64};
    if (layer == USVK_DLSS45_LAYERS - 1)
        return model == USVK_DLSS45_L ? Shape{LAST, 32, 2, 64} : Shape{EXPAND, kHeadValues, 0, 64};
    if (layer == 1)
        return {ENCODER, 64, 2, 96};
    if (layer == 2)
        return {ENCODER, 96, 4, 128};
    if (layer == USVK_DLSS45_LAYERS - 3)
        return {DECODER, 96, 4, 128};
    if (layer == USVK_DLSS45_LAYERS - 2)
        return {DECODER, 64, 2, 96};
    return {MIDDLE, 128, 4, 8 /* unused */};
}

/* Where the tensor cores keep channel n. */
uint32_t stored(uint32_t n) { return (n & ~31u) + 2u * ((n & 31u) / 4u) + (n & 1u) + 16u * ((n & 3u) / 2u); }

/* The shader holds a word's four channels as (0, 2) (1, 3). */
uint32_t held(uint32_t n) { return (n & ~3u) | ((n & 1u) << 1u) | ((n >> 1u) & 1u); }

uint16_t widen(uint8_t v)
{
    const uint32_t sign = uint32_t(v & 0x80u) << 8u, exponent = (v >> 3u) & 15u, fraction = v & 7u;
    if (exponent)
        return uint16_t(sign | (exponent + 8u) << 10u | fraction << 7u);
    if (!fraction)
        return uint16_t(sign);
    const uint32_t shift = fraction >= 4u ? 1u : fraction >= 2u ? 2u : 3u;
    return uint16_t(sign | (9u - shift) << 10u | ((fraction << shift) & 7u) << 7u);
}

struct Matrix {
    std::vector<uint16_t> values;
    uint32_t rows = 0, columns = 0;
};

using Order = uint32_t (*)(uint32_t);
uint32_t plain(uint32_t n) { return n; }
uint32_t storedHeld(uint32_t n) { return stored(held(n)); }

/* Reads tensors in the order they are stored; `row` and `column` give the stored place of each wanted one. */
struct Reader {
    const uint8_t *at;

    Matrix matrix(uint32_t rows, uint32_t columns, uint32_t step, Order row, Order column)
    {
        /* Rows come in 32s, `step` bytes apart; columns in pairs of 8s. */
        Matrix m{std::vector<uint16_t>(size_t(rows) * columns), rows, columns};
        const uint32_t pair = step == 512u ? 16u * rows : 512u;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < columns; ++c) {
                const uint32_t k = row(r), n = column(c), eight = n / 8u;
                m.values[size_t(r) * columns + c] = widen(at[step * (k / 32u) + pair * (eight / 2u) + 64u * (n % 8u) +
                    16u * ((k % 16u) / 4u) + 8u * (eight % 2u) + 4u * ((k % 32u) / 16u) + k % 4u]);
            }
        }
        at += size_t(rows) * columns;
        return m;
    }

    Matrix vector(uint32_t n, Order order)
    {
        Matrix m{std::vector<uint16_t>(n), 1, n};
        for (uint32_t i = 0; i < n; ++i)
            std::memcpy(&m.values[i], at + 2u * order(i), 2);
        at += 2u * n;
        return m;
    }

    Matrix table()
    {
        Matrix m{std::vector<uint16_t>(256), 16, 16};
        for (uint32_t i = 0; i < 16; ++i) {
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t lane = 4u * (i % 8u) + (j % 8u) / 2u, word = i / 8u + 2u * (j / 8u);
                std::memcpy(&m.values[i * 16u + j], at + 2u * (8u * lane + 2u * word + j % 2u), 2);
            }
        }
        at += 512;
        return m;
    }
};

struct Writer {
    uint16_t *at;

    void put(const Matrix &m, uint32_t first, uint32_t count)
    {
        for (uint32_t r = 0; r < m.rows; ++r) {
            for (uint32_t c = 0; c < count; ++c)
                *at++ = m.values[size_t(r) * m.columns + first + c];
        }
    }
    void put(const Matrix &m) { put(m, 0, m.columns); }
    void put(uint16_t value) { *at++ = value; }
};

void packBlock(const Shape &s, Reader &in, Writer *out)
{
    const uint32_t c = s.channels;
    const Matrix norm = in.vector(c, storedHeld);
    std::vector<Matrix> heads[4];
    for (uint32_t head = 0; head < s.heads; ++head) {
        heads[0].push_back(in.matrix(c, 32, 1024u, held, plain));
        heads[1].push_back(in.matrix(c, 32, 1024u, held, stored));
        heads[2].push_back(in.table());
        heads[3].push_back(in.matrix(32, c, 512u, plain, storedHeld));
    }
    const Matrix bias = in.vector(c, storedHeld), secondNorm = in.vector(c, storedHeld);
    std::vector<Matrix> expand, expandBias, project;
    Matrix outBias;
    for (uint32_t chunk = 0; chunk < c / 8u; ++chunk) {
        expand.push_back(in.matrix(c, 32, 512u, held, stored));
        expandBias.push_back(in.vector(32, stored));
        project.push_back(in.matrix(32, c, 512u, plain, storedHeld));
        if (chunk == 0)
            outBias = in.vector(c, storedHeld);
    }

    out->put(norm);
    for (uint32_t head = 0; head < s.heads; ++head) {
        for (const std::vector<Matrix> &part : heads)
            out->put(part[head]);
    }
    out->put(bias);
    out->put(secondNorm);
    out->put(outBias);
    for (uint32_t chunk = 0; chunk < c / 8u; ++chunk) {
        out->put(expand[chunk]);
        out->put(expandBias[chunk]);
        out->put(project[chunk]);
    }
}

void packLayer(const Shape &s, uint32_t matrixRows, Reader in, Writer *out)
{
    const uint32_t c = s.channels;
    if (s.kind == FIRST || s.kind == MERGE)
        in.at += USVK_DLSS45_DITHER_BYTES;
    if (s.kind == FIRST) {
        out->put(in.matrix(32, 32, 512u, held, stored));
        out->put(in.vector(32, stored));
        const Matrix weight = in.matrix(32, 32, 512u, plain, storedHeld);
        out->put(weight);
        out->put(in.vector(32, storedHeld));
    } else if (s.kind == EXPAND) {
        /* gates, mix, covariance, feature and the feature's gates */
        const uint32_t values[kHeadValues] = {0, 1, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 9, 17};
        const Matrix weight = in.matrix(s.other, 128, 512u, held, plain), bias = in.vector(128, plain);
        for (uint32_t part = 0; part < 4; ++part) {
            for (const Matrix *m : {&weight, &bias}) {
                for (uint32_t r = 0; r < m->rows; ++r) {
                    for (const uint32_t value : values)
                        out->put(m->values[size_t(r) * 128u + part * 32u + value]);
                }
            }
        }
    } else if (s.kind == DECODER || s.kind == LAST) {
        const Matrix weight = in.matrix(s.other, 4 * c, 512u, held, storedHeld), bias = in.vector(4 * c, storedHeld);
        for (uint32_t part = 0; part < 4; ++part) {
            out->put(weight, part * c, c);
            out->put(bias, part * c, c);
        }
    }
    if (s.heads)
        packBlock(s, in, out);
    if (s.kind == ENCODER || s.kind == FIRST || s.kind == MERGE) {
        const Matrix weight = in.matrix(4 * c, s.other, 512u, held, storedHeld), bias = in.vector(s.other, storedHeld);
        const uint32_t parts = !matrixRows || !s.heads ? 4u : matrixRows == 64u ? 1u : s.other / 16u;
        for (uint32_t part = 0; part < parts; ++part) {
            out->put(weight, part * s.other / parts, s.other / parts);
            out->put(bias, part * s.other / parts, s.other / parts);
        }
    }
}

} // namespace

uint32_t usvkDlss45GetStoredBytes(UsVkDlss45Model model, uint32_t layer)
{
    const Shape s = shapeOf(model, layer);
    const uint32_t c = s.channels;
    const uint32_t block = s.heads ? 2u * c + s.heads * (96u * c + 512u) + 6u * c + c / 8u * (64u * c + 64u) : 0u;
    switch (s.kind) {
    case FIRST: return USVK_DLSS45_DITHER_BYTES + 2176u + block + 4u * c * s.other + 2u * s.other;
    case MERGE: return USVK_DLSS45_DITHER_BYTES + 4u * c * s.other + 2u * s.other;
    case ENCODER: return block + 4u * c * s.other + 2u * s.other;
    case EXPAND: return 128u * s.other + 256u;
    case DECODER: case LAST: return 4u * c * s.other + 8u * c + block;
    default: return block;
    }
}

void usvkDlss45GetLayerConstants(UsVkDlss45Model model, uint32_t layer, uint32_t out[5])
{
    const Shape s = shapeOf(model, layer);
    out[0] = s.kind;
    out[1] = s.channels;
    out[2] = s.heads;
    out[3] = s.other;
    out[4] = s.kind == ENCODER && s.channels > 64u ? s.channels * 32u : 2048u;
}

size_t usvkDlss45PackWeights(UsVkDlss45Model model, uint32_t matrixRows, const void *weights, void *packed,
    uint32_t offsets[USVK_DLSS45_LAYERS])
{
    const uint8_t *from = static_cast<const uint8_t *>(weights);
    uint16_t *const begin = static_cast<uint16_t *>(packed);
    Writer writer{begin};
    for (uint32_t layer = 0; layer < USVK_DLSS45_LAYERS; ++layer) {
        while ((writer.at - begin) % 128)
            writer.put(uint16_t(0));
        offsets[layer] = uint32_t(writer.at - begin) * 2u;
        packLayer(shapeOf(model, layer), matrixRows, {from}, &writer);
        from += (usvkDlss45GetStoredBytes(model, layer) + 255u) / 256u * 256u;
    }
    return size_t(writer.at - begin) * 2u;
}
