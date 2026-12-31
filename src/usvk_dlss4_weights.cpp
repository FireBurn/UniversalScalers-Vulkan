/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Rearranges DLSS 4 model K weights for shaders/dlss4/layer*.comp. NGX stores
 * matrices as 16x16 fragments in the order NVIDIA's tensor cores read them;
 * the shader wants plain rows, in the order it uses them.
 */

#include "internal/usvk_dlss4.h"

#include <vector>

namespace {

enum Kind { FIRST, ENCODER, MIDDLE, DECODER, LAST };

struct Shape {
    Kind kind;
    uint32_t channels, heads, other;
};

const Shape kShapes[USVK_DLSS4_LAYERS] = {
    {FIRST, 32, 2, 64}, {ENCODER, 64, 2, 64}, {ENCODER, 64, 2, 96}, {ENCODER, 96, 4, 128},
    {ENCODER, 128, 4, 160}, {MIDDLE, 160, 8, 8 /* unused */}, {DECODER, 128, 4, 160}, {DECODER, 96, 4, 128},
    {DECODER, 64, 2, 96}, {DECODER, 64, 2, 64}, {LAST, 32, 2, 64}
};

uint32_t operandOrder(uint32_t r, uint32_t c)
{
    return 32 * (c & 7) + 8 * ((r & 7) >> 1) + 4 * (c >> 3) + 2 * (r >> 3) + (r & 1);
}

uint32_t accumulatorOrder(uint32_t r, uint32_t c)
{
    return 32 * (r & 7) + 8 * ((c & 7) >> 1) + 4 * (c >> 3) + 2 * (r >> 3) + (c & 1);
}

struct Matrix {
    std::vector<uint16_t> values;
    uint32_t rows = 0, columns = 0;
};

/* Reads tensors in the order they are stored. */
struct Reader {
    const uint16_t *at;

    Matrix matrix(uint32_t rows, uint32_t columns, uint32_t (*order)(uint32_t, uint32_t) = operandOrder)
    {
        Matrix m{std::vector<uint16_t>(size_t(rows) * columns), rows, columns};
        for (uint32_t c = 0; c < columns; c += 16) {
            for (uint32_t r = 0; r < rows; r += 16, at += 256) {
                for (uint32_t i = 0; i < 256; ++i)
                    m.values[size_t(r + i / 16) * columns + c + i % 16] = at[order(i / 16, i % 16)];
            }
        }
        return m;
    }

    Matrix vector(uint32_t n)
    {
        at += n;
        return {std::vector<uint16_t>(at - n, at), 1, n};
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
};

void packLayer(const Shape &s, uint32_t matrixRows, Reader in, Writer *out)
{
    const uint32_t c = s.channels;
    if (s.kind == FIRST) {
        const Matrix bias = in.vector(c);
        out->put(in.matrix(16, c));
        out->put(bias);
    } else if (s.kind == DECODER || s.kind == LAST) {
        const Matrix weight = in.matrix(s.other, 4 * c), bias = in.vector(4 * c);
        for (uint32_t part = 0; part < 4; ++part) {
            out->put(weight, part * c, c);
            out->put(bias, part * c, c);
        }
    }

    out->put(in.vector(c));
    std::vector<Matrix> projections, tables;
    for (uint32_t i = 0; i < s.heads * c / 32 * 3; ++i)
        projections.push_back(in.matrix(32, 32));
    for (uint32_t head = 0; head < s.heads; ++head)
        tables.push_back(in.matrix(64, 64, accumulatorOrder));
    const Matrix attentionBias = in.vector(c);
    for (uint32_t head = 0; head < s.heads; ++head) {
        for (uint32_t j = 0; j < 3; ++j) {
            for (uint32_t block = 0; block < c / 32; ++block)
                out->put(projections[(head * c / 32 + block) * 3 + j]);
        }
        out->put(tables[head]);
        out->put(in.matrix(32, c));
    }
    out->put(attentionBias);

    out->put(in.vector(2 * c));
    std::vector<Matrix> expand, bias;
    for (uint32_t chunk = 0; chunk < c / 8; ++chunk)
        expand.push_back(in.matrix(c, 32));
    for (uint32_t chunk = 0; chunk < c / 8; ++chunk)
        bias.push_back(in.vector(32));
    for (uint32_t chunk = 0; chunk < c / 8; ++chunk) {
        out->put(expand[chunk]);
        out->put(bias[chunk]);
        out->put(in.matrix(32, c));
    }

    if (s.kind == FIRST || s.kind == ENCODER) {
        /* Each head's share of the merged channels is padded to whole fragments. */
        const uint32_t used = s.other / s.heads, stored = (used + 15) / 16 * 16;
        const Matrix weight = in.matrix(4 * c, stored * s.heads), mergeBias = in.vector(stored * s.heads);
        const uint32_t parts = matrixRows == 64 ? 1 : matrixRows ? s.other / 16 : 4;
        for (uint32_t part = 0; part < parts; ++part) {
            for (const Matrix *m : {&weight, &mergeBias}) {
                for (uint32_t r = 0; r < m->rows; ++r) {
                    for (uint32_t i = part * s.other / parts; i < (part + 1) * s.other / parts; ++i)
                        *out->at++ = m->values[size_t(r) * m->columns + i / used * stored + i % used];
                }
            }
        }
    } else if (s.kind == LAST) {
        const Matrix headBias = in.vector(48);
        out->put(in.matrix(c, 48), 0, matrixRows ? 48 : 40);
        out->put(headBias, 0, matrixRows ? 48 : 40);
    }
}

} // namespace

const uint32_t usvkDlss4WeightOffsets[USVK_DLSS4_LAYERS] = {
    0, 67264, 215872, 380928, 759552, 1384576, 2189952, 2782848, 3161984, 3327360, 3476352
};

void usvkDlss4GetLayerConstants(uint32_t layer, uint32_t out[6])
{
    const Shape &s = kShapes[layer];
    const bool encoder = s.kind == FIRST || s.kind == ENCODER;
    out[0] = s.kind;
    out[1] = s.channels;
    out[2] = s.heads;
    out[3] = s.other;
    out[4] = layer < 2 || s.kind == LAST; /* fixed attention */
    out[5] = encoder && s.channels > 64 ? s.channels * 32 : 2048;
}

size_t usvkDlss4PackWeights(uint32_t matrixRows, const void *weights, void *packed, uint32_t offsets[USVK_DLSS4_LAYERS])
{
    uint16_t *const begin = static_cast<uint16_t *>(packed);
    Writer writer{begin};
    for (uint32_t layer = 0; layer < USVK_DLSS4_LAYERS; ++layer) {
        while ((writer.at - begin) % 128)
            *writer.at++ = 0;
        offsets[layer] = uint32_t(writer.at - begin) * 2;
        packLayer(kShapes[layer], matrixRows, {static_cast<const uint16_t *>(weights) + usvkDlss4WeightOffsets[layer] / 2}, &writer);
    }
    return size_t(writer.at - begin) * 2;
}
