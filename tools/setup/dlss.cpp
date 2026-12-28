// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// NVIDIA's DLSS 4 (model K), DLSS 4.5 (models L and M) and DLSS frame generation, from the DLLs of DLSS 310.9.16.
// The weights are found at fixed places and the shaders by name.
//
// The DLL holds matrices as plain [output][input] rows of 16-bit floats, K's as base64 text. It rearranges them for
// NVIDIA's tensor cores when it uploads them, and that arrangement is what this library's weights.bin holds.
#include "ptx.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace setup {
namespace {

using Halves = std::vector<uint16_t>;
const double LOG2E = 1 / std::log(2.0);

void put(Bytes &out, const Halves &values)
{
    const uint8_t *from = reinterpret_cast<const uint8_t *>(values.data());
    out.insert(out.end(), from, from + values.size() * 2);
}

Halves halves(const Bytes &data, size_t offset, size_t count)
{
    Halves out(count);
    std::memcpy(out.data(), at(data, offset, count * 2), count * 2);
    return out;
}

Halves part(const Halves &data, size_t start, size_t count)
{
    if (start + count > data.size())
        throw Error("the weights are not laid out as expected");
    return Halves(data.begin() + ptrdiff_t(start), data.begin() + ptrdiff_t(start + count));
}

Halves scaled(Halves data, double factor)
{
    for (uint16_t &value : data)
        value = halfFromDouble(halfToDouble(value) * factor);
    return data;
}

// ---- Model K: 16x16 fragments of 16-bit floats ----

struct Cell {
    size_t row, column;
};

std::vector<Cell> fragmentOrder(bool accumulator)
{
    std::vector<Cell> order(256);
    for (size_t r = 0; r < 16; ++r)
        for (size_t c = 0; c < 16; ++c) {
            const size_t a = accumulator ? c : r, b = accumulator ? r : c;
            order[32 * (b & 7) + 8 * ((a & 7) >> 1) + 4 * (c >> 3) + 2 * (r >> 3) + (a & 1)] = {r, c};
        }
    return order;
}

constexpr size_t Nothing = ~size_t(0);

// A matrix whose value at (row, column) is at place(row, column) of `data`, or 0 where that is Nothing.
template <typename Place> void fragments(Bytes &out, const Halves &data, size_t rows, size_t columns, Place place, bool accumulator = false)
{
    static const std::vector<Cell> orders[2] = {fragmentOrder(false), fragmentOrder(true)};
    Halves values;
    values.reserve(rows * columns);
    for (size_t c = 0; c < columns; c += 16)
        for (size_t r = 0; r < rows; r += 16)
            for (const Cell &cell : orders[accumulator]) {
                const size_t from = place(r + cell.row, c + cell.column);
                values.push_back(from == Nothing ? 0 : data.at(from));
            }
    put(out, values);
}

Halves decodeBase64(const Bytes &dll, size_t &place)
{
    static const std::string digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    Bytes out;
    uint32_t held = 0;
    int bits = 0;
    size_t i = place;
    for (; *at(dll, i, 1); ++i) {
        if (dll[i] == '=')
            continue;
        const size_t digit = digits.find(char(dll[i]));
        if (digit == std::string::npos)
            throw Error("the weights are not laid out as expected");
        held = held << 6 | uint32_t(digit);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t(held >> bits));
        }
    }
    place = (i + 16) & ~size_t(15);
    return halves(out, 0, out.size() / 2);
}

// Relative positions in a window of 8x8, from a table made for 10x10.
void attention(Bytes &out, const Halves &table, size_t heads, bool fixed)
{
    for (size_t head = 0; head < heads; ++head) {
        Halves rows(64 * 64);
        for (int i = 0; i < 64; ++i) {
            double row[64], sum = 0;
            for (int j = 0; j < 64; ++j) {
                const double v = halfToDouble(table.at(head * 361 + size_t((9 - (i / 8 - j / 8)) * 19 + 9 - (i % 8 - j % 8))));
                row[j] = fixed ? std::exp(v - v * v * v * 4 / 2700) : v * LOG2E;
                sum += row[j];
            }
            for (int j = 0; j < 64; ++j)
                rows[size_t(i * 64 + j)] = halfFromDouble(fixed ? row[j] / sum : row[j]);
        }
        fragments(out, rows, 64, 64, [](size_t r, size_t c) { return r * 64 + c; }, true);
    }
}

Bytes modelK(const Bytes &dll, size_t place)
{
    // Channels, heads, channels of the coarser neighbour.
    static const size_t layers[11][3] = {{32, 2, 64}, {64, 2, 64}, {64, 2, 96}, {96, 4, 128}, {128, 4, 160}, {160, 8, 0},
                                         {128, 4, 160}, {96, 4, 128}, {64, 2, 96}, {64, 2, 64}, {32, 2, 64}};
    std::vector<Halves> strings;
    for (int i = 0; i < 11 * 10 + 5 * 2 * 2 + 4; ++i)
        strings.push_back(decodeBase64(dll, place));
    const Halves *down = &strings[110], *up = &strings[120], *ends = &strings[130];
    Bytes out;
    for (size_t n = 0; n < 11; ++n) {
        const size_t c = layers[n][0], heads = layers[n][1], other = layers[n][2];
        const Halves *s = &strings[n * 10];
        const Halves &scale = s[0], &table = s[1], &project = s[3], &projectBias = s[4], &norm1 = s[5], &expand = s[6], &expandBias = s[7],
                     &contract = s[8], &norm2 = s[9];
        if (n == 0) {
            put(out, ends[1]);
            fragments(out, ends[0], 16, c, [](size_t r, size_t x) { return x * 16 + r; });
        } else if (n > 5) {
            const Halves &weight = up[2 * (n - 6)], &bias = up[2 * (n - 6) + 1];
            fragments(out, weight, other, 4 * c, [&](size_t r, size_t x) { return (x % c * 4 + x / c) * other + r; });
            Halves order;
            for (size_t k = 0; k < 4; ++k)
                for (size_t x = 0; x < c; ++x)
                    order.push_back(bias.at(x * 4 + k));
            put(out, order);
        }
        put(out, scaled(scale, std::sqrt(double(c))));
        const size_t size = heads * 32 * c;
        Halves qkv = scaled(part(s[2], 0, size), LOG2E / std::sqrt(32.0));
        qkv.insert(qkv.end(), s[2].begin() + ptrdiff_t(size), s[2].end());
        for (size_t head = 0; head < heads; ++head)
            for (size_t block = 0; block < c; block += 32)
                for (size_t matrix = 0; matrix < 3; ++matrix)
                    fragments(out, qkv, 32, 32, [&](size_t r, size_t x) { return matrix * size + head * 32 * c + block + x * c + r; });
        attention(out, table, heads, n == 0 || n == 1 || n == 10); // these do not depend on the picture
        put(out, projectBias);
        for (size_t head = 0; head < heads; ++head)
            fragments(out, project, 32, c, [&](size_t r, size_t x) { return (x * heads + head) * 32 + r; });
        put(out, norm1);
        put(out, norm2);
        for (size_t chunk = 0; chunk < c / 8; ++chunk)
            fragments(out, expand, c, 32, [&](size_t r, size_t x) { return (chunk * 32 + x) * c + r; });
        put(out, expandBias);
        for (size_t chunk = 0; chunk < c / 8; ++chunk)
            fragments(out, contract, 32, c, [&](size_t r, size_t x) { return x * 4 * c + chunk * 32 + r; });
        if (n < 5) {
            const size_t used = other / heads, wide = (used + 15) / 16 * 16;
            fragments(out, down[2 * n], 4 * c, wide * heads, [&](size_t r, size_t x) {
                const size_t head = x / wide, i = x % wide;
                return i < used ? ((head * used + i) * c + r % c) * 4 + r / c : Nothing;
            });
            for (size_t head = 0; head < heads; ++head) {
                Halves bias = part(down[2 * n + 1], head * used, used);
                bias.resize(wide);
                put(out, bias);
            }
        } else if (n == 10) {
            put(out, ends[3]);
            put(out, Halves(8));
            fragments(out, ends[2], c, 48, [&](size_t r, size_t x) { return x < 40 ? x * c + r : Nothing; });
        }
    }
    return out;
}

// The bits of a 16-bit float, rounded towards zero.
uint16_t halfDown(double value)
{
    const uint16_t bits = halfFromDouble(value);
    return std::fabs(halfToDouble(bits)) > std::fabs(value) ? uint16_t(bits - 1) : bits;
}

// How each output pixel gathers its neighbours: a stretched, turned Gaussian for every place in a pixel.
Bytes tablesK()
{
    // Every step is rounded to 32 bits, as NVIDIA's code does.
    const auto f = [](double v) -> double {
        volatile float rounded = float(v);
        return rounded;
    };
    const double root = f(std::sqrt(.5)), k = f(f(-1.0) / f(std::log(2.0)));
    double grid[16];
    for (int i = 0; i < 16; ++i) {
        const double v = f(f(i - 8) / f(8 * f(1 + f(1e-4))));
        grid[i] = f(v / f(1 - std::fabs(v)));
    }
    struct Part {
        uint16_t start[5];
        double far;
    };
    std::vector<Part> parts;
    for (int which = 0; which < 16; ++which) {
        const bool b0 = which < 8, b1 = which >> 2 & 1, b2 = which >> 1 & 1, b3 = which & 1;
        for (double y : grid)
            for (double x : grid) {
                const double distance = f(std::fabs(x) + std::fabs(y));
                const double turn = distance < .25 ? f(1 - f(4 * std::fabs(x))) : f(std::fabs(y) / distance);
                const bool front = y >= 0;
                double sine = f(f(root * (x > 0 ? 1 : -1)) * f(1 - turn));
                sine = front ? sine : -sine;
                const double cosine = f(std::sqrt(f(1 - f(sine * sine))));
                const double square = f(f(y * y) + f(x * x)), far = f(square / f(square + 1));
                const bool thin = b2 && !b1;
                double longer = thin ? f(.5) : f(2.1), shorter = thin ? f(.1) : f(.17);
                longer = f(f(f(longer - shorter) * far) + shorter);
                if (thin && longer > f(.4))
                    shorter = f(.08);
                if (!b0) {
                    shorter = std::max(f(.2), shorter);
                    longer = std::max(shorter, longer);
                }
                if (b1) {
                    shorter = std::max(.5, shorter);
                    longer = std::max(shorter, longer);
                }
                const double one = front ? shorter : longer, two = front ? longer : shorter;
                const double p = f(cosine / one), q = f(sine / one), r = f(sine / two), w = f(-cosine / two);
                double u = f(f(w * w) + f(q * q)), v = f(f(r * r) + f(p * p));
                const double cross = f(f(w * r) + f(q * p));
                const double a = front ? cosine : -sine, b = front ? -sine : -cosine;
                const bool steep = std::fabs(a) > std::fabs(b);
                if (!steep)
                    std::swap(u, v);
                const double slope = steep ? f(b / a) : f(a / b);
                parts.push_back({{halfDown(f(k * u)), halfDown(f(k * v)), halfDown(f(f(cross + cross) * k)), halfDown(slope), steep},
                                 b3 && !b1 ? 0.0 : far});
            }
    }
    Halves out;
    for (int i = 0; i < 8; ++i) {
        const double ratio = f(1 + f(f(3 * i) / 8)), whole = f(ratio * ratio);
        for (const Part &part : parts) {
            const double scaledFar = f(part.far * ratio);
            out.insert(out.end(), part.start, part.start + 5);
            out.push_back(halfDown(f(f(f(f(ratio - whole) * part.far) + whole) - scaledFar)));
            out.push_back(halfDown(scaledFar));
            out.push_back(0);
        }
    }
    Bytes bytes;
    put(bytes, out);
    return bytes;
}

// ---- Models L and M: 8-bit floats ----

// The nearest 8-bit float to each 16-bit one, or the largest.
Bytes smallFloats()
{
    double values[127];
    for (int n = 0; n < 127; ++n)
        values[n] = n >> 3 ? halfToDouble(uint16_t(((n >> 3) + 8) << 10 | (n & 7) << 7)) : (n & 7) / 512.0;
    Bytes out(65536);
    for (int bits = 0, n = 0; bits <= 0x7C00; ++bits) {
        const double value = halfToDouble(uint16_t(bits));
        while (n < 126 && (value > (values[n] + values[n + 1]) / 2 || (value == (values[n] + values[n + 1]) / 2 && n & 1)))
            ++n;
        out[size_t(bits)] = uint8_t(n);
        out[size_t(bits | 0x8000)] = uint8_t(n | 128);
    }
    return out;
}

// Row and column of every byte of a matrix. `split` matrices hold 32 columns; the rest finish 16 columns first.
std::vector<Cell> byteOrder(size_t rows, size_t columns, bool split)
{
    size_t lane[32]; // which row the tensor cores keep in place n of 32
    for (size_t i = 0; i < 32; ++i)
        lane[2 * (i / 4) + (i & 1) + 16 * ((i & 3) / 2)] = i;
    std::vector<Cell> order(rows * columns);
    const size_t step = split ? 1024 : 512, pair = split ? 512 : 16 * rows;
    for (size_t r = 0; r < rows; ++r) {
        const size_t k = (r & ~size_t(31)) | lane[r & 31];
        for (size_t c = 0; c < columns; ++c)
            order.at(step * (k / 32) + pair * (c / 16) + 64 * (c % 8) + 16 * (k % 16 / 4) + 8 * (c / 8 % 2) + 4 * (k % 32 / 16) + k % 4) = {r, c};
    }
    return order;
}

enum class Kind { first, folded, encoder, middle, decoder, last, head };
struct Layer {
    Kind kind;
    size_t channels, heads, other;
};

Bytes model45(const Bytes &dll, size_t start, bool folded, size_t dither)
{
    std::vector<Layer> layers = {folded ? Layer{Kind::folded, 32, 0, 64} : Layer{Kind::first, 32, 2, 64}, {Kind::encoder, 64, 2, 96}, {Kind::encoder, 96, 4, 128}};
    layers.insert(layers.end(), 6, {Kind::middle, 128, 4, 0});
    layers.push_back({Kind::decoder, 96, 4, 128});
    layers.push_back({Kind::decoder, 64, 2, 96});
    layers.push_back(folded ? Layer{Kind::head, 32, 0, 64} : Layer{Kind::last, 32, 2, 64});

    const Halves data = halves(dll, start, 0x320000 / 2);
    const Bytes small = smallFloats();
    size_t place = 0;
    Bytes out;
    const auto take = [&](size_t n) {
        place += n;
        return place - n;
    };
    const auto matrix = [&](Bytes &to, size_t rows, size_t columns, const auto &source, bool split = false) {
        for (const Cell &cell : byteOrder(rows, columns, split)) {
            const size_t from = source(cell.row, cell.column);
            to.push_back(from == Nothing ? 0 : small[data.at(from)]);
        }
    };
    const auto vector = [&](Bytes &to, size_t from, size_t n) { put(to, part(data, from, n)); };
    for (const Layer &l : layers) {
        const size_t c = l.channels, heads = l.heads, other = l.other;
        Bytes layer, block;
        if (l.kind == Kind::first || l.kind == Kind::folded)
            append(layer, slice(dll, dither, 4096));
        if (l.kind == Kind::first) { // 20 inputs per pixel
            size_t weight = take(20 * 32), bias = take(32);
            matrix(layer, 32, 32, [&](size_t r, size_t x) { return r < 20 ? weight + x * 20 + r : Nothing; });
            vector(layer, bias, 32);
            weight = take(32 * 32), bias = take(32);
            matrix(layer, 32, 32, [&](size_t r, size_t x) { return weight + x * 32 + r; });
            vector(layer, bias, 32);
        }
        if (heads) {
            const size_t norm = take(c), qk = take(heads * 32 * c), v = take(heads * 32 * c), project = take(heads * 32 * c), projectBias = take(c),
                         tables = take(heads * 256), norm2 = take(c), expand = take(4 * c * c), expandBias = take(4 * c), contract = take(4 * c * c),
                         outBias = take(c);
            put(block, scaled(part(data, norm, c), std::sqrt(double(c))));
            for (size_t head = 0; head < heads; ++head) {
                for (size_t from : {qk, v})
                    matrix(block, c, 32, [&](size_t r, size_t x) { return from + (head * 32 + x) * c + r; }, true);
                const Halves table = scaled(part(data, tables + head * 256, 256), std::sqrt(8.0));
                Halves order(256);
                for (size_t i = 0; i < 16; ++i)
                    for (size_t j = 0; j < 16; ++j)
                        order[8 * (4 * (i % 8) + j % 8 / 2) + 2 * (i / 8 + 2 * (j / 8)) + j % 2] = table[i * 16 + j];
                put(block, order);
                matrix(block, 32, c, [&](size_t r, size_t x) { return project + (x * heads + head) * 32 + r; });
            }
            vector(block, projectBias, c);
            put(block, scaled(part(data, norm2, c), std::sqrt(double(c))));
            for (size_t chunk = 0; chunk < c / 8; ++chunk) {
                matrix(block, c, 32, [&](size_t r, size_t x) { return expand + (chunk * 32 + x) * c + r; });
                vector(block, expandBias + chunk * 32, 32);
                matrix(block, 32, c, [&](size_t r, size_t x) { return contract + x * 4 * c + chunk * 32 + r; });
                if (chunk == 0)
                    vector(block, outBias, c);
            }
        }
        if (l.kind == Kind::first || l.kind == Kind::encoder) {
            const size_t weight = take(4 * c * other), bias = take(other);
            append(layer, block);
            matrix(layer, 4 * c, other, [&](size_t r, size_t x) { return weight + x * 4 * c + r; });
            vector(layer, bias, other);
        } else if (l.kind == Kind::folded) { // the DLL's padding reads on into whatever follows, and nothing uses it
            const size_t weight = take(80 * other), bias = take(other);
            matrix(layer, 4 * c, other, [&](size_t r, size_t x) { return weight + x * 80 + r / 32 * 20 + r % 32; });
            vector(layer, bias, other);
        } else if (l.kind == Kind::middle) {
            append(layer, block);
        } else {
            if (l.kind == Kind::head)
                take(10944); // an unused layer
            const size_t weight = take(4 * c * other), bias = take(4 * c);
            matrix(layer, other, 4 * c, [&](size_t r, size_t x) { return weight + x * other + r; });
            vector(layer, bias, 4 * c);
            append(layer, block);
        }
        pad(layer, 256);
        append(out, layer);
    }
    return out;
}

// ---- Shaders ----

struct Source {
    fs::path path;
    std::string text;
};

void compile(const std::vector<Source> &sources, const fs::path &glslang)
{
    for (const Source &source : sources)
        fs::create_directories(source.path.parent_path());
    parallel(sources.size(), [&](size_t i) {
        const fs::path &path = sources[i].path;
        fs::path text = path, log = path;
        text.replace_extension(".comp");
        log.replace_extension(".log");
        writeFile(text, sources[i].text.data(), sources[i].text.size());
        const int code = run({usvk::store::text(glslang), "-V", "-g0", "--target-env", "vulkan1.3", "-S", "comp", "-o", usvk::store::text(path), usvk::store::text(text)}, log);
        if (code) {
            const Bytes said = readFile(log);
            throw Error(path.filename().string() + " does not compile: " + std::string(said.end() - ptrdiff_t(std::min<size_t>(said.size(), 300)), said.end()));
        }
        fs::remove(text);
        fs::remove(log);
        const Bytes data = readFile(path);
        Words words = toWords(data.data(), data.size());
        ptx::exactFloats(words);
        writeWords(path, words);
    });
}

class Kernels {
public:
    explicit Kernels(const Bytes &dll, const std::string &target = {})
    {
        for (std::string &text : ptx::modules(dll)) {
            const std::string name = ptx::firstEntry(text);
            if (!name.empty() && (target.empty() || ptx::hasTarget(text, target)))
                texts_.emplace(name, std::move(text));
        }
    }
    // The only one whose name has this start, or this start and one of these ends.
    ptx::Entry find(const std::string &start, const std::vector<std::string> &ends) const
    {
        const std::string *found = nullptr;
        int count = 0;
        for (const auto &[name, text] : texts_) {
            bool same = ends.empty() && !name.compare(0, start.size(), start);
            for (const std::string &end : ends)
                same = same || name == start + end;
            if (same) {
                found = &text;
                ++count;
            }
        }
        if (count != 1)
            throw Error("the DLL has " + std::to_string(count) + " shaders called " + start);
        return ptx::parse(*found);
    }

private:
    std::map<std::string, std::string> texts_;
};

// Threads, threads in a row, and the Vulkan format of the texture or image at each argument offset.
const struct {
    const char *name;
    uint32_t threads, width;
    std::map<int, int> formats;
} frameKernels[] = {
    {"InitMvecQualityMask", 256, 16, {{0, 97}, {8, 9}, {16, 83}}},
    {"DownsampleRGBAndEstimateUIFused", 256, 256, {{0, 37}, {16, 37}, {80, 97}, {96, 97}, {104, 76}, {112, 9}, {120, 97}, {128, 97}}},
    {"InputMvecProcessing", 256, 16, {{0, 103}, {32, 103}, {40, 100}, {88, 98}}},
    {"EstimatePrev2CurrScatter", 256, 16, {{0, 103}, {8, 98}, {24, 9}}},
    {"Prev2CurrUnpackPull", 256, 256, {{0, 103}, {8, 98}, {16, 9}, {32, 83}, {40, 9}}},
    {"Prev2CurrPullMiddle", 256, 256, {}},
    {"Prev2CurrPush", 256, 256, {}},
    {"Prev2CurrPushFine", 256, 256, {{0, 83}}},
    {"Scatter3d", 256, 16, {{0, 83}, {8, 9}}},
    {"DL1Net_Input", 256, 16, {{0, 97}, {8, 97}, {16, 9}, {24, 9}, {32, 83}, {40, 76}, {48, 76}, {56, 103}, {64, 83}, {72, 9}, {88, 9}, {96, 83}}},
    {"DL1Net_Output", 256, 16, {{16, 9}, {32, 9}, {40, 9}, {48, 83}, {56, 83}, {64, 76}}},
    {"EstimateIntermMvecsScatter", 324, 324, {{0, 103}, {8, 83}, {16, 98}, {24, 98}}},
    {"WarpBlendingWeights", 256, 16, {{16, 83}, {24, 83}, {48, 83}}},
    {"BlendCandidatesFGLite", 256, 16, {{0, 97}, {8, 97}, {16, 83}, {40, 83}, {128, 37}, {176, 97}, {208, 97}}}};

// The network: inputs, outputs, kernel size, and where the weights and biases are.
const size_t frameLayers[][5] = {
    {48, 32, 3, 0x1DE720, 0x1EC010}, {32, 64, 1, 0x1FC9E0, 0x1FEAD0}, {64, 128, 3, 0x1FF1E0, 0x2472D0}, {128, 128, 3, 0x28BD50, 0x31BE40},
    {128, 256, 3, 0x3AA300, 0x4CA3F0}, {256, 512, 1, 0x4E2160, 0x562250}, {512, 256, 1, 0x31F8F0, 0x39F9E0}, {256, 256, 1, 0x249D50, 0x289E40},
    {256, 128, 1, 0x577960, 0x597A50}, {128, 128, 1, 0x5A6490, 0x5B6580}, {128, 128, 1, 0x4D1160, 0x4E1250}, {128, 128, 1, 0x5C47E0, 0x5D48D0},
    {128, 64, 1, 0x5D57E0, 0x5DD8D0}, {64, 64, 1, 0x5E5290, 0x5E9380}, {64, 32, 1, 0x5EBEF0, 0x5EDFE0}, {32, 32, 1, 0x5DFB50, 0x5E0C40},
    {32, 16, 1, 0x5F5090, 0x5F5980}};

// The DLL keeps 8 outputs by 16 inputs together; network.comp wants 16 outputs in 4x4 matrices.
Bytes frameWeights(const Bytes &dll)
{
    Bytes out;
    for (const auto &[inputs, outputs, size, weights, biases] : frameLayers) {
        const size_t taps = size * size;
        const Halves source = halves(dll, weights, inputs * outputs * taps);
        Halves order;
        order.reserve(source.size());
        for (size_t group = 0; group < outputs; group += 16)
            for (size_t tap = 0; tap < taps; ++tap)
                for (size_t quad = 0; quad < inputs / 4; ++quad)
                    for (size_t b = 0; b < 4; ++b)
                        for (size_t column = 0; column < 4; ++column)
                            for (size_t row = 0; row < 4; ++row) {
                                const size_t output = group + b * 4 + row;
                                order.push_back(source.at((output / 8 * taps + tap) * 8 * inputs + output % 8 * 16 + quad / 4 * 128 + (quad & 1) * 8 +
                                                          (quad & 2) + (column & 1) + (column & 2) * 2));
                            }
        put(out, order);
        for (size_t group = 0; group < outputs / 16; ++group)
            append(out, slice(dll, biases + group * 512, 32));
        pad(out, 256);
    }
    return out;
}

} // namespace

void convertDlss(const Bytes &dll, const fs::path &out, const Paths &paths)
{
    const Kernels kernels(dll);
    std::vector<Source> sources;
    for (const char *depth : {"inv", "reg"})
        for (const std::string &name : {cat({"input_depth", depth, "_mvlo_hdr_v2"}), cat({"output_depth", depth, "_mvlo_hdr_max_v2"})})
            sources.push_back({out / "k" / (name + ".spv"), ptx::imageShader(kernels.find(cat({"hiluma_engine_", name, "_rel"}), {}))});
    for (const char *model : {"l", "m"}) {
        const std::string folded = *model == 'm' ? "_folded" : "";
        for (const auto &[name, source] : {std::pair<const char *, std::string>{"reconstruct_far", "rrlite_post_3_1_mvlo_hdr" + folded},
                                           {"filter", "rrlite_downsample_kernel_static_hdr"},
                                           {"reconstruct_near", "rrlite_post_3_2_mvlo_hdr" + folded}})
            sources.push_back({out / model / cat({name, ".spv"}), ptx::imageShader(kernels.find(source, {"", "_kernel"}))});
    }
    compile(sources, paths.glslang);
    writeFile(out / "k" / "tables.bin", tablesK());
    writeFile(out / "k" / "weights.bin", modelK(dll, 0x561340));
    writeFile(out / "l" / "weights.bin", model45(dll, 0x9A7510, false, 0x134290));
    writeFile(out / "m" / "weights.bin", model45(dll, 0xCBE570, true, 0x134290));
}

void convertDlssFrameGeneration(const Bytes &dll, const fs::path &out, const Paths &paths)
{
    const Kernels kernels(dll, "sm_120");
    std::vector<Source> sources;
    for (const auto &kernel : frameKernels)
        sources.push_back({out / "lite" / cat({kernel.name, ".spv"}),
                           ptx::imageShader(kernels.find(cat({"Kernel_", kernel.name}), {""}), kernel.width, kernel.threads, kernel.formats)});
    compile(sources, paths.glslang);
    writeFile(out / "lite" / "weights.bin", frameWeights(dll));
}

} // namespace setup
