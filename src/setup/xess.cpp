// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Intel's XeSS upscaler and frame generator, from the DLLs of XeSS SDK 3.0.2. Their shaders are DXIL, packed with
// Zstandard, and are known by the first 16 digits of their SHA-256.
#include "setup.hpp"

#include <map>
#include <memory>
#include <set>

#include "usvk_zstd_names.h"
#include "zstd.h"

namespace usvk::setup {
namespace {

Bytes unpackZstd(const uint8_t *data, size_t size, const Bytes &dictionary)
{
    const size_t frame = ZSTD_findFrameCompressedSize(data, size);
    const unsigned long long full = ZSTD_getFrameContentSize(data, size);
    if (ZSTD_isError(frame) || full > 1u << 28)
        throw Error("damaged compressed data");
    const std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx *)> context(ZSTD_createDCtx(), ZSTD_freeDCtx);
    Bytes out(static_cast<size_t>(full));
    if (ZSTD_decompress_usingDict(context.get(), out.data(), out.size(), data, frame, dictionary.data(), dictionary.size()) != full)
        throw Error("damaged compressed data");
    return out;
}

struct Dll {
    const Bytes &data;
    struct Section {
        uint32_t size, address, rawSize, start;
    };
    std::vector<Section> sections;

    explicit Dll(const Bytes &bytes) : data(bytes)
    {
        const uint32_t pe = read<uint32_t>(data, 60);
        const uint16_t count = read<uint16_t>(data, pe + 6), header = read<uint16_t>(data, pe + 20);
        for (size_t i = 0; i < count; ++i)
            sections.push_back(read<Section>(data, pe + 24 + header + 40 * i + 8));
        if (sections.empty())
            throw Error("the file is not laid out as expected");
        at(data, sections[0].start, sections[0].rawSize);
    }

    // Where an address is in the file, or 0.
    size_t offset(int64_t address) const
    {
        for (const Section &s : sections)
            if (address >= s.address && address < int64_t(s.address) + s.rawSize)
                return size_t(address) - s.address + s.start;
        return 0;
    }

    // Code builds a record for each shader: packed size, size, data, dictionary, its size and an id.
    std::map<std::string, Bytes> shaders(const std::set<std::string> &wanted) const
    {
        const uint8_t *code = &data[sections[0].start];
        const size_t size = sections[0].rawSize;
        const auto store = [&](size_t i) { return code[i] == 0xC7 && code[i + 1] == 0x44 && code[i + 2] == 0x24; };
        const auto load = [&](size_t i) {
            return !std::memcmp(code + i, "\x48\x8D\x05", 3) && !std::memcmp(code + i + 7, "\x48\x89\x44\x24", 4);
        };
        const auto value = [&](size_t i) { return read<uint32_t>(data, sections[0].start + i); };
        const auto target = [&](size_t i) { return offset(int64_t(sections[0].address) + int64_t(i) + 4 + int32_t(value(i))); };
        std::map<std::string, Bytes> found;
        std::map<size_t, Bytes> dictionaries;
        for (size_t i = 0; i + 56 <= size;) {
            if (!store(i) || !store(i + 8) || !load(i + 16) || !load(i + 28) || !store(i + 40) || !store(i + 48)) {
                ++i;
                continue;
            }
            const uint32_t packed = value(i + 4), full = value(i + 12), dictionarySize = value(i + 44);
            const size_t from = target(i + 19), dictionary = target(i + 31);
            i += 56;
            if (!from || !dictionary)
                continue;
            if (!dictionaries.count(dictionary)) {
                Bytes &made = dictionaries[dictionary];
                made = unpackZstd(&data[dictionary], data.size() - dictionary, {});
                if (made.size() != dictionarySize)
                    throw Error("unexpected shader dictionary");
            }
            Bytes frame = {0x28, 0xB5, 0x2F, 0xFD};
            append(frame, slice(data, from, packed));
            const Bytes shader = unpackZstd(frame.data(), frame.size(), dictionaries[dictionary]);
            const std::string key = sha256(shader).substr(0, 16);
            if (shader.size() == full && wanted.count(key)) {
                Bytes &whole = found[key];
                whole = {'D', 'X', 'B', 'C'};
                append(whole, shader);
            }
        }
        if (found.size() != wanted.size())
            throw Error("the DLL holds " + std::to_string(found.size()) + " of " + std::to_string(wanted.size()) + " expected shaders");
        return found;
    }

    // Small tables, which code writes to the stack byte by byte.
    std::vector<Bytes> tables(size_t first, size_t last) const
    {
        std::vector<Bytes> out;
        Bytes table;
        size_t end = 0;
        int64_t previous = -2;
        const auto finish = [&] {
            if (table.size() >= 16)
                out.push_back(table);
            table.clear();
        };
        for (size_t i = first; i + 5 <= last;) {
            const uint8_t *code = at(data, i, 8);
            int64_t place;
            size_t length;
            if (code[0] == 0xC6 && code[1] == 0x84 && code[2] == 0x24 && i + 8 <= last)
                place = read<uint32_t>(data, i + 3), length = 8;
            else if (code[0] == 0xC6 && code[1] == 0x44 && code[2] == 0x24)
                place = code[3], length = 5;
            else {
                ++i;
                continue;
            }
            if (i != end || place != previous + 1)
                finish();
            table.push_back(code[length - 1]);
            i = end = i + length;
            previous = place;
        }
        finish();
        return out;
    }
};

Bytes transpose(const Bytes &data, const std::vector<size_t> &shape, const std::vector<size_t> &order)
{
    std::vector<size_t> strides(shape.size(), 1), places{0};
    for (size_t axis = shape.size() - 1; axis--;)
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    for (size_t axis : order) {
        std::vector<size_t> next;
        next.reserve(places.size() * shape[axis]);
        for (size_t place : places)
            for (size_t i = 0; i < shape[axis]; ++i)
                next.push_back(place + i * strides[axis]);
        places = std::move(next);
    }
    Bytes out;
    out.reserve(places.size());
    for (size_t place : places)
        out.push_back(data.at(place));
    return out;
}

// Outputs x inputs x 9 taps, to groups of 16 outputs and 4x4 blocks.
Bytes blendWeights(const Bytes &data, size_t outputs)
{
    const size_t inputs = data.size() / 9 / outputs, blocks = std::max<size_t>(inputs / 16, 1);
    return transpose(data, {outputs / 16, 16, blocks, inputs / blocks / 4, 4, 9}, {0, 2, 5, 3, 1, 4});
}

Bytes widen(const Bytes &data)
{
    Bytes out(data.size() * 2);
    for (size_t i = 0; i + 2 <= data.size(); i += 2) {
        const int32_t value = read<int16_t>(data, i);
        std::memcpy(&out[i * 2], &value, 4);
    }
    return out;
}

// Inputs are stored 128 higher, which the bias takes back out.
Bytes forUnsignedInputs(const Bytes &biases, const Bytes &scales, const Bytes &weights)
{
    const size_t count = biases.size() / 4, size = weights.size() / count;
    Bytes out(count * 4);
    for (size_t i = 0; i < count; ++i) {
        int sum = 0;
        for (size_t k = 0; k < size; ++k)
            sum += int8_t(weights[i * size + k]);
        // Rounded after each step, as Intel's code does.
        const float product = float(double(read<float>(scales, i * 4)) * sum);
        const float value = float(double(read<float>(biases, i * 4)) + 128.0 * double(product));
        std::memcpy(&out[i * 4], &value, 4);
    }
    return out;
}

// Gives textures and read-only buffers bindings 0-15, outputs 16+, constants 32+ and samplers 48+.
Words shader(const Bytes &dxil, uint32_t constantRegister = 0, uint32_t constantWords = 0)
{
    Spirv spirv(dxilToSpirv(dxil, constantRegister, constantWords));
    std::map<uint32_t, const Words *> types;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> variables;
    std::set<uint32_t> readOnly;
    for (const Words &ins : spirv.code) {
        const uint32_t op = ins[0] & 0xFFFF;
        if (op == 25 || op == 26 || op == 32) // image, sampler, pointer
            types[ins[1]] = &ins;
        else if (op == 71 && ins[2] == 24) // NonWritable
            readOnly.insert(ins[1]);
        else if (op == 59)
            variables[ins[2]] = {types.at(ins[1])->at(3), ins[3]};
    }
    for (Words &ins : spirv.code) {
        if ((ins[0] & 0xFFFF) != 71 || ins[2] != 33 || !variables.count(ins[1]))
            continue;
        const auto [pointee, storage] = variables[ins[1]];
        if (storage == 2)
            ins[3] += 32;
        else if (storage == 12)
            ins[3] += readOnly.count(ins[1]) ? 0 : 16;
        else if ((types.at(pointee)->at(0) & 0xFFFF) == 26)
            ins[3] += 48;
        else if (types.at(pointee)->at(7) == 2)
            ins[3] += 16;
    }
    return spirv.words();
}

const std::pair<const char *, const char *> frameShaders[] = {
    {"luminance", "30547ffa52eb154c"}, {"coarse_down1", "5967af2e13c3a432"}, {"coarse_down2", "52e8be0b65b290f3"},
    {"coarse_a", "353eea934f9e3aa5"}, {"coarse_b", "9e8ea1076c158a32"}, {"coarse_up", "c325d40e95160417"},
    {"coarse_resize", "d94ff9002b058e21"}, {"coarse_expand", "1bc7cc7331286073"}, {"features", "c741c4ac1cdb7ca9"},
    {"fine_down1", "0259b6958cc8591b"}, {"fine_down2", "1f633a4fca323999"}, {"fine_a", "4c20b4b79174fac4"},
    {"fine_b", "6ff4695f5d869f04"}, {"fine_up", "607261022512bb85"}, {"flow", "74fbf30d2793684a"},
    {"splat", "bf0980b8fdd1f503"}, {"warp", "6da21ba0b4d18769"}, {"blend_down1", "0ac484f31ebe83c9"},
    {"blend_down2", "063f906a012c531f"}, {"blend_down3", "78db07bfd7e89431"}, {"blend_down4", "e9465e2c79b93d15"},
    {"blend_middle", "c6bb3af2108d6379"}, {"blend_up4", "84c45780712849ad"}, {"blend_mix4", "77c575de36591226"},
    {"blend_up3", "eac0c1351ba45668"}, {"blend_mix3", "f6abdf892670464d"}, {"blend_up", "085c060827e438e2"},
    {"blend_mix2", "2cd452d82f2da842"}, {"output", "b5ccfee1b750263e"}, {"splat_inverted", "bf34ed4d2addd357"},
    {"warp_inverted", "f593b67debb60005"}, {"warp_full", "8053749b30d6ee18"}, {"warp_full_inverted", "8053749b30d6ee18"}};

// Every table in the order the passes use them, which is also their order in the DLL.
Bytes frameWeights(const Dll &dll)
{
    const std::vector<Bytes> tables = dll.tables(0xC2EE8, 0xF00BD);
    size_t table = 0, place = 0x257270;
    Bytes out;
    const auto next = [&]() -> const Bytes & { return tables.at(table++); };
    const auto take = [&](size_t size) {
        place += size;
        return slice(dll.data, place - size, size);
    };
    const auto add = [&](std::initializer_list<Bytes> parts) {
        for (const Bytes &part : parts) {
            append(out, part);
            pad(out, 256);
        }
    };
    const auto motion = [&](size_t outer, size_t outputs, size_t inputs) {
        const Bytes second = widen(next()), first = next();
        add({transpose(take(outer * outputs * inputs * 576), {outer, outputs, 4, inputs, 4, 4, 9}, {0, 3, 1, 6, 4, 2, 5}), first, second});
    };
    const auto upsample = [&](size_t channels) {
        add({transpose(take(channels * 20), {5, 4, channels / 4, 4}, {2, 0, 1, 3})});
        add({next()});
    };
    const auto blend = [&](size_t outputs, size_t inputs, bool isUnsigned = false) {
        const Bytes weights = take(outputs * inputs * 9), scales = next();
        Bytes biases = next();
        if (isUnsigned)
            biases = forUnsignedInputs(biases, scales, weights);
        add({blendWeights(weights, outputs), scales, biases});
    };

    { // Three inputs and 112 outputs, padded to four and 128.
        Bytes second = widen(next()), first = next(), padded;
        const Bytes weights = take(3024);
        for (size_t i = 0; i < 3024; i += 27) {
            append(padded, slice(weights, i, 27));
            padded.resize(padded.size() + 9);
        }
        padded.resize(4608);
        first.resize(512);
        second.resize(512);
        add({transpose(padded, {32, 4, 4, 9}, {0, 3, 1, 2}), first, second});
    }
    motion(28, 2, 7);
    for (int i = 0; i < 6; ++i)
        motion(28, 2, 14);
    upsample(224);
    {
        const Bytes second = widen(next()), first = next();
        add({transpose(take(2304), {8, 4, 2, 4, 9}, {0, 4, 2, 1, 3}), first, second});
    }
    motion(4, 4, 2);
    for (int i = 0; i < 6; ++i)
        motion(4, 4, 4);
    upsample(64);
    { // The warp's own small layer: 16 rows of 76 bytes, each read together with the start of the next.
        Bytes weights = take(1216), rows;
        const Bytes scales = next(), biases = next();
        weights.resize(1220);
        for (size_t row = 0; row < 16; ++row)
            append(rows, slice(weights, 76 * row, 80));
        add({transpose(rows, {16, 20, 4}, {1, 0, 2}), scales, forUnsignedInputs(biases, scales, rows)});
    }
    add({slice(dll.data, 0xF41650, 1024)});
    blend(16, 16, true);
    for (const auto &layer : {std::pair<size_t, size_t>{32, 16}, {64, 32}, {128, 64}, {64, 128}, {64, 64}, {32, 64}, {32, 32}, {16, 32}, {16, 16}, {16, 16}})
        blend(layer.first, layer.second);
    const Bytes output = take(320);
    blend(16, 16);
    const Bytes scales = next(), biases = next();
    add({output, scales, biases});
    return out;
}

// First, last, then the twelve layers, each with the register and size in words of its constants.
struct UpscalerShader {
    const char *key;
    uint32_t constants, words;
};
const UpscalerShader upscalerShaders[] = {
    {"b3e2831dedcc0606", 0, 28}, {"df92d5b1c1bb9b54", 3, 20}, {"e0e4e342662e7a44", 0, 4}, {"d4199c755d804101", 0, 4},
    {"c683eb9e49d8ee4f", 0, 4}, {"80c7dbcb104e3510", 0, 4}, {"44fc10315bbc074b", 0, 4}, {"4077830db57034cd", 0, 4},
    {"5e8e2d9aabb63ede", 0, 4}, {"23ea6204f29027de", 0, 4}, {"5abe975bda776101", 0, 4}, {"e05ac5dd5c11f96c", 0, 4},
    {"8b7a3ae4814c4821", 0, 4}, {"84d0cc8e6baea770", 0, 4}};
const struct {
    size_t outputs, inputs, scales, biases;
} upscalerLayers[] = {
    {16, 16, 0x354F20, 0x3D9810}, {32, 16, 0x354F60, 0x3D9850}, {64, 32, 0x354FE0, 0x3D98D0}, {128, 64, 0x3550E0, 0x3D99D0},
    {64, 128, 0x3552E0, 0x3D9BD0}, {64, 64, 0x3553E0, 0x354BD0}, {32, 64, 0x3554E0, 0x354CD0}, {32, 32, 0x355560, 0x354D50},
    {16, 32, 0x3555E0, 0x354DD0}, {16, 16, 0x355620, 0x354E10}, {16, 16, 0x355660, 0x354E50}, {16, 16, 0x3556F0, 0x354EE0}};

} // namespace

void convertXessFrameGeneration(const Bytes &data, const fs::path &out)
{
    fs::create_directories(out);
    const Dll dll(data);
    std::set<std::string> wanted;
    for (const auto &entry : frameShaders)
        wanted.insert(entry.second);
    const std::map<std::string, Bytes> found = dll.shaders(wanted);
    parallel(std::size(frameShaders), [&](size_t i) {
        writeWords(out / cat({frameShaders[i].first, ".spv"}), shader(found.at(frameShaders[i].second)));
    });
    writeFile(out / "weights.bin", frameWeights(dll));
}

void convertXess(const Bytes &data, const fs::path &out)
{
    fs::create_directories(out);
    const Dll dll(data);
    std::set<std::string> wanted;
    for (const UpscalerShader &entry : upscalerShaders)
        wanted.insert(entry.key);
    const std::map<std::string, Bytes> found = dll.shaders(wanted);
    std::vector<Bytes> shaders(std::size(upscalerShaders)), parts;
    parallel(shaders.size(), [&](size_t i) {
        const UpscalerShader &entry = upscalerShaders[i];
        const Words words = shader(found.at(entry.key), entry.constants, entry.words);
        shaders[i].resize(words.size() * 4);
        std::memcpy(shaders[i].data(), words.data(), shaders[i].size());
    });
    parts = {shaders[0], shaders[1]};
    size_t place = 0x39CAD0;
    for (size_t i = 0; i < std::size(upscalerLayers); ++i) {
        const auto &layer = upscalerLayers[i];
        const Bytes weights = slice(data, place, layer.outputs * layer.inputs * 9);
        place += weights.size();
        const Bytes scales = slice(data, layer.scales, layer.outputs * 4);
        Bytes biases = slice(data, layer.biases, layer.outputs * 4);
        if (i == 0)
            biases = forUnsignedInputs(biases, scales, weights);
        for (Bytes part : {shaders[2 + i], blendWeights(weights, layer.outputs), scales, biases})
            parts.push_back(std::move(part));
    }
    const size_t last[][3] = {{place, 16, 512}, {0x3556A0, 4, 256}, {0x354E90, 4, 256}};
    for (const auto &[start, size, padded] : last) {
        Bytes part = transpose(slice(data, start, 20 * size), {5, 2, 2, size}, {2, 1, 0, 3});
        part.resize(padded);
        parts.push_back(std::move(part));
    }

    Bytes model = {'X', 'E', 'S', 'S', 'V', 'K', '1', 0}, body;
    const auto put = [&](auto value) {
        const uint8_t *from = reinterpret_cast<const uint8_t *>(&value);
        model.insert(model.end(), from, from + sizeof(value));
    };
    put(uint32_t(2));
    put(uint32_t(parts.size()));
    const size_t header = 16 + 24 * parts.size();
    for (const Bytes &part : parts) {
        while ((header + body.size()) % 16)
            body.push_back(0);
        put(uint64_t(header + body.size()));
        put(uint64_t(part.size()));
        put(crc32(part));
        put(uint32_t(0));
        append(body, part);
    }
    append(model, body);
    writeFile(out / "xess-quality-1.xessvk", model);
}

} // namespace usvk::setup
