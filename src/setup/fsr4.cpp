// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// AMD's FSR 4.1.2 upscaler and FSR 4 frame generator, whose DLLs already hold SPIR-V. What is changed:
//   - 16-bit float images become 32-bit ones, as Vulkan requires (VUID-StandaloneSpirv-OpTypeImage-04656);
//   - the entry point becomes "main" and bindings move to the places usvk_fsr4_provider.c uses;
//   - the frame generator's 64-bit sampled image is read as two 32-bit channels, integer gathers use a nearest
//     sampler, and storage images lose their format so that they can be any swapchain-compatible one.
#include "setup.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>

namespace usvk::setup {
namespace {

enum Op : uint32_t {
    OpName = 5, OpExtension = 10, OpEntryPoint = 15, OpCapability = 17, OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23,
    OpTypeImage = 25, OpTypeSampler = 26, OpTypeSampledImage = 27, OpTypePointer = 32, OpTypeFunction = 33, OpConstant = 43,
    OpFunction = 54, OpFunctionEnd = 56, OpVariable = 59, OpLoad = 61, OpDecorate = 71, OpCompositeConstruct = 80,
    OpCompositeExtract = 81, OpSampledImage = 86, OpImageSampleImplicitLod = 87, OpImageFetch = 95, OpImageRead = 98,
    OpImageWrite = 99, OpUConvert = 113, OpFConvert = 115, OpShiftLeftLogical = 196, OpBitwiseOr = 197,
};
constexpr uint32_t Binding = 33, DescriptorSet = 34;

uint32_t op(const Words &ins) { return ins[0] & 0xFFFF; }

Words make(uint32_t operation, std::initializer_list<uint32_t> operands)
{
    Words ins{uint32_t(operands.size() + 1) << 16 | operation};
    ins.insert(ins.end(), operands);
    return ins;
}

bool hasResult(uint32_t operation)
{
    static const std::set<uint32_t> without = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
        37, 38, 39, 48, 55, 56, 60, 62, 63, 71, 72, 73, 74, 75, 99, 224, 225, 245, 246, 247, 248, 249, 250, 252, 253, 254, 255};
    return !without.count(operation);
}

void widenHalfImages(Spirv &spirv)
{
    std::set<uint32_t> halves;
    uint32_t real = 0;
    for (const Words &ins : spirv.code)
        if (op(ins) == OpTypeFloat && ins.size() == 3) {
            if (ins[2] == 16)
                halves.insert(ins[1]);
            else if (ins[2] == 32)
                real = ins[1];
        }
    const bool used = std::any_of(spirv.code.begin(), spirv.code.end(), [&](const Words &ins) {
        return op(ins) == OpTypeImage && ins.size() >= 9 && halves.count(ins[2]);
    });
    if (!used || !real)
        return;

    uint32_t next = spirv.header[3];
    std::vector<Words> added;
    std::map<uint32_t, uint32_t> wide, vectors, valueTypes, aliases;
    for (uint32_t half : halves)
        wide[half] = real;
    for (const Words &ins : spirv.code)
        if (op(ins) == OpTypeVector && ins[2] == real)
            vectors.emplace(ins[3], ins[1]);
    for (const Words &ins : spirv.code)
        if (op(ins) == OpTypeVector && halves.count(ins[2])) {
            const auto [it, isNew] = vectors.emplace(ins[3], next);
            if (isNew)
                added.push_back(make(OpTypeVector, {next++, real, ins[3]}));
            wide[ins[1]] = it->second;
        }
    for (const Words &ins : spirv.code)
        if (hasResult(op(ins)) && ins.size() >= 3 && wide.count(ins[1]))
            valueTypes[ins[2]] = ins[1];

    const auto resolve = [&](uint32_t &id) {
        const auto it = aliases.find(id);
        if (it != aliases.end())
            id = it->second;
    };
    // Two types may now be the same one, which SPIR-V forbids: keep the first.
    std::vector<const Words *> kept;
    for (Words &ins : spirv.code) {
        if (op(ins) == OpTypeImage && ins.size() >= 9) {
            if (halves.count(ins[2]))
                ins[2] = real;
        } else if (op(ins) == OpTypeSampledImage) {
            resolve(ins[2]);
        } else if (op(ins) == OpTypePointer) {
            resolve(ins[3]);
        } else {
            continue;
        }
        const auto same = std::find_if(kept.begin(), kept.end(), [&](const Words *other) {
            return (*other)[0] == ins[0] && std::equal(other->begin() + 2, other->end(), ins.begin() + 2);
        });
        if (same != kept.end())
            aliases[ins[1]] = (**same)[1];
        else
            kept.push_back(&ins);
    }
    for (Words &ins : spirv.code) {
        if (hasResult(op(ins)) && ins.size() >= 3)
            resolve(ins[1]);
        if ((op(ins) == OpName || op(ins) == OpDecorate) && ins.size() >= 3)
            resolve(ins[1]);
        if (op(ins) == OpTypeFunction)
            for (size_t i = 2; i < ins.size(); ++i)
                resolve(ins[i]);
    }

    std::vector<Words> out;
    bool declared = false;
    for (Words &ins : spirv.code) {
        const uint32_t o = op(ins);
        if ((o == OpTypeImage || o == OpTypeSampledImage || o == OpTypePointer) && aliases.count(ins[1]))
            continue;
        if (o == OpFunction && !declared) {
            out.insert(out.end(), added.begin(), added.end());
            declared = true;
        }
        if (o >= OpImageSampleImplicitLod && o <= OpImageRead && ins.size() >= 4 && wide.count(ins[1])) {
            const uint32_t type = ins[1], result = ins[2], value = next++;
            ins[1] = wide[type];
            ins[2] = value;
            out.push_back(ins);
            out.push_back(make(OpFConvert, {type, result, value}));
            continue;
        }
        if (o == OpImageWrite && ins.size() >= 4 && valueTypes.count(ins[3])) {
            const uint32_t value = next++;
            out.push_back(make(OpFConvert, {wide[valueTypes[ins[3]]], value, ins[3]}));
            ins[3] = value;
        }
        out.push_back(ins);
    }
    spirv.code = std::move(out);
    spirv.header[3] = next;
}

// Direct3D lets a shader write three components to an image of four.
void writeFourComponents(Spirv &spirv)
{
    const auto find = [&](auto test, size_t result) -> std::optional<uint32_t> {
        for (const Words &ins : spirv.code)
            if (test(ins))
                return ins[result];
        return std::nullopt;
    };
    if (!find([](const Words &i) { return op(i) == OpImageWrite; }, 0))
        return;
    const auto real = find([](const Words &i) { return op(i) == OpTypeFloat && i[2] == 32; }, 1);
    if (!real)
        return;
    const auto three = find([&](const Words &i) { return op(i) == OpTypeVector && i[2] == *real && i[3] == 3; }, 1);
    if (!three)
        return;
    uint32_t next = spirv.header[3];
    std::vector<Words> added, out;
    auto four = find([&](const Words &i) { return op(i) == OpTypeVector && i[2] == *real && i[3] == 4; }, 1);
    if (!four) {
        four = next++;
        added.push_back(make(OpTypeVector, {*four, *real, 4}));
    }
    auto one = find([&](const Words &i) { return op(i) == OpConstant && i[1] == *real && i[3] == 0x3F800000; }, 2);
    if (!one) {
        one = next++;
        added.push_back(make(OpConstant, {*real, *one, 0x3F800000}));
    }
    std::map<uint32_t, uint32_t> types;
    for (const Words &ins : spirv.code)
        if (hasResult(op(ins)) && ins.size() >= 3)
            types[ins[2]] = ins[1];
    bool declared = false;
    for (Words &ins : spirv.code) {
        if (op(ins) == OpFunction && !declared) {
            out.insert(out.end(), added.begin(), added.end());
            declared = true;
        }
        if (op(ins) == OpImageWrite && ins.size() >= 4) {
            const auto type = types.find(ins[3]);
            if (type != types.end() && type->second == *three) {
                for (uint32_t i = 0; i < 3; ++i)
                    out.push_back(make(OpCompositeExtract, {*real, next + i, ins[3], i}));
                out.push_back(make(OpCompositeConstruct, {*four, next + 3, next, next + 1, next + 2, *one}));
                ins[3] = next + 3;
                next += 4;
            }
        }
        out.push_back(ins);
    }
    spirv.code = std::move(out);
    spirv.header[3] = next;
}

void renameEntryPoint(Spirv &spirv)
{
    for (Words &ins : spirv.code) {
        if (op(ins) != OpEntryPoint || ins.size() < 4)
            continue;
        size_t end = 3;
        while (end < ins.size()) {
            const uint32_t w = ins[end++];
            if (!(w & 0xFF) || !(w & 0xFF00) || !(w & 0xFF0000) || !(w & 0xFF000000))
                break;
        }
        Words renamed{0, ins[1], ins[2], 0x6E69616D, 0}; // "main"
        renamed.insert(renamed.end(), ins.begin() + ptrdiff_t(end), ins.end());
        renamed[0] = uint32_t(renamed.size()) << 16 | OpEntryPoint;
        ins = std::move(renamed);
    }
}

enum class Kind { pre, model, post, rcas, exposure };

uint32_t moved(uint32_t binding, Kind kind)
{
    const bool output = binding >= 128 && binding <= 140;
    switch (kind) {
    case Kind::model:
        return binding == 21 ? 1 : binding == 141 ? 2 : binding == 256 ? 4 : binding; // weights, scratch, tensor sizes
    case Kind::pre:
    case Kind::post:
        return binding == 17                       ? 6 // exposure
               : binding == 21                     ? 33 // weights
               : binding == 141                    ? 32 // scratch
               : output                            ? binding - 128 + 21
               : binding == 256 || binding == 257  ? 43 // constants
               : binding == 320                    ? 35 // history sampler
                                                   : binding;
    case Kind::exposure:
        return output ? binding - 128 + 21 : binding == 256 ? 43 : binding;
    case Kind::rcas:
        return binding == 17 ? 6 : binding == 11 ? 32 : binding == 0 ? 43 : binding;
    }
    return binding;
}

struct Place {
    size_t offset, size;
};
struct Model {
    const char *name;
    int passes;
    Place weights[2]; // for every preset, and for "ultraperf"
    const Place *shaders[2][3];
};
#include "fsr412_places.inc"

Words upscalerShader(const Bytes &dll, Place place, Kind kind)
{
    const uint8_t *data = at(dll, place.offset, place.size);
    Bytes unpacked;
    size_t size = place.size;
    if (size >= 8 && !std::memcmp(data, "FXZF", 4)) {
        unpacked = inflateZlib(data + 8, size - 8, read<uint32_t>(dll, place.offset + 4));
        data = unpacked.data();
        size = unpacked.size();
    }
    Spirv spirv(toWords(data, size));
    widenHalfImages(spirv);
    writeFourComponents(spirv);
    renameEntryPoint(spirv);
    for (Words &ins : spirv.code) {
        if (op(ins) == OpDecorate && ins.size() == 4 && ins[2] == Binding)
            ins[3] = moved(ins[3], kind);
        // The recurrent state is the only Rgba32f image, and the one we give it is RGBA8.
        if ((kind == Kind::pre || kind == Kind::post) && op(ins) == OpTypeImage && ins[7] == 2 && ins[8] == 1)
            ins[8] = 4;
    }
    return spirv.words();
}

} // namespace

Spirv::Spirv(const Words &words)
{
    if (words.size() < 5 || words[0] != 0x07230203)
        throw Error("damaged SPIR-V");
    std::copy_n(words.begin(), 5, header);
    for (size_t i = 5; i < words.size();) {
        const size_t length = words[i] >> 16;
        if (!length || length > words.size() - i)
            throw Error("damaged SPIR-V");
        code.emplace_back(words.begin() + ptrdiff_t(i), words.begin() + ptrdiff_t(i + length));
        i += length;
    }
}

Words Spirv::words() const
{
    Words out(header, header + 5);
    for (const Words &ins : code)
        out.insert(out.end(), ins.begin(), ins.end());
    return out;
}

void convertFsr4(const Bytes &dll, const fs::path &out)
{
    fs::create_directories(out);
    static const char *const presets[] = {"native", "quality", "balanced", "performance", "drs", "ultraperf"};
    static const char *const tiers[] = {"1080", "2160", "4320"};
    struct Job {
        Place place;
        Kind kind;
        std::vector<fs::path> paths;
    };
    std::map<std::pair<size_t, Kind>, Job> jobs;
    std::map<size_t, Job> weights;
    for (const Model &model : models)
        for (int p = 0; p < 6; ++p) {
            const int own = p == 5;
            const std::string start = cat({"fsr4_model_412_", model.name, "_", presets[p], "_"});
            Job &bin = weights[model.weights[own].offset];
            bin.place = model.weights[own];
            bin.paths.push_back(out / (start + "initializers.bin"));
            for (int t = 0; t < 3; ++t)
                for (int i = 0; i < model.passes; ++i) {
                    const Place place = model.shaders[own][t][i];
                    const Kind kind = i == 0 ? Kind::pre : i == model.passes - 1 ? Kind::post : Kind::model;
                    const std::string name = i == 0 ? "pre" : i == model.passes - 1 ? "post" : "pass" + std::to_string(i);
                    Job &job = jobs[{place.offset, kind}];
                    job.place = place;
                    job.kind = kind;
                    job.paths.push_back(out / cat({start, tiers[t], "_", name, ".spv"}));
                }
        }
    jobs[{rcas.offset, Kind::rcas}] = {rcas, Kind::rcas, {out / "rcas_412.spv", out / "rcas.spv"}};
    jobs[{autoExposure.offset, Kind::exposure}] = {autoExposure, Kind::exposure, {out / "spd_auto_exposure_412.spv", out / "spd_auto_exposure.spv"}};

    // Most presets share their files, so the repeats are links: a full set is 2 GB otherwise.
    const auto store = [](const Job &job, const void *data, size_t size) {
        writeFile(job.paths[0], data, size);
        for (size_t i = 1; i < job.paths.size(); ++i) {
            std::error_code error;
            fs::create_hard_link(job.paths[0], job.paths[i], error);
            if (error)
                writeFile(job.paths[i], data, size);
        }
    };
    for (const auto &entry : weights)
        store(entry.second, at(dll, entry.second.place.offset, entry.second.place.size), entry.second.place.size);
    std::vector<const Job *> list;
    for (const auto &entry : jobs)
        list.push_back(&entry.second);
    parallel(list.size(), [&](size_t i) {
        const Words words = upscalerShader(dll, list[i]->place, list[i]->kind);
        store(*list[i], words.data(), words.size() * 4);
    });
}

// ---- Frame generation ----

namespace {

void dropImageFormats(Spirv &spirv)
{
    constexpr uint32_t WriteWithoutFormat = 56;
    bool changed = false, has = false;
    for (Words &ins : spirv.code) {
        if (op(ins) == OpTypeImage && ins.size() >= 9 && ins[7] == 2 && (ins[8] == 1 || ins[8] == 2 || ins[8] == 4 || ins[8] == 12)) {
            ins[8] = 0;
            changed = true;
        }
        has = has || (op(ins) == OpCapability && ins[1] == WriteWithoutFormat);
    }
    if (!changed || has)
        return;
    const auto first = std::find_if(spirv.code.begin(), spirv.code.end(), [](const Words &ins) { return op(ins) == OpCapability; });
    if (first != spirv.code.end())
        spirv.code.insert(first + 1, make(OpCapability, {WriteWithoutFormat}));
}

void readLongImagesAsPairs(Spirv &spirv)
{
    constexpr uint32_t Int64ImageCapability = 5016;
    std::optional<uint32_t> word, whole, four, thirtyTwo;
    for (const Words &ins : spirv.code)
        if (op(ins) == OpTypeInt && ins[3] == 0) {
            if (ins[2] == 32 && !word)
                word = ins[1];
            else if (ins[2] == 64 && !whole)
                whole = ins[1];
        }
    if (!word || !whole)
        return;
    std::set<uint32_t> images, pointers, variables, loaded;
    bool others = false;
    for (const Words &ins : spirv.code) {
        if (op(ins) == OpTypeImage && ins.size() >= 9 && ins[2] == *whole) {
            if (ins[7] == 1)
                images.insert(ins[1]);
            else
                others = true;
        } else if (op(ins) == OpTypeVector && ins[2] == *word && ins[3] == 4 && !four) {
            four = ins[1];
        } else if (op(ins) == OpConstant && ins.size() >= 5 && ins[1] == *whole && ins[3] == 32 && ins[4] == 0 && !thirtyTwo) {
            thirtyTwo = ins[2];
        }
    }
    if (images.empty())
        return;
    for (const Words &ins : spirv.code) {
        if (op(ins) == OpTypePointer && images.count(ins[3]))
            pointers.insert(ins[1]);
        else if (op(ins) == OpVariable && pointers.count(ins[1]))
            variables.insert(ins[2]);
        else if (op(ins) == OpLoad && variables.count(ins[3]))
            loaded.insert(ins[2]);
    }
    uint32_t next = spirv.header[3];
    std::vector<Words> added, out;
    if (!four) {
        four = next++;
        added.push_back(make(OpTypeVector, {*four, *word, 4}));
    }
    if (!thirtyTwo) {
        thirtyTwo = next++;
        added.push_back(make(OpConstant, {*whole, *thirtyTwo, 32, 0}));
    }
    bool declared = false;
    for (size_t i = 0; i < spirv.code.size(); ++i) {
        Words &ins = spirv.code[i];
        if (!others) {
            if (op(ins) == OpCapability && ins[1] == Int64ImageCapability)
                continue;
            if (op(ins) == OpExtension && std::string(reinterpret_cast<const char *>(&ins[1])) == "SPV_EXT_shader_image_int64")
                continue;
        }
        if (op(ins) == OpTypeImage && images.count(ins[1]))
            ins[2] = *word;
        if (op(ins) == OpFunction && !declared) {
            out.insert(out.end(), added.begin(), added.end());
            declared = true;
        }
        const Words *after = i + 1 < spirv.code.size() ? &spirv.code[i + 1] : nullptr;
        if (op(ins) == OpImageFetch && ins.size() >= 5 && loaded.count(ins[3]) && after && op(*after) == OpCompositeExtract &&
            after->size() == 5 && (*after)[3] == ins[2] && (*after)[4] == 0) {
            const uint32_t n = next;
            next += 6;
            ins[1] = *four;
            ins[2] = n;
            out.push_back(ins);
            out.push_back(make(OpCompositeExtract, {*word, n + 1, n, 0}));
            out.push_back(make(OpCompositeExtract, {*word, n + 2, n, 1}));
            out.push_back(make(OpUConvert, {*whole, n + 3, n + 1}));
            out.push_back(make(OpUConvert, {*whole, n + 4, n + 2}));
            out.push_back(make(OpShiftLeftLogical, {*whole, n + 5, n + 4, *thirtyTwo}));
            out.push_back(make(OpBitwiseOr, {*whole, (*after)[2], n + 3, n + 5}));
            ++i;
            continue;
        }
        out.push_back(ins);
    }
    spirv.code = std::move(out);
    spirv.header[3] = next;
}

void gatherIntegersNearest(Spirv &spirv)
{
    std::optional<uint32_t> word, sampler, pointer, linear;
    for (const Words &ins : spirv.code) {
        if (op(ins) == OpTypeInt && ins[2] == 32 && ins[3] == 0 && !word)
            word = ins[1];
        else if (op(ins) == OpTypeSampler && !sampler)
            sampler = ins[1];
    }
    if (!word || !sampler)
        return;
    std::set<uint32_t> images, sampled;
    for (const Words &ins : spirv.code) {
        if (op(ins) == OpTypeImage && ins.size() >= 9 && ins[2] == *word && ins[7] == 1)
            images.insert(ins[1]);
        else if (op(ins) == OpTypePointer && ins[2] == 0 && ins[3] == *sampler)
            pointer = ins[1];
    }
    if (images.empty() || !pointer)
        return;
    bool used = false;
    for (const Words &ins : spirv.code)
        if (op(ins) == OpTypeSampledImage && images.count(ins[2]))
            sampled.insert(ins[1]);
    for (const Words &ins : spirv.code) {
        used = used || (op(ins) == OpSampledImage && sampled.count(ins[1]));
        if (op(ins) == OpVariable && ins[1] == *pointer && ins[3] == 0 && !linear)
            linear = ins[2];
    }
    if (!used || !linear)
        return;
    uint32_t next = spirv.header[3];
    const uint32_t nearest = next++;
    std::vector<Words> out;
    bool decorated = false, declared = false;
    for (Words &ins : spirv.code) {
        if (op(ins) == OpEntryPoint) {
            ins.push_back(nearest);
            ins[0] = uint32_t(ins.size()) << 16 | OpEntryPoint;
        }
        if (op(ins) == OpSampledImage && sampled.count(ins[1])) {
            out.push_back(make(OpLoad, {*sampler, next, nearest}));
            ins[4] = next++;
        }
        out.push_back(ins);
        if (!decorated && op(ins) == OpDecorate && ins.size() >= 4 && ins[1] == *linear && ins[2] == Binding) {
            out.push_back(make(OpDecorate, {nearest, DescriptorSet, 0}));
            out.push_back(make(OpDecorate, {nearest, Binding, 321}));
            decorated = true;
        } else if (!declared && op(ins) == OpVariable && ins[2] == *linear) {
            out.push_back(make(OpVariable, {*pointer, nearest, 0}));
            declared = true;
        }
    }
    spirv.code = std::move(out);
    spirv.header[3] = next;
}

} // namespace

void convertFsr4FrameGeneration(const Bytes &dll, const fs::path &out)
{
    fs::create_directories(out);
    writeFile(out / "mlfg_initializers.bin", at(dll, 0xDF74B0, 0xA29D80), 0xA29D80);

    struct Job {
        std::string name;
        size_t offset, size;
    };
    std::vector<Job> jobs = {{"dilate_00", 0x21B8B00, 9008}, {"dilate_01", 0x21BBBC0, 4232}, {"dilate_10", 0x21BF0F0, 9064},
                             {"compute_fwd_mv", 0x21BCCA0, 5004}, {"splatting64", 0x21BE070, 4204}};
    // The network's passes are found by the names of their entry points.
    std::map<std::string, Job> passes;
    constexpr size_t start = 0x118400, end = start + 0x21D5000;
    at(dll, start, end - start);
    const auto word = [&](size_t offset) { return read<uint32_t>(dll, offset); };
    for (size_t i = start; i + 20 < end; i += 4) {
        if (word(i) != 0x07230203 || word(i + 4) < 0x10000 || word(i + 4) > 0x10600)
            continue;
        std::string name;
        for (size_t place = i + 20; place + 4 <= end;) {
            const uint32_t w = word(place), length = (w >> 16) * 4;
            if (!length || place + length > end || w == 0x07230203)
                break;
            if ((w & 0xFFFF) == OpEntryPoint && length >= 16) {
                name.assign(reinterpret_cast<const char *>(&dll[place + 12]), length - 12);
                name.resize(std::min(name.size(), name.find('\0')));
            } else if ((w & 0xFFFF) == OpFunctionEnd && (place + length + 4 > end || (word(place + length) & 0xFFFF) != OpFunction)) {
                if (name.size() > 12 && (!name.compare(0, 12, "mlfi_4k_pass") || !name.compare(0, 12, "mlfi_8k_pass"))) {
                    const std::string number = name.substr(12);
                    name = name.substr(0, 12) + std::string(number.size() < 3 ? 3 - number.size() : 0, '0') + number;
                    passes[name] = {name, i, place + length - i};
                }
                break;
            }
            place += length;
        }
    }
    if (passes.size() != 382)
        throw Error("the DLL does not hold the expected 382 network passes");
    for (const auto &pass : passes)
        jobs.push_back(pass.second);
    parallel(jobs.size(), [&](size_t i) {
        Spirv spirv(toWords(at(dll, jobs[i].offset, jobs[i].size), jobs[i].size));
        renameEntryPoint(spirv);
        dropImageFormats(spirv);
        widenHalfImages(spirv);
        readLongImagesAsPairs(spirv);
        gatherIntegersNearest(spirv);
        writeWords(out / (jobs[i].name + ".spv"), spirv.words());
    });
}

} // namespace usvk::setup
