// Copyright (C) 2026 mochizuki0323 (https://gitlab.com/mochizuki0323/DLSSNR-AMD) and Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// The two DLSS 5 models, from the weights in nvngx_dlssnr.dll. The DLL keeps matrices of 8-bit floats
// in the order NVIDIA's tensor cores read them; the model files hold them as rows. The DLL is only read, never run, and
// a model is written only if every tensor has the checksum of the tested one.
//
// Weights are kept in slices of 512 bytes: 16 outputs by 32 inputs, as two fragments of 8 outputs that alternate every
// 8 bytes. What differs between layers is the order of the slices.
#include "setup.hpp"

#include <map>
#include <algorithm>
#include <functional>

namespace usvk::setup {
namespace {

struct Layer {
    int block, layer;
    const char *type;
    size_t inputs, outputs;
};
struct Tensor {
    const char *name, *sha256;
};
#include "dlss5_models.inc"

using Files = std::map<std::string, Bytes>;

// `inner` slices of outputs, then the inputs, then the remaining outputs.
Bytes rows(const Bytes &record, size_t base, size_t outputs, size_t inputs, size_t inner)
{
    at(record, base, outputs * inputs);
    Bytes out(outputs * inputs);
    const size_t perInput = 512 * inner, perOuter = perInput * (inputs / 32);
    for (size_t tile = 0; tile < outputs / 16; ++tile)
        for (size_t group = 0; group < inputs / 32; ++group) {
            const size_t slice = base + tile % inner * 512 + group * perInput + tile / inner * perOuter;
            for (size_t output = 0; output < 16; ++output)
                for (size_t input = 0; input < 32; ++input)
                    out[(tile * 16 + output) * inputs + group * 32 + input] =
                        record[slice + (4 * (output % 8) + input % 8 / 2) * 16 + output / 8 * 8 + 2 * (input / 8) + input % 2];
        }
    return out;
}

struct Region {
    const char *name;
    size_t size, outputs = 0, inputs = 0, inner = 0; // no outputs: copied as it is
};

void unpackRegions(Files &files, const std::string &folder, const std::string &name, const Bytes &record, const std::vector<Region> &regions)
{
    size_t place = 0;
    for (const Region &region : regions) {
        if (region.name)
            files[cat({folder, "/", name, ".", region.name, ".bin"})] =
                region.outputs ? rows(record, place, region.outputs, region.inputs, region.inner) : slice(record, place, region.size);
        place += region.size;
    }
    // Some records end with unused bytes.
    if (place > record.size())
        throw Error(name + " is not laid out as expected");
}

Region matrix(const char *name, size_t outputs, size_t inputs, size_t inner = 0)
{
    return {name, outputs * inputs, outputs, inputs, inner ? inner : outputs / 16};
}

std::vector<Region> swinRegions(size_t c, size_t inputs, size_t outputs)
{
    const size_t heads = c / 32, h = 4 * c;
    std::vector<Region> regions;
    if (heads == 1) {
        regions = {matrix("mlp_expand", h, c), matrix("mlp_contract", c, h)};
    } else {
        regions = {matrix("mlp_expand", h, c, h / heads / 16), matrix("mlp_mid", c, h / heads, c / heads / 16), matrix("mlp_contract", c, c)};
    }
    if (outputs < inputs)
        regions.push_back(matrix("resample", outputs, inputs));
    regions.push_back({"residual_scale", 2 * c + 32});
    if (outputs < inputs)
        regions.push_back({"upsample_gain", c == 32 ? 2 * c : 2 * c - 32});
    regions.push_back(matrix("qkv", 3 * c, c));
    regions.push_back({"attn_pos_bias", heads * 8192});
    regions.push_back({"scalars_b", std::max<size_t>(16, 4 * heads)});
    regions.push_back(matrix("attn_out_proj", c, c));
    regions.push_back({"attn_residual_scale", outputs > inputs ? 2 * c : 2 * c + 16});
    if (outputs > inputs) {
        regions.push_back(matrix("resample", outputs, inputs));
        if (c == 32)
            regions.push_back({"tail", 16});
    }
    return regions;
}

const std::map<std::string, std::vector<Region>> &splitRegions()
{
    static const std::vector<Region> projection = {matrix("weight", 512, 512), {"skip_weight", 1024}};
    static const std::map<std::string, std::vector<Region>> regions = {
        {"CCSplitSwin16HFfwd", {matrix("ffwd_a", 512, 512), matrix("ffwd_b", 512, 512)}},
        {"CCSplitSwin16HFfwdProj", projection},
        {"CCSplitSwin16HProj", projection},
        {"CCSplitSwin16HProjPool", projection},
        {"CCSplitSwin16HQKVAttn", {matrix("qkv", 1536, 512), {"attn_pos_bias", 131072}, {"tail", 64}}},
        {"CCSplitSwin16HFinalHead", {matrix("weight", 1024, 512), {"tail", 16}}},
        {"CCDecInputUpsample", {matrix("weight", 512, 1024), {"skip_weight", 1024}}}};
    return regions;
}

const std::map<std::string, std::vector<Region>> &vitRegions()
{
    static const std::map<std::string, std::vector<Region>> regions = {
        {"CCVit1DFfnExpand", {matrix("weight", 4096, 1024)}},
        {"CCVit1DFfnContract", {matrix("weight", 1024, 4096), {"skip_weight", 2048}}},
        {"CCVit1DProjection", {matrix("weight", 1024, 1024), {"skip_weight", 2048}}}};
    return regions;
}

// Queries, keys and values alternate in tiles of 1024 bytes.
void unpackQkv(Files &files, const std::string &name, const Bytes &record)
{
    constexpr size_t n = 1024;
    const std::string start = "unpacked-vit/" + name + ".";
    at(record, 128, 3 * n * n);
    files[start + "header.bin"] = slice(record, 0, 128);
    for (size_t which = 0; which < 3; ++which) {
        Bytes &out = files[cat({start, std::string(1, "qkv"[which]), ".bin"})];
        out.resize(n * n);
        for (size_t r = 0; r < n; ++r)
            for (size_t k = 0; k < n; ++k) {
                const size_t place = (k & 1) | (k >> 1 & 1) << 4 | (k >> 2 & 1) << 5 | (k >> 3 & 1) << 1 | (k >> 4 & 1) << 2 | (r & 1) << 6 |
                                     (r >> 1 & 1) << 7 | (r >> 2 & 1) << 8 | (r >> 3 & 1) << 3 | (r >> 4 & 1) << 9;
                out[r * n + k] = record[128 + (3 * (r >> 5 | k >> 5 << 5) + which) * 1024 + place];
            }
    }
}

struct Model {
    const char *file, *resource;
    std::vector<Layer> layers;
    std::vector<Tensor> tensors;
};

void add(Files &files, const Layer &layer, const std::string &name, const Bytes &record)
{
    constexpr size_t c = 32;
    const std::string type = layer.type;
    files["inventory/weights/" + name + ".bin"] = record;
    if (type == "CCTinlayoutFusedPreBlockSwin1H") {
        unpackRegions(files, "unpacked-preblock", name, record,
                      {matrix("mlp_expand", 4 * c, c), matrix("mlp_contract", c, 4 * c), {nullptr, 16}, {"input_lift", 1024}, {"residual_scale", 80},
                       matrix("qkv", 3 * c, c), {"attn_pos_bias", 8192}, {"scalars_b", 16}, matrix("attn_out_proj", c, c), {"attn_residual_scale", 80}});
    } else if (type == "CCTinlayoutFusedPostBlockSwin1H") {
        unpackRegions(files, "unpacked-postblock", name, record,
                      {matrix("mlp_expand", 4 * c, c), matrix("mlp_contract", c, 4 * c), {nullptr, 16}, {"residual_scale", 64}, {"main_gain", 64},
                       {"skip_gain", 64}, matrix("qkv", 3 * c, c), {"attn_pos_bias", 8192}, {"scalars_b", 16}, matrix("attn_out_proj", c, c),
                       {"attn_residual_scale", 80}, {"out_project", 1024}});
        // 16-bit floats, 16 outputs by 32 inputs.
        Bytes &project = files["unpacked-postblock/" + name + ".out_project.bin"];
        const Bytes packed = project;
        for (size_t n = 0; n < 16; ++n)
            for (size_t k = 0; k < 32; ++k)
                std::memcpy(&project[2 * (n * 32 + k)], &packed[2 * (k / 16 * 256 + 32 * (n % 8) + 8 * (k % 8 / 2) + 4 * (n / 8) + k % 2 + 2 * (k % 16 / 8))], 2);
    } else if (!type.compare(0, 20, "CCTinlayoutFusedSwin")) {
        unpackRegions(files, "unpacked", name, record, swinRegions(std::min(layer.inputs, layer.outputs), layer.inputs, layer.outputs));
    } else if (type == "CCVit1DQKV") {
        unpackQkv(files, name, record);
    } else if (splitRegions().count(type)) {
        unpackRegions(files, "unpacked-splitswin", name, record, splitRegions().at(type));
    } else if (vitRegions().count(type)) {
        unpackRegions(files, "unpacked-vit", name, record, vitRegions().at(type));
    }
}

// The weight resource with this name, by walking the DLL's resource tree.
Bytes resource(const Bytes &dll, const std::string &wanted)
{
    const size_t pe = read<uint32_t>(dll, 60), optional = pe + 24, optionalSize = read<uint16_t>(dll, pe + 20);
    const uint32_t root = read<uint32_t>(dll, optional + 128);
    const auto offset = [&](uint32_t address) -> size_t {
        for (size_t i = 0; i < read<uint16_t>(dll, pe + 6); ++i) {
            const size_t section = optional + optionalSize + 40 * i;
            const uint32_t start = read<uint32_t>(dll, section + 12), size = read<uint32_t>(dll, section + 16);
            if (address >= start && address - start < size)
                return address - start + read<uint32_t>(dll, section + 20);
        }
        throw Error("the file is not laid out as expected");
    };
    const size_t tree = offset(root);
    Bytes found;
    const std::function<void(size_t, bool, int)> walk = [&](size_t node, bool inside, int depth) {
        if (depth > 8)
            throw Error("the file is not laid out as expected");
        const size_t count = size_t(read<uint16_t>(dll, tree + node + 12)) + read<uint16_t>(dll, tree + node + 14);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t name = read<uint32_t>(dll, tree + node + 16 + 8 * i), child = read<uint32_t>(dll, tree + node + 20 + 8 * i);
            bool here = inside;
            if (name >> 31) {
                const size_t text = tree + (name & 0x7FFFFFFF);
                here = here || read<uint16_t>(dll, text) == wanted.size();
                for (size_t k = 0; here && !inside && k < wanted.size(); ++k)
                    here = read<uint16_t>(dll, text + 2 + 2 * k) == uint16_t(wanted[k]);
            }
            if (child >> 31)
                walk(child & 0x7FFFFFFF, here, depth + 1);
            else if (here && found.empty())
                found = slice(dll, offset(read<uint32_t>(dll, tree + child)), read<uint32_t>(dll, tree + child + 4));
        }
    };
    walk(0, false, 0);
    if (found.empty())
        throw Error("the DLL has no " + wanted);
    return found;
}

// Name and data of each record.
std::map<std::string, Bytes> records(const Bytes &weights)
{
    std::map<std::string, Bytes> out;
    if (read<uint64_t>(weights, 0) != weights.size())
        throw Error("the weights are not laid out as expected");
    for (size_t place = 8; place < weights.size();) {
        const size_t length = size_t(read<uint64_t>(weights, place));
        const std::string name(reinterpret_cast<const char *>(at(weights, place + 8, length)), length);
        place += 8 + length;
        const size_t size = size_t(read<uint64_t>(weights, place));
        out[name] = slice(weights, place + 28, size_t(read<uint64_t>(weights, place + 16)));
        at(weights, place + 8, size);
        place += 8 + size;
    }
    return out;
}

} // namespace

int convertDlss5(const Bytes &dll, const fs::path &out, bool check)
{
    std::vector<Model> models = {{"CC_SILVER_AARDWOLD.bin", "WEIGHTS_HT", {std::begin(silverLayers), std::end(silverLayers)}, {std::begin(silverTensors), std::end(silverTensors)}}};
    const std::string sum = sha256(dll);
    if (sum != "e16bcf15e16e13f527491cdf7845b2fe6521a738d8f7c9c721866a8496e1fc8e") // 310.8.0 has only the first
        models.push_back({"CC_SMALL_FP8.bin", "WEIGHTS_CC_SMALL_FP8", {std::begin(smallLayers), std::end(smallLayers)}, {std::begin(smallTensors), std::end(smallTensors)}});
    fs::create_directories(out);
    for (const Model &model : models) {
        const std::map<std::string, Bytes> found = records(resource(dll, model.resource));
        std::vector<std::pair<const Layer *, Bytes>> work;
        std::vector<Files> parts;
        for (const Layer &layer : model.layers) {
            const auto record = found.find("block" + std::to_string(layer.block) + ".layer" + std::to_string(layer.layer) + ".layer");
            if (record != found.end())
                work.emplace_back(&layer, record->second);
        }
        parts.resize(work.size());
        parallel(work.size(), [&](size_t i) {
            add(parts[i], *work[i].first, "block" + std::to_string(work[i].first->block) + ".layer" + std::to_string(work[i].first->layer) + ".layer", work[i].second);
        });
        Files files;
        for (const auto &record : found)
            files["inventory/weights/" + record.first + ".bin"] = record.second;
        for (Files &part : parts)
            files.merge(part);

        // "NRMODEL1", the number of tensors, 0, then the length, name, place and size of each.
        size_t header = 16;
        for (const Tensor &tensor : model.tensors) {
            if (!files.count(tensor.name))
                throw Error(cat({"the DLL has no ", tensor.name}));
            header += 20 + std::strlen(tensor.name);
        }
        if (check)
            parallel(model.tensors.size(), [&](size_t i) {
                if (sha256(files.at(model.tensors[i].name)) != model.tensors[i].sha256)
                    throw Error(cat({model.tensors[i].name, " differs from the tested model"}));
            });
        Bytes index = {'N', 'R', 'M', 'O', 'D', 'E', 'L', '1'}, body;
        const auto put = [&](auto value) {
            const uint8_t *from = reinterpret_cast<const uint8_t *>(&value);
            index.insert(index.end(), from, from + sizeof(value));
        };
        put(uint32_t(model.tensors.size()));
        put(uint32_t(0));
        const size_t start = (header + 255) / 256 * 256;
        for (const Tensor &tensor : model.tensors) {
            const Bytes &data = files.at(tensor.name);
            pad(body, 256);
            put(uint32_t(std::strlen(tensor.name)));
            index.insert(index.end(), tensor.name, tensor.name + std::strlen(tensor.name));
            put(uint64_t(start + body.size()));
            put(uint64_t(data.size()));
            append(body, data);
        }
        index.resize(start);
        append(index, body);
        writeFile(out / model.file, index);
    }
    return int(models.size());
}

} // namespace usvk::setup
