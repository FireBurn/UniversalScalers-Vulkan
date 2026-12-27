/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * NVIDIA DLSS 4 model K: input shader, eleven windowed attention layers and
 * output shader, driven with the same argument blocks NGX builds.
 */

#include "internal/usvk_dlss4.h"
#include "internal/usvk_backend_common.h"
#include "internal/usvk_native.h"
#include "shaders/dlss4_exposure_spv.h"
#include "shaders/dlss4_layer_small_spv.h"
#include "shaders/dlss4_layer_spv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <new>
#include <string>
#include <vector>

using namespace usvk;

namespace {

constexpr uint32_t kLayers = USVK_DLSS4_LAYERS;
constexpr uint32_t kStages = kLayers + 2;
constexpr uint32_t kInputStage = 0;
constexpr uint32_t kOutputStage = kStages - 1;
constexpr uint32_t kArgumentStride = 512;
constexpr uint32_t kInputTextures = 8;
constexpr uint32_t kOutputTextures = 7;
constexpr uint32_t kOutputSurfaces = 4;
constexpr uint32_t kWeightBytes = USVK_DLSS4_WEIGHT_BYTES;
constexpr uint32_t kTableBytes = 32768;
constexpr uint32_t kTableCount = 16;
constexpr float kExposureKey = 0.219512f;
constexpr float kDefaultSharpness = 1.37f;

const char *const kLayerNames[kLayers] = {
    "enc0", "enc1", "enc2", "enc3", "enc4", "dec5", "dec4", "dec3", "dec2", "dec1", "dec0"
};
/* Work buffer sizes per token of the network grid, before the fixed parts scale away. */
constexpr uint64_t kBufferABytesPerToken = 80;
constexpr uint64_t kBufferBBytesPerToken = 96;

void putRect(uint8_t *block, uint32_t offset, uint32_t width, uint32_t height)
{
    put(block, offset, 0u);
    put(block, offset + 4, 0u);
    put(block, offset + 8, width - 1u);
    put(block, offset + 12, height - 1u);
}

} // namespace

struct UsVkDlss4Context : usvk::Device {
    UsVkExtent2D output{};
    UsVkExtent2D tokens{};
    uint32_t slots = 0;
    uint32_t evaluation = 0;
    bool initialised = false;
    bool matrices = false; /* cooperative-matrix layers instead of shaders/dlss4/layer.comp */
    uint32_t weightOffsets[kLayers] = {};

    Buffer work[3];
    Buffer weights;
    Buffer staging;
    Buffer arguments;
    Image history[2];
    Image luma[2];
    Image feature[2];
    Image exposure[2];

    VkSampler linear = VK_NULL_HANDLE;
    VkSampler nearest = VK_NULL_HANDLE;
    VkDescriptorSetLayout inputLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout outputLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout exposureLayout = VK_NULL_HANDLE;
    VkPipelineLayout inputPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout layerPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout outputPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout exposurePipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipelines[kStages] = {};
    VkPipeline exposurePipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> inputSets;
    std::vector<VkDescriptorSet> outputSets;
    std::vector<VkDescriptorSet> exposureSets;
};

namespace {

void recordFirstUse(UsVkDlss4Context *c, VkCommandBuffer cmd)
{
    const VkBufferCopy copy{0, 0, kWeightBytes + VkDeviceSize(kTableBytes) * kTableCount};
    vkCmdCopyBuffer(cmd, c->staging.buffer, c->weights.buffer, 1, &copy);

    usvk::clearImages(cmd, {&c->history[0], &c->history[1], &c->luma[0], &c->luma[1],
        &c->feature[0], &c->feature[1], &c->exposure[0], &c->exposure[1]});
}

void fillInputArguments(const UsVkDlss4Context *c, const UsVkUpscalerDispatchDesc *d, bool reset, uint8_t *block)
{
    const float outW = float(c->output.width), outH = float(c->output.height);
    const float ratioX = float(d->renderSize.width) * (1.0f / outW);
    const float ratioY = float(d->renderSize.height) * (1.0f / outH);
    const float invPre = 1.0f / (d->preExposure > 0.0f ? d->preExposure : 1.0f);
    const float mvX = d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x : float(d->renderSize.width);
    const float mvY = d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y : float(d->renderSize.height);

    put2(block, 8, mvX / ratioX, mvY / ratioY);
    put2(block, 24, d->jitterOffset.x, d->jitterOffset.y);
    put(block, 32, reset ? 1u : 0u);
    put2(block, 40, ratioX, ratioY);
    put2(block, 48, 0.5f, 0.5f);
    put(block, 60, UINT32_MAX);
    put(block, 64, c->tokens.width);
    for (uint32_t offset : {72u, 88u, 104u})
        putRect(block, offset, d->renderSize.width, d->renderSize.height);
    put2(block, 120, 1.0f / float((c->output.width + 15u) & ~15u), 1.0f / float((c->output.height + 15u) & ~15u));
    put2(block, 128, 1.0f / float(c->tokens.width * 4u), 1.0f / float(c->tokens.height * 4u));
    put2(block, 136, 1.0f / outW, 1.0f / outH);
    put(block, 144, 1.0f);
    put(block, 148, 1.0f);
    put(block, 152, 1.0f);
    put(block, 156, invPre);
    put(block, 160, 0.0001f);
    put(block, 164, 0.2f);
    put(block, 240, c->work[0].address);
}

void fillOutputArguments(const UsVkDlss4Context *c, const UsVkUpscalerDispatchDesc *d, bool reset, uint8_t *block)
{
    const float outW = float(c->output.width), outH = float(c->output.height);
    const float ratioX = float(d->renderSize.width) * (1.0f / outW);
    const float ratioY = float(d->renderSize.height) * (1.0f / outH);
    const float invPre = 1.0f / (d->preExposure > 0.0f ? d->preExposure : 1.0f);
    const float mvX = d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x : float(d->renderSize.width);
    const float mvY = d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y : float(d->renderSize.height);
    const float paddedX = 1.0f / float((c->output.width + 15u) & ~15u);
    const float paddedY = 1.0f / float((c->output.height + 15u) & ~15u);

    put2(block, 0, mvX / ratioX, mvY / ratioY);
    put2(block, 16, d->jitterOffset.x - 0.5f, d->jitterOffset.y - 0.5f);
    put(block, 32, reset ? 1u : 0u);
    put2(block, 40, ratioX, ratioY);
    put2(block, 48, 0.5f * ratioX, 0.5f * ratioY);
    put2(block, 56, ratioX, ratioY);
    put2(block, 64, 0.5f, 0.5f);
    put(block, 76, UINT32_MAX);
    put(block, 80, c->tokens.width);
    put(block, 84, c->tokens.height);
    putRect(block, 96, d->renderSize.width, d->renderSize.height);
    putRect(block, 112, d->renderSize.width, d->renderSize.height);
    put(block, 136, c->output.width);
    put(block, 140, c->output.height);
    put2(block, 144, paddedX, paddedY);
    put2(block, 152, 1.0f / outW, 1.0f / outH);
    put2(block, 160, 1.0f, 1.0f);
    put(block, 168, invPre);
    put(block, 172, kDefaultSharpness);
    put(block, 176, 0.02f);
    put(block, 180, 0.0200042724609375f);
    /* binary16 pairs: blend thresholds, table scale and sub-pixel confidence slopes */
    put(block, 184, 0x3C2B291Fu);
    put(block, 188, uint16_t(0x4800));
    const float slopes[2] = {-16.0f / ratioX, -16.0f / ratioY};
    for (uint32_t i = 0; i < 2; ++i) {
        int exponent;
        const float mantissa = std::frexp(-slopes[i], &exponent);
        const uint32_t half = uint32_t(exponent + 14) << 10;
        put(block, 190 + 2 * i, uint16_t(0x8000u | (half + uint32_t(std::lround((mantissa * 2.0f - 1.0f) * 1024.0f)))));
    }
    putRect(block, 208, d->renderSize.width, d->renderSize.height);
    put(block, 272, c->work[0].address);
    put(block, 280, c->weights.address + kWeightBytes +
        kTableBytes * usvkDlss4GetReconstructionTable(d->renderSize, c->output));
}

void fillLayerArguments(const UsVkDlss4Context *c, const UsVkDlss4Layer *layers, uint32_t index, uint8_t *block)
{
    const uint64_t tokens = uint64_t(c->tokens.width) * c->tokens.height;
    const uint64_t a = c->work[0].address, b = c->work[1].address, s = c->work[2].address;
    /* Skip tensors follow the merged output that shares their buffer. */
    const uint64_t skip[5] = {
        s + tokens / 1024 * 320, a + tokens * 8, b + tokens * 3, a + tokens, b + tokens / 256 * 80
    };
    struct Route { uint64_t input, skip, output; };
    const Route routes[kLayers] = {
        {a, skip[0], b}, {b, skip[1], a}, {a, skip[2], b}, {b, skip[3], a}, {a, skip[4], b},
        {b, 0, s},
        {s, skip[4], a}, {a, skip[3], b}, {b, skip[2], a}, {a, skip[1], b}, {b, skip[0], a}
    };
    const Route &r = routes[index];
    if (!c->matrices) {
        /* Argument block of shaders/dlss4/layer.comp. */
        put(block, 0, r.input);
        put(block, 8, r.skip);
        put(block, 16, r.output);
        put(block, 24, r.skip);
        put(block, 32, c->weights.address + c->weightOffsets[index]);
        put(block, 40, layers[index].width);
        put(block, 44, layers[index].height);
        put(block, 48, layers[index].shiftX);
        put(block, 52, layers[index].shiftY);
        return;
    }
    put(block, 0, layers[index].width);
    put(block, 4, layers[index].height);
    put(block, 8, r.input);
    put(block, 24, r.output);
    if (index < 5) {
        put(block, 32, r.skip);
        if (index == 0)
            put(block, 48, r.skip);
    } else if (index > 5) {
        put(block, 16, r.skip);
        put(block, 40, index == kLayers - 1 ? b + tokens * 32 : r.output);
    }
    put(block, 56, layers[index].shiftX);
    put(block, 60, layers[index].shiftY);
    put(block, 64, c->weights.address + usvkDlss4WeightOffsets[index]);
    put(block, 164, 1.0f);
}

bool readAsset(const UsVkAssetLoader *loader, const std::string &name, std::vector<uint8_t> *out)
{
    uint8_t *bytes = nullptr;
    size_t size = 0;
    if (!usvkAssetLoaderReadBinary(loader, (USVK_DLSS4_ASSET_DIR + name).c_str(), &bytes, &size))
        return false;
    out->assign(bytes, bytes + size);
    usvkAssetLoaderFreeBinary(loader, bytes);
    return true;
}

UsVkResult createContext(
    UsVkDlss4Context *c,
    const UsVkUpscalerCreateInfo *info,
    const UsVkGpuCapabilities *caps,
    std::string *reason)
{
    if (!caps->supportsDlss4) {
        *reason = "DLSS 4 needs FP16, 16-bit storage, Int64 and buffer addresses";
        return USVK_ERROR_INCOMPATIBLE_DEVICE;
    }
    if (info->maxOutputExtent.width < 256u || info->maxOutputExtent.height < 256u ||
        info->maxOutputExtent.width > 8192u || info->maxOutputExtent.height > 8192u) {
        *reason = "DLSS 4 output must be 256 to 8192 pixels on each side";
        return USVK_ERROR_UNSUPPORTED;
    }

    c->physicalDevice = info->physicalDevice;
    c->device = info->device;
    c->output = info->maxOutputExtent;
    UsVkDlss4Layer layers[kLayers];
    usvkDlss4GetLayers(c->output, 0, layers);
    c->tokens = {layers[0].width, layers[0].height};
    c->slots = std::max(info->frameSlots, 2u) + 1u;

    c->matrices = supportsLayerMatrices(info->instance, info->physicalDevice, caps);
    const bool inverted = (info->flags & USVK_UPSCALER_FLAG_INVERTED_DEPTH) != 0u;
    const std::string depth = inverted ? "depthinv" : "depthreg";
    std::vector<uint8_t> weights, tables;
    std::array<std::vector<uint8_t>, kStages> shaders;
    std::array<std::string, kStages> names;
    names[kInputStage] = "input_" + depth + "_mvlo_hdr_v2.spv";
    names[kOutputStage] = "output_" + depth + "_mvlo_hdr_max_v2.spv";
    /* The matrix versions of the layers are optional. */
    for (uint32_t i = 0; i < kLayers && c->matrices; ++i)
        c->matrices = readAsset(info->assetLoader, std::string(kLayerNames[i]) + "_coop.spv", &shaders[i + 1]);
    std::string missing;
    if (!readAsset(info->assetLoader, "weights.bin", &weights))
        missing = "weights.bin";
    else if (!readAsset(info->assetLoader, "tables.bin", &tables))
        missing = "tables.bin";
    for (uint32_t i : {kInputStage, kOutputStage}) {
        if (!missing.empty())
            break;
        if (!readAsset(info->assetLoader, names[i], &shaders[i]))
            missing = names[i];
    }
    if (!missing.empty()) {
        *reason = "Missing " USVK_DLSS4_ASSET_DIR + missing;
        return USVK_ERROR_MISSING_ASSETS;
    }
    if (weights.size() != kWeightBytes || tables.size() != size_t(kTableBytes) * kTableCount) {
        *reason = "DLSS 4 weights or tables have the wrong size";
        return USVK_ERROR_MISSING_ASSETS;
    }

    *reason = "DLSS 4 could not create its Vulkan resources";
    const uint64_t tokens = uint64_t(c->tokens.width) * c->tokens.height;
    const VkDeviceSize modelBytes = weights.size() + tables.size();
    if (!createBuffer(c, tokens * kBufferABytesPerToken, false, &c->work[0]) ||
        !createBuffer(c, tokens * kBufferBBytesPerToken, false, &c->work[1]) ||
        !createBuffer(c, tokens * 64u + tokens / 1024u * 320u, false, &c->work[2]) ||
        !createBuffer(c, modelBytes, false, &c->weights) ||
        !createBuffer(c, modelBytes, true, &c->staging) ||
        !createBuffer(c, VkDeviceSize(kArgumentStride) * kStages * c->slots, true, &c->arguments))
        return USVK_ERROR_OUT_OF_MEMORY;
    if (c->matrices)
        std::memcpy(c->staging.mapped, weights.data(), weights.size());
    else
        usvkDlss4PackWeights(weights.data(), c->staging.mapped, c->weightOffsets);
    std::memcpy(static_cast<uint8_t *>(c->staging.mapped) + weights.size(), tables.data(), tables.size());

    const uint32_t paddedW = (c->output.width + 15u) & ~15u, paddedH = (c->output.height + 15u) & ~15u;
    for (uint32_t i = 0; i < 2; ++i) {
        if (!createImage(c, paddedW, paddedH, VK_FORMAT_R16G16B16A16_SFLOAT, &c->history[i]) ||
            !createImage(c, paddedW * 2u, paddedH * 2u, VK_FORMAT_R16_SFLOAT, &c->luma[i]) ||
            !createImage(c, c->tokens.width, c->tokens.height, VK_FORMAT_R16G16B16A16_SFLOAT, &c->feature[i]) ||
            !createImage(c, 1u, 1u, VK_FORMAT_R32_SFLOAT, &c->exposure[i]))
            return USVK_ERROR_OUT_OF_MEMORY;
    }

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->nearest) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->linear) != VK_SUCCESS ||
        !createSetLayout(c->device, kInputTextures, 0, &c->inputLayout) ||
        !createSetLayout(c->device, kOutputTextures, kOutputSurfaces, &c->outputLayout) ||
        !createSetLayout(c->device, 1, 1, &c->exposureLayout) ||
        !createPipelineLayout(c->device, c->inputLayout, 8, &c->inputPipelineLayout) ||
        !createPipelineLayout(c->device, VK_NULL_HANDLE, 8, &c->layerPipelineLayout) ||
        !createPipelineLayout(c->device, c->outputLayout, 8, &c->outputPipelineLayout) ||
        !createPipelineLayout(c->device, c->exposureLayout, 16, &c->exposurePipelineLayout))
        return USVK_ERROR_VULKAN;

    const VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (kInputTextures + kOutputTextures + 1u) * c->slots},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (kOutputSurfaces + 1u) * c->slots}
    };
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 3u * c->slots;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(c->device, &pool, nullptr, &c->pool) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;
    const auto allocate = [c](VkDescriptorSetLayout layout, std::vector<VkDescriptorSet> *sets) {
        const std::vector<VkDescriptorSetLayout> layouts(c->slots, layout);
        sets->resize(c->slots);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = c->pool;
        alloc.descriptorSetCount = c->slots;
        alloc.pSetLayouts = layouts.data();
        return vkAllocateDescriptorSets(c->device, &alloc, sets->data()) == VK_SUCCESS;
    };
    if (!allocate(c->inputLayout, &c->inputSets) || !allocate(c->outputLayout, &c->outputSets) ||
        !allocate(c->exposureLayout, &c->exposureSets))
        return USVK_ERROR_VULKAN;

    c->exposurePipeline = createPipeline(c->device, kDlss4ExposureSpirv, sizeof(kDlss4ExposureSpirv),
        c->exposurePipelineLayout, false);
    std::array<std::future<VkPipeline>, kStages> pending;
    for (uint32_t i = 0; i < kStages; ++i) {
        const VkPipelineLayout layout = i == kInputStage ? c->inputPipelineLayout
            : i == kOutputStage ? c->outputPipelineLayout : c->layerPipelineLayout;
        const bool layer = i != kInputStage && i != kOutputStage;
        const bool own = layer && !c->matrices, small = caps->needsSmallShaders;
        std::vector<uint32_t> constants(own ? 6u : 0u);
        if (own)
            usvkDlss4GetLayerConstants(i - 1, constants.data());
        pending[i] = std::async(std::launch::async, createPipeline, c->device,
            !own ? shaders[i].data() : small ? static_cast<const void *>(kDlss4LayerSmallSpirv) : kDlss4LayerSpirv,
            !own ? shaders[i].size() : small ? sizeof(kDlss4LayerSmallSpirv) : sizeof(kDlss4LayerSpirv), layout, layer && !own, constants);
    }
    bool ready = c->exposurePipeline != VK_NULL_HANDLE;
    for (uint32_t i = 0; i < kStages; ++i) {
        c->pipelines[i] = pending[i].get();
        ready = ready && c->pipelines[i] != VK_NULL_HANDLE;
    }
    if (!ready) {
        *reason = "DLSS 4 shaders failed to compile on this driver";
        return USVK_ERROR_VULKAN;
    }
    *reason = c->matrices ? "DLSS 4 model K active (cooperative matrix)" : "DLSS 4 model K active";
    return USVK_OK;
}

} // namespace

void usvkDlss4GetLayers(UsVkExtent2D output, uint32_t frame, UsVkDlss4Layer outLayers[USVK_DLSS4_LAYERS])
{
    /* The deepest layer's window moves every frame; each layer above follows the one below it. */
    static const uint8_t cycle[8][2] = {{0, 2}, {5, 6}, {4, 0}, {1, 4}, {7, 5}, {2, 1}, {3, 7}, {6, 3}};
    const uint32_t width = std::max(256u, ((output.width + 3u) / 4u + 31u) & ~31u);
    const uint32_t height = std::max(256u, ((output.height + 3u) / 4u + 31u) & ~31u);
    uint32_t x = cycle[frame % 8u][0], y = cycle[frame % 8u][1];
    for (uint32_t depth = 0; depth <= 5; ++depth) {
        UsVkDlss4Layer layer;
        layer.width = width >> (5u - depth);
        layer.height = height >> (5u - depth);
        layer.shiftX = x;
        layer.shiftY = y;
        layer.groupsX = (layer.width + layer.shiftX + 7u) / 8u;
        layer.groupsY = (layer.height + layer.shiftY + 7u) / 8u;
        outLayers[5 - depth] = outLayers[5 + depth] = layer;
        if (depth < 2) {
            x = (2u * x + 4u) & 7u;
            y = (2u * y + 4u) & 7u;
        } else {
            x = y = 4u;
        }
    }
}

uint32_t usvkDlss4GetReconstructionTable(UsVkExtent2D render, UsVkExtent2D output)
{
    /* Tables sit on a grid of upscaling ratios from 0.5 in steps of 3/28; only even ones are used. */
    const double ratio = std::sqrt(double(output.width) * output.height / (double(render.width) * render.height));
    const double pair = std::floor((ratio - 0.5) * 14.0 / 3.0 + 0.5);
    return 2u * uint32_t(std::min(std::max(pair, 0.0), 7.0));
}

UsVkResult usvkDlss4Create(
    const UsVkUpscalerCreateInfo *info,
    const UsVkGpuCapabilities *caps,
    UsVkDlss4Context **outContext,
    char *outReason,
    size_t reasonSize)
{
    if (!info || !caps || !outContext || !info->device || !info->physicalDevice)
        return USVK_ERROR_INVALID_ARGUMENT;
    *outContext = nullptr;
    std::string reason;
    UsVkResult result = USVK_ERROR_MISSING_ASSETS;
    auto *context = new (std::nothrow) UsVkDlss4Context();
    if (!context)
        return USVK_ERROR_OUT_OF_MEMORY;
    if (!info->assetLoader) {
        reason = "DLSS 4 needs an asset loader";
    } else {
        try {
            result = createContext(context, info, caps, &reason);
        } catch (const std::exception &error) {
            reason = error.what();
            result = USVK_ERROR_INTERNAL;
        }
    }
    if (outReason && reasonSize)
        std::snprintf(outReason, reasonSize, "%s", reason.c_str());
    if (result != USVK_OK) {
        usvkDlss4Destroy(context);
        return result;
    }
    *outContext = context;
    return USVK_OK;
}

UsVkResult usvkDlss4Dispatch(UsVkDlss4Context *c, const UsVkUpscalerDispatchDesc *d)
{
    if (!c || !d || !d->commandBuffer || !d->color.view || !d->depth.view || !d->motionVectors.view || !d->output.view)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (d->outputSize.width != c->output.width || d->outputSize.height != c->output.height ||
        !d->renderSize.width || !d->renderSize.height ||
        d->renderSize.width > c->output.width || d->renderSize.height > c->output.height ||
        !std::isfinite(d->jitterOffset.x) || !std::isfinite(d->jitterOffset.y))
        return USVK_ERROR_INVALID_ARGUMENT;

    const VkCommandBuffer cmd = d->commandBuffer;
    const uint32_t slot = c->evaluation % c->slots;
    const uint32_t current = c->evaluation & 1u, previous = current ^ 1u;
    const bool reset = d->reset || !c->initialised;
    if (!c->initialised) {
        recordFirstUse(c, cmd);
        c->initialised = true;
    }

    UsVkDlss4Layer layers[kLayers];
    usvkDlss4GetLayers(c->output, c->evaluation, layers);
    uint8_t *blocks = static_cast<uint8_t *>(c->arguments.mapped) + size_t(slot) * kStages * kArgumentStride;
    std::memset(blocks, 0, size_t(kStages) * kArgumentStride);
    fillInputArguments(c, d, reset, blocks);
    for (uint32_t i = 0; i < kLayers; ++i)
        fillLayerArguments(c, layers, i, blocks + size_t(i + 1) * kArgumentStride);
    fillOutputArguments(c, d, reset, blocks + size_t(kOutputStage) * kArgumentStride);

    const VkImageLayout general = VK_IMAGE_LAYOUT_GENERAL;
    const auto external = [&](const UsVkImage &image, VkSampler sampler) {
        const VkImageLayout layout = usvkImageLayoutToVkLayout(image.layout);
        return ImageBinding{sampler, image.view, layout == VK_IMAGE_LAYOUT_UNDEFINED ? general : layout};
    };
    const bool hostExposure = d->exposure.view != VK_NULL_HANDLE;
    const ImageBinding exposureNow = hostExposure
        ? external(d->exposure, c->nearest) : ImageBinding{c->nearest, c->exposure[current].view, general};
    const ImageBinding exposureBefore = hostExposure || reset
        ? exposureNow : ImageBinding{c->nearest, c->exposure[previous].view, general};
    const ImageBinding history{c->linear, c->history[previous].view, general};
    const ImageBinding inputs[kInputTextures] = {
        external(d->color, c->linear), history,
        external(d->motionVectors, c->nearest), external(d->depth, c->nearest),
        exposureNow, exposureBefore, exposureNow,
        {c->linear, c->feature[previous].view, general}
    };
    const ImageBinding outputs[kOutputTextures + kOutputSurfaces] = {
        external(d->color, c->linear), history, {c->linear, c->luma[previous].view, general},
        external(d->motionVectors, c->nearest), external(d->depth, c->nearest),
        exposureNow, exposureBefore,
        {VK_NULL_HANDLE, c->history[current].view, general},
        {VK_NULL_HANDLE, c->luma[current].view, general},
        {VK_NULL_HANDLE, c->feature[current].view, general},
        external(d->output, VK_NULL_HANDLE)
    };
    writeSet(c->device, c->inputSets[slot], inputs, kInputTextures, 0);
    writeSet(c->device, c->outputSets[slot], outputs, kOutputTextures, kOutputSurfaces);

    const VkPipelineBindPoint compute = VK_PIPELINE_BIND_POINT_COMPUTE;
    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    if (!hostExposure) {
        const ImageBinding images[2] = {
            external(d->color, c->nearest), {VK_NULL_HANDLE, c->exposure[current].view, general}};
        writeSet(c->device, c->exposureSets[slot], images, 1, 1);
        const struct { uint32_t width, height; float invPreExposure, key; } constants = {
            d->renderSize.width, d->renderSize.height,
            1.0f / (d->preExposure > 0.0f ? d->preExposure : 1.0f), kExposureKey};
        vkCmdBindPipeline(cmd, compute, c->exposurePipeline);
        vkCmdBindDescriptorSets(cmd, compute, c->exposurePipelineLayout, 0, 1, &c->exposureSets[slot], 0, nullptr);
        vkCmdPushConstants(cmd, c->exposurePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
        vkCmdDispatch(cmd, 1, 1, 1);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    for (uint32_t i = 0; i < kStages; ++i) {
        const VkPipelineLayout layout = i == kInputStage ? c->inputPipelineLayout
            : i == kOutputStage ? c->outputPipelineLayout : c->layerPipelineLayout;
        const VkDeviceAddress address = c->arguments.address +
            (VkDeviceSize(slot) * kStages + i) * kArgumentStride;
        vkCmdBindPipeline(cmd, compute, c->pipelines[i]);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(address), &address);
        if (i == kInputStage) {
            vkCmdBindDescriptorSets(cmd, compute, layout, 0, 1, &c->inputSets[slot], 0, nullptr);
            vkCmdDispatch(cmd, (c->tokens.width + 3u) / 4u, (c->tokens.height + 15u) / 16u, 1);
        } else if (i == kOutputStage) {
            vkCmdBindDescriptorSets(cmd, compute, layout, 0, 1, &c->outputSets[slot], 0, nullptr);
            vkCmdDispatch(cmd, (c->output.width + 15u) / 16u, (c->output.height + 15u) / 16u, 1);
        } else {
            vkCmdDispatch(cmd, layers[i - 1].groupsX, layers[i - 1].groupsY, 1);
        }
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    ++c->evaluation;
    return USVK_OK;
}

uint64_t usvkDlss4GetDeviceBytes(const UsVkDlss4Context *context)
{
    return context ? context->bytes : 0u;
}

void usvkDlss4Destroy(UsVkDlss4Context *c)
{
    if (!c)
        return;
    if (c->device) {
        for (VkPipeline pipeline : c->pipelines)
            vkDestroyPipeline(c->device, pipeline, nullptr);
        vkDestroyPipeline(c->device, c->exposurePipeline, nullptr);
        for (VkPipelineLayout layout : {c->inputPipelineLayout, c->layerPipelineLayout,
                 c->outputPipelineLayout, c->exposurePipelineLayout})
            vkDestroyPipelineLayout(c->device, layout, nullptr);
        for (VkDescriptorSetLayout layout : {c->inputLayout, c->outputLayout, c->exposureLayout})
            vkDestroyDescriptorSetLayout(c->device, layout, nullptr);
        vkDestroyDescriptorPool(c->device, c->pool, nullptr);
        vkDestroySampler(c->device, c->linear, nullptr);
        vkDestroySampler(c->device, c->nearest, nullptr);
        for (Image *image : {&c->history[0], &c->history[1], &c->luma[0], &c->luma[1],
                 &c->feature[0], &c->feature[1], &c->exposure[0], &c->exposure[1]})
            usvk::destroy(c->device, image);
        for (Buffer *buffer : {&c->work[0], &c->work[1], &c->work[2], &c->weights, &c->staging, &c->arguments})
            usvk::destroy(c->device, buffer);
    }
    delete c;
}
