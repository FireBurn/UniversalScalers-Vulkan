/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * NVIDIA DLSS 4.5 models L and M: features of each pixel, twelve network
 * layers, reconstruction at 1.5 times the output and a filter down to it.
 */

#include "internal/usvk_dlss45.h"
#include "internal/usvk_backend_common.h"
#include "internal/usvk_nvidia.h"
#include "internal/usvk_stages.h"
#include "internal/usvk_native.h"
#include "shaders/dlss4_exposure_mean_spv.h"
#include "shaders/dlss4_input45_spv.h"
#include "shaders/dlss4_layer45_matrix_spv.h"
#include "shaders/dlss4_layer45_small_spv.h"
#include "shaders/dlss4_layer45_spv.h"
#include "shaders/dlss4_output45_spv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

using namespace usvk;

namespace {

constexpr uint32_t kLayers = USVK_DLSS45_LAYERS;
/* Stages: the pixels' features, the layers, the network's results as images, and the rest. */
constexpr uint32_t kInput = 0, kFirstLayer = 1, kLastLayer = kLayers, kOutput = kLayers + 1;
constexpr uint32_t kReconstruct = kOutput + 1, kFilter = kReconstruct + 1, kStages = kFilter + 1;
constexpr uint32_t kArgumentStride = 256;
constexpr uint32_t kHeadBytes = 36; /* values per pixel for the output stage */
constexpr float kExposureKey = 0.23547077f;

/* Stages with images: textures and storage images each binds, in argument order. */
struct Bindings { uint32_t stage, textures, surfaces; };
constexpr Bindings kInputBindings{kInput, 8, 3};
constexpr Bindings kOutputBindings{kOutput, 2, 4};
constexpr Bindings kReconstructBindings{kReconstruct, 10, 2};
constexpr Bindings kFilterBindings{kFilter, 2, 1};

/* What differs between the models. */
struct Model {
    const char *name, *folder;
    float changeScale, changeGain; /* how strongly the input layer reacts to changes in motion */
    float covarianceScale, correlationScale;
    float gateGain;
};
const Model kModels[2] = {
    {"M", "dlss4_models/m/", 9.045066f, 0.223568f, 8.0f, 0.0786326f, 2.753011f},
    {"L", "dlss4_models/l/", 5.137703f, 0.082259f, 8.0f, 0.0978599f, 2.979623f}
};
uint32_t roundUp(uint32_t value, uint32_t step) { return (value + step - 1u) / step * step; }

/* Everything whose size follows the render resolution. */
struct RenderSet {
    UsVkExtent2D render{};
    UsVkExtent2D grid{};
    uint64_t bytes = 0;
    uint32_t retired = 0;
    bool cleared = false;
    Buffer work;
    Image motion[2];  /* motion of the nearest surface */
    Image motionFar, motionCentre;
    Image feature[2]; /* the network's memory */
    Image gates, mix, covariance;

    std::vector<Image *> images()
    {
        return {&motion[0], &motion[1], &motionFar, &motionCentre, &feature[0], &feature[1], &gates, &mix, &covariance};
    }
};

} // namespace

struct UsVkDlss45Context : usvk::Device {
    const Model *model = nullptr;
    UsVkExtent2D output{};
    UsVkExtent2D reconstruction{};
    uint32_t slots = 0;
    uint32_t evaluation = 0;
    bool inverted = false;
    bool initialised = false;
    uint32_t weightOffsets[kLayers] = {};
    uint32_t noiseOffset = 0; /* the noise the features are rounded with */
    uint32_t weightBytes = 0;
    UsVkFloat2 previousJitter{};

    std::unique_ptr<RenderSet> set;
    std::vector<std::unique_ptr<RenderSet>> retired;
    Buffer weights, staging, arguments, reconstructed;
    Image history[2];
    Image half;
    Image exposure[2];

    VkSampler linear = VK_NULL_HANDLE;
    VkSampler nearest = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayouts[kStages + 1] = {}; /* the last one is the exposure's */
    VkPipelineLayout pipelineLayouts[kStages + 1] = {};
    VkPipelineLayout layerLayout = VK_NULL_HANDLE;
    VkPipeline pipelines[kStages] = {};
    VkPipeline reconstructClose = VK_NULL_HANDLE; /* for upscaling by less than two */
    VkPipeline exposurePipeline = VK_NULL_HANDLE;
    PipelineUpgrades upgrades;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets[kStages + 1];
};

namespace {

void destroySet(UsVkDlss45Context *c, RenderSet *set)
{
    if (!set)
        return;
    usvk::destroy(c->device, &set->work);
    for (Image *image : set->images())
        usvk::destroy(c->device, image);
}

/* Bytes of the shared work buffer per pixel of the padded grid; see layerBuffers(). */
constexpr uint32_t kWorkBytesPerPixel = 32 + 16 + kHeadBytes;

bool createSet(UsVkDlss45Context *c, UsVkExtent2D render)
{
    auto set = std::make_unique<RenderSet>();
    set->render = render;
    set->grid = {roundUp(render.width, 32), roundUp(render.height, 32)};
    const uint32_t w = render.width, h = render.height;
    const uint64_t before = c->bytes;
    const bool ok =
        createBuffer(c, VkDeviceSize(set->grid.width) * set->grid.height * kWorkBytesPerPixel, false, &set->work) &&
        createImage(c, w, h, VK_FORMAT_R16G16_SFLOAT, &set->motion[0]) &&
        createImage(c, w, h, VK_FORMAT_R16G16_SFLOAT, &set->motion[1]) &&
        createImage(c, w, h, VK_FORMAT_R16G16_SFLOAT, &set->motionFar) &&
        createImage(c, w, h, VK_FORMAT_R16G16_SFLOAT, &set->motionCentre) &&
        createImage(c, w, h, VK_FORMAT_R8G8B8A8_SNORM, &set->feature[0]) &&
        createImage(c, w, h, VK_FORMAT_R8G8B8A8_SNORM, &set->feature[1]) &&
        createImage(c, w, h, VK_FORMAT_R8G8B8A8_UNORM, &set->gates) &&
        createImage(c, w, h, VK_FORMAT_R8G8B8A8_UNORM, &set->mix) &&
        createImage(c, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, &set->covariance);
    if (!ok) {
        destroySet(c, set.get());
        c->bytes = before;
        return false;
    }
    set->bytes = c->bytes - before;
    if (c->set) {
        /* Frames in flight may still read the old one. */
        c->set->retired = c->evaluation;
        c->retired.push_back(std::move(c->set));
    }
    c->set = std::move(set);
    return true;
}

struct LayerBuffers { uint64_t input, skip, output; };

void layerBuffers(const UsVkDlss45Context *c, LayerBuffers out[kLayers], uint64_t *features, uint64_t *values)
{
    const RenderSet &set = *c->set;
    const uint64_t n = uint64_t(set.grid.width) * set.grid.height;
    const uint64_t pixels = set.work.address; /* 32 bytes per pixel */
    const uint64_t a = pixels + 32u * n, b = a + 16u * n, d = b + 16u * n;
    /* L passes its pixels on to the last layer; M only needs them once. */
    *features = c->model == &kModels[USVK_DLSS45_L] ? b : pixels;
    *values = b;
    out[0] = {*features, pixels, a};
    out[1] = {a, b, d};
    out[2] = {d, a, a + 6u * n};
    for (uint32_t i = 0; i < 6; ++i)
        out[3 + i] = {i == 0 ? a + 6u * n : i & 1u ? a + 8u * n : a + 10u * n, 0, i & 1u ? a + 10u * n : a + 8u * n};
    out[9] = {a + 10u * n, a, d};
    out[10] = {d, b, a};
    out[11] = {a, pixels, b};
}

void fillLayerArguments(const UsVkDlss45Context *c, const UsVkDlss45Layer &layer, const LayerBuffers &buffers,
    uint32_t index, uint8_t *block)
{
    put(block, 0, buffers.input);
    put(block, 8, buffers.skip);
    put(block, 16, buffers.output);
    put(block, 24, buffers.skip);
    put(block, 32, c->weights.address + c->weightOffsets[index]);
    put2(block, 40, layer.width, layer.height);
    put2(block, 48, layer.shiftX, layer.shiftY);
}

void fillInputArguments(const UsVkDlss45Context *c, const UsVkUpscalerDispatchDesc *d, bool reset, uint64_t features,
    uint8_t *block)
{
    const float width = float(d->renderSize.width), height = float(d->renderSize.height);
    const float bigWidth = float(c->reconstruction.width), bigHeight = float(c->reconstruction.height);
    put(block, 0, features);
    put(block, 8, c->weights.address + c->noiseOffset);
    put2(block, 16, c->set->grid.width, c->set->grid.height);
    put2(block, 24, d->renderSize.width, d->renderSize.height);
    put2(block, 32, bigWidth, bigHeight);
    put2(block, 40, (d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x : width) * bigWidth / width,
        (d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y : height) * bigHeight / height);
    put2(block, 48, d->jitterOffset.x, d->jitterOffset.y);
    put2(block, 56, c->previousJitter.x, c->previousJitter.y);
    put2(block, 64, c->model->changeScale, c->model->changeGain);
    put(block, 72, c->evaluation & 7u);
    put(block, 76, uint32_t(reset ? 1 : 0));
    put(block, 80, uint32_t(c->inverted ? 1 : 0));
}

void fillOutputArguments(const UsVkDlss45Context *c, const UsVkUpscalerDispatchDesc *d, bool reset, uint64_t values,
    uint8_t *block)
{
    put(block, 0, values);
    put2(block, 8, c->set->grid.width, c->set->grid.height);
    put2(block, 16, d->renderSize.width, d->renderSize.height);
    put2(block, 24, float(c->reconstruction.width), float(c->reconstruction.height));
    put2(block, 32, d->jitterOffset.x, d->jitterOffset.y);
    put2(block, 40, c->previousJitter.x, c->previousJitter.y);
    put2(block, 48, c->model->covarianceScale, c->model->correlationScale);
    put(block, 56, uint32_t(reset ? 1 : 0));
}

/* The remaining two stages take the argument blocks NGX builds. */
void fillReconstructArguments(const UsVkDlss45Context *c, const UsVkUpscalerDispatchDesc *d, bool reset, uint8_t *block)
{
    const uint32_t w = d->renderSize.width, h = d->renderSize.height;
    put(block, 104, c->reconstructed.address);
    put(block, 120, c->model->gateGain);
    put2(block, 124, float(w) / float(c->reconstruction.width), float(h) / float(c->reconstruction.height));
    put2(block, 132, d->jitterOffset.x, d->jitterOffset.y);
    put2(block, 140, c->reconstruction.width, c->reconstruction.height);
    put2(block, 148, w, h);
    put2(block, 160, 1.0f / float(w), 1.0f / float(h));
    put(block, 168, uint8_t(reset ? 1 : 0));
}

void fillFilterArguments(const UsVkDlss45Context *c, const UsVkUpscalerDispatchDesc *d, uint8_t *block)
{
    /* Works on pairs of pixels. */
    const uint32_t outW = roundUp(c->output.width, 2), outH = roundUp(c->output.height, 2);
    put2(block, 0, c->reconstruction.width, c->reconstruction.height);
    put2(block, 8, outW, outH);
    put(block, 24, c->reconstructed.address);
    put2(block, 72, d->renderSize.width, d->renderSize.height);
    put2(block, 80, float(d->renderSize.width) / float(outW), float(d->renderSize.height) / float(outH));
    put2(block, 88, d->jitterOffset.x, d->jitterOffset.y);
}

bool readAsset(const UsVkAssetLoader *loader, const std::string &name, std::vector<uint8_t> *out)
{
    uint8_t *bytes = nullptr;
    size_t size = 0;
    if (!usvkAssetLoaderReadBinary(loader, name.c_str(), &bytes, &size))
        return false;
    out->assign(bytes, bytes + size);
    usvkAssetLoaderFreeBinary(loader, bytes);
    return true;
}

bool canStore(VkPhysicalDevice device, VkFormat format)
{
    VkFormatProperties props;
    vkGetPhysicalDeviceFormatProperties(device, format, &props);
    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (props.optimalTilingFeatures & need) == need;
}

UsVkResult createContext(
    UsVkDlss45Context *c,
    const UsVkUpscalerCreateInfo *info,
    const UsVkGpuCapabilities *caps,
    UsVkDlss45Model model,
    std::string *reason)
{
    if (!caps->supportsDlss4) {
        *reason = "DLSS 4.5 needs FP16, 16-bit storage, Int64 and buffer addresses";
        return USVK_ERROR_INCOMPATIBLE_DEVICE;
    }
    if (info->maxOutputExtent.width < 128u || info->maxOutputExtent.height < 128u ||
        info->maxOutputExtent.width > 8192u || info->maxOutputExtent.height > 8192u) {
        *reason = "DLSS 4.5 output must be 128 to 8192 pixels on each side";
        return USVK_ERROR_UNSUPPORTED;
    }

    c->model = &kModels[model];
    c->physicalDevice = info->physicalDevice;
    c->device = info->device;
    c->output = info->maxOutputExtent;
    c->reconstruction = usvkDlss45GetReconstructionExtent(c->output);
    c->slots = std::max(info->frameSlots, 2u) + 1u;
    c->inverted = (info->flags & USVK_UPSCALER_FLAG_INVERTED_DEPTH) != 0u;

    uint32_t stored = 0;
    for (uint32_t i = 0; i < kLayers; ++i)
        stored += roundUp(usvkDlss45GetStoredBytes(model, i), 256);
    c->noiseOffset = 2u * stored;
    c->weightBytes = c->noiseOffset + USVK_DLSS45_DITHER_BYTES;

    /* Reconstruction for large and small ratios, and the filter. */
    const char *const files[3] = {"reconstruct_far.spv", "reconstruct_near.spv", "filter.spv"};
    std::vector<uint8_t> weights, shaders[3];
    std::string missing;
    if (!readAsset(info->assetLoader, c->model->folder + std::string("weights.bin"), &weights))
        missing = "weights.bin";
    for (uint32_t i = 0; i < 3 && missing.empty(); ++i) {
        if (!readAsset(info->assetLoader, c->model->folder + std::string(files[i]), &shaders[i]))
            missing = files[i];
    }
    if (!missing.empty()) {
        *reason = std::string("Missing ") + c->model->folder + missing;
        return USVK_ERROR_MISSING_ASSETS;
    }
    if (weights.size() != stored) {
        *reason = "DLSS 4.5 weights have the wrong size";
        return USVK_ERROR_MISSING_ASSETS;
    }

    const bool matrices = supportsLayerMatrices(info->instance, c->physicalDevice, caps);
    *reason = "DLSS 4.5 could not create its Vulkan resources";
    const uint32_t bigW = c->reconstruction.width, bigH = c->reconstruction.height;
    const VkFormat halfFormat = canStore(c->physicalDevice, VK_FORMAT_B10G11R11_UFLOAT_PACK32)
        ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
    if (!createBuffer(c, c->weightBytes, false, &c->weights) ||
        !createBuffer(c, c->weightBytes, true, &c->staging) ||
        !createBuffer(c, VkDeviceSize(kArgumentStride) * kStages * c->slots, true, &c->arguments) ||
        !createBuffer(c, VkDeviceSize(bigW) * roundUp(bigH, 2) * 4u, false, &c->reconstructed) ||
        !createImage(c, bigW, bigH, VK_FORMAT_R16G16B16A16_SFLOAT, &c->history[0]) ||
        !createImage(c, bigW, bigH, VK_FORMAT_R16G16B16A16_SFLOAT, &c->history[1]) ||
        !createImage(c, (bigW + 1u) / 2u, (bigH + 1u) / 2u, halfFormat, &c->half) ||
        !createImage(c, 1u, 1u, VK_FORMAT_R32_SFLOAT, &c->exposure[0]) ||
        !createImage(c, 1u, 1u, VK_FORMAT_R32_SFLOAT, &c->exposure[1]))
        return USVK_ERROR_OUT_OF_MEMORY;
    usvkDlss45PackWeights(model, matrices, weights.data(), c->staging.mapped, c->weightOffsets);
    std::memcpy(static_cast<uint8_t *>(c->staging.mapped) + c->noiseOffset, weights.data(), USVK_DLSS45_DITHER_BYTES);

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->nearest) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->linear) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;

    const Bindings bindings[] = {kInputBindings, kOutputBindings,
        kReconstructBindings, kFilterBindings, {kStages, 1, 1}};
    uint32_t textures = 0, surfaces = 0;
    for (const Bindings &b : bindings) {
        if (!createSetLayout(c->device, b.textures, b.surfaces, &c->setLayouts[b.stage]) ||
            !createPipelineLayout(c->device, c->setLayouts[b.stage], b.stage == kStages ? 40 : 8,
                &c->pipelineLayouts[b.stage]))
            return USVK_ERROR_VULKAN;
        textures += b.textures;
        surfaces += b.surfaces;
    }
    if (!createPipelineLayout(c->device, VK_NULL_HANDLE, 8, &c->layerLayout))
        return USVK_ERROR_VULKAN;

    const VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, textures * c->slots},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, surfaces * c->slots}
    };
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = uint32_t(std::size(bindings)) * c->slots;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(c->device, &pool, nullptr, &c->pool) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;
    for (const Bindings &b : bindings) {
        const std::vector<VkDescriptorSetLayout> layouts(c->slots, c->setLayouts[b.stage]);
        c->sets[b.stage].resize(c->slots);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = c->pool;
        alloc.descriptorSetCount = c->slots;
        alloc.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(c->device, &alloc, c->sets[b.stage].data()) != VK_SUCCESS)
            return USVK_ERROR_VULKAN;
    }

    const auto compile = [c](const void *code, size_t size, VkPipelineLayout layout, std::vector<uint32_t> constants,
        bool wave32 = false) {
        return std::async(std::launch::async, createPipeline, c->device, code, size, layout, wave32, constants);
    };
    std::vector<std::pair<VkPipeline *, std::future<VkPipeline>>> pending;
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> upgrades;
    pending.emplace_back(&c->exposurePipeline, compile(kDlss4ExposureMeanSpirv, sizeof(kDlss4ExposureMeanSpirv),
        c->pipelineLayouts[kStages], {}));
    pending.emplace_back(&c->pipelines[kInput], compile(kDlss4Input45Spirv, sizeof(kDlss4Input45Spirv),
        c->pipelineLayouts[kInput], {}));
    pending.emplace_back(&c->pipelines[kOutput], compile(kDlss4Output45Spirv, sizeof(kDlss4Output45Spirv),
        c->pipelineLayouts[kOutput], {model == USVK_DLSS45_M ? 1u : 0u}));
    for (uint32_t i = 0; i < kLayers; ++i) {
        if (i > 3 && i < 9)
            continue; /* the middle layers share one */
        std::vector<uint32_t> constants(5);
        usvkDlss45GetLayerConstants(model, i, constants.data());
        /* M's outer layers are single products and gain nothing from matrices. */
        if (matrices && constants[2]) {
            pending.emplace_back(&c->pipelines[kFirstLayer + i], compile(kDlss4Layer45MatrixSpirv,
                sizeof(kDlss4Layer45MatrixSpirv), c->layerLayout, constants, true));
        } else {
            pending.emplace_back(&c->pipelines[kFirstLayer + i], compile(kDlss4Layer45SmallSpirv,
                sizeof(kDlss4Layer45SmallSpirv), c->layerLayout, constants));
            if (!caps->needsSmallShaders)
                upgrades.emplace_back(kFirstLayer + i, constants);
        }
    }
    const uint32_t fixes = usvkNvidiaGetFixes(caps->vendorId);
    for (auto &shader : shaders) {
        size_t words = 0;
        uint32_t *const fixed = usvkNvidiaFixShader(
            reinterpret_cast<const uint32_t *>(shader.data()), shader.size() / 4u,
            fixes & (USVK_NVIDIA_FIX_COPIES | USVK_NVIDIA_TRY_PRODUCTS), &words);
        if (fixed) {
            const auto *const bytes = reinterpret_cast<const uint8_t *>(fixed);
            shader.assign(bytes, bytes + words * 4u);
            std::free(fixed);
        }
    }
    VkPipeline *const loaded[3] = {&c->pipelines[kReconstruct], &c->reconstructClose, &c->pipelines[kFilter]};
    for (uint32_t i = 0; i < 3; ++i)
        pending.emplace_back(loaded[i], compile(shaders[i].data(), shaders[i].size(),
            c->pipelineLayouts[i < 2 ? kReconstruct : kFilter], {}));
    bool ready = true;
    for (auto &[pipeline, result] : pending) {
        *pipeline = result.get();
        ready = ready && *pipeline != VK_NULL_HANDLE;
    }
    if (!ready) {
        *reason = "DLSS 4.5 shaders failed to compile on this driver";
        return USVK_ERROR_VULKAN;
    }
    /* The unrolled layers are up to four times faster but take many seconds to compile. */
    for (const auto &[stage, constants] : upgrades)
        c->upgrades.add(c->device, &c->pipelines[stage], kDlss4Layer45Spirv, sizeof(kDlss4Layer45Spirv),
            c->layerLayout, constants);
    *reason = std::string("DLSS 4.5 model ") + c->model->name +
        (matrices ? " active (cooperative matrix)" : " active");
    return USVK_OK;
}

void recordExposure(UsVkDlss45Context *c, const UsVkUpscalerDispatchDesc *d, VkDescriptorSet set)
{
    /* The grid is half the output, or half the render size when upscaling by more than two. */
    const auto samples = [](uint32_t render, uint32_t output) {
        return output > 2u * render ? std::max(render / 2u, 256u) : (output + 1u) / 2u;
    };
    const UsVkExtent2D grid = {samples(d->renderSize.width, c->output.width),
        samples(d->renderSize.height, c->output.height)};
    const uint32_t groupsX = (grid.width + 15u) / 16u, groupsY = (grid.height + 15u) / 16u;
    struct { uint64_t sums; UsVkExtent2D render, grid; float invPreExposure, key; uint32_t groups; } constants = {
        c->set->work.address, d->renderSize, grid,
        1.0f / (d->preExposure > 0.0f ? d->preExposure : 1.0f), kExposureKey, 0u};
    const VkCommandBuffer cmd = d->commandBuffer;
    const VkPipelineLayout layout = c->pipelineLayouts[kStages];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->exposurePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 40, &constants);
    vkCmdDispatch(cmd, groupsX, groupsY, 1);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    constants.groups = groupsX * groupsY;
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 40, &constants);
    vkCmdDispatch(cmd, 1, 1, 1);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
}

void saveStage(const UsVkDlss45Context *c, VkCommandBuffer cmd, uint32_t stage, uint32_t current)
{
    const RenderSet &set = *c->set;
    const auto image = [&](const char *name, const Image &from, VkFormat format, UsVkExtent2D size) {
        const UsVkStageData data{name, stage, format, VK_NULL_HANDLE, 0, from.image, size.width, size.height};
        usvkStageHook(cmd, &data);
    };
    const auto buffer = [&](const char *name, const Buffer &from, VkFormat format, uint64_t size) {
        const UsVkStageData data{name, stage, format, from.buffer, size, VK_NULL_HANDLE, 0, 0};
        usvkStageHook(cmd, &data);
    };
    if (stage == kInput) {
        image("exposure", c->exposure[current], VK_FORMAT_R32_SFLOAT, {1, 1});
        image("motion", set.motion[current], VK_FORMAT_R16G16_SFLOAT, set.render);
        image("motion far", set.motionFar, VK_FORMAT_R16G16_SFLOAT, set.render);
        image("motion centre", set.motionCentre, VK_FORMAT_R16G16_SFLOAT, set.render);
    }
    if (stage <= kLastLayer)
        buffer("work", set.work, VK_FORMAT_R16_SFLOAT, uint64_t(set.grid.width) * set.grid.height * kWorkBytesPerPixel);
    if (stage == kOutput) {
        image("feature", set.feature[current], VK_FORMAT_R8G8B8A8_SNORM, set.render);
        image("gates", set.gates, VK_FORMAT_R8G8B8A8_UNORM, set.render);
        image("mix", set.mix, VK_FORMAT_R8G8B8A8_UNORM, set.render);
        image("covariance", set.covariance, VK_FORMAT_R16G16B16A16_SFLOAT, set.render);
    }
    if (stage == kReconstruct) {
        image("history", c->history[current], VK_FORMAT_R16G16B16A16_SFLOAT, c->reconstruction);
        buffer("reconstructed", c->reconstructed, VK_FORMAT_R8_UNORM,
            uint64_t(c->reconstruction.width) * roundUp(c->reconstruction.height, 2) * 4u);
    }
}

} // namespace

void usvkDlss45GetLayers(UsVkExtent2D render, uint32_t frame, UsVkDlss45Layer outLayers[USVK_DLSS45_LAYERS])
{
    const uint32_t width = roundUp(render.width, 32), height = roundUp(render.height, 32);
    const uint32_t odd = frame & 1u;
    for (uint32_t i = 0; i < kLayers; ++i) {
        UsVkDlss45Layer &layer = outLayers[i];
        const uint32_t level = i == 0 || i == kLayers - 1 ? 0u : i == 1 || i == 10 ? 1u : i == 2 || i == 9 ? 2u : 3u;
        layer.width = width >> level;
        layer.height = height >> level;
        const bool second = i > 8 || (i > 2 && !(i & 1u));
        layer.shiftX = second ? odd * 2u : 2u - odd * 2u;
        layer.shiftY = second ? 0u : 2u;
        layer.groupsX = (layer.width + layer.shiftX + 7u) / 8u;
        layer.groupsY = (layer.height + layer.shiftY + 7u) / 8u;
    }
}

UsVkExtent2D usvkDlss45GetReconstructionExtent(UsVkExtent2D output)
{
    return {(output.width * 3u + 1u) / 2u, (output.height * 3u + 1u) / 2u};
}

UsVkResult usvkDlss45Create(
    const UsVkUpscalerCreateInfo *info,
    const UsVkGpuCapabilities *caps,
    UsVkDlss45Model model,
    UsVkDlss45Context **outContext,
    char *outReason,
    size_t reasonSize)
{
    if (!info || !caps || !outContext || !info->device || !info->physicalDevice ||
        (model != USVK_DLSS45_M && model != USVK_DLSS45_L))
        return USVK_ERROR_INVALID_ARGUMENT;
    *outContext = nullptr;
    std::string reason;
    UsVkResult result = USVK_ERROR_MISSING_ASSETS;
    auto *context = new (std::nothrow) UsVkDlss45Context();
    if (!context)
        return USVK_ERROR_OUT_OF_MEMORY;
    if (!info->assetLoader) {
        reason = "DLSS 4.5 needs an asset loader";
    } else {
        try {
            result = createContext(context, info, caps, model, &reason);
        } catch (const std::exception &error) {
            reason = error.what();
            result = USVK_ERROR_INTERNAL;
        }
    }
    if (outReason && reasonSize)
        std::snprintf(outReason, reasonSize, "%s", reason.c_str());
    if (result != USVK_OK) {
        usvkDlss45Destroy(context);
        return result;
    }
    *outContext = context;
    return USVK_OK;
}

UsVkResult usvkDlss45Dispatch(UsVkDlss45Context *c, const UsVkUpscalerDispatchDesc *d)
{
    if (!c || !d || !d->commandBuffer || !d->color.view || !d->depth.view || !d->motionVectors.view || !d->output.view)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (d->outputSize.width != c->output.width || d->outputSize.height != c->output.height ||
        d->renderSize.width < 32u || d->renderSize.height < 32u ||
        d->renderSize.width > c->output.width || d->renderSize.height > c->output.height ||
        !std::isfinite(d->jitterOffset.x) || !std::isfinite(d->jitterOffset.y))
        return USVK_ERROR_INVALID_ARGUMENT;

    c->upgrades.apply(c->device, c->slots);
    c->retired.erase(std::remove_if(c->retired.begin(), c->retired.end(), [c](std::unique_ptr<RenderSet> &old) {
        if (c->evaluation - old->retired < c->slots)
            return false;
        destroySet(c, old.get());
        c->bytes -= old->bytes;
        return true;
    }), c->retired.end());
    if (!c->set || c->set->render.width != d->renderSize.width || c->set->render.height != d->renderSize.height) {
        if (!createSet(c, d->renderSize))
            return USVK_ERROR_OUT_OF_MEMORY;
    }

    const VkCommandBuffer cmd = d->commandBuffer;
    const uint32_t slot = c->evaluation % c->slots;
    const uint32_t current = c->evaluation & 1u, previous = current ^ 1u;
    const bool reset = d->reset || !c->initialised;
    RenderSet &set = *c->set;
    if (!c->initialised) {
        const VkBufferCopy copy{0, 0, c->weightBytes};
        vkCmdCopyBuffer(cmd, c->staging.buffer, c->weights.buffer, 1, &copy);
        clearImages(cmd, {&c->history[0], &c->history[1], &c->half, &c->exposure[0], &c->exposure[1]});
        c->initialised = true;
    }
    if (!set.cleared) {
        const std::vector<Image *> images = set.images();
        clearImages(cmd, std::vector<const Image *>(images.begin(), images.end()));
        set.cleared = true;
    }

    UsVkDlss45Layer layers[kLayers];
    LayerBuffers buffers[kLayers];
    usvkDlss45GetLayers(d->renderSize, c->evaluation, layers);
    uint64_t features, values;
    layerBuffers(c, buffers, &features, &values);
    uint8_t *const blocks = static_cast<uint8_t *>(c->arguments.mapped) + size_t(slot) * kStages * kArgumentStride;
    std::memset(blocks, 0, size_t(kStages) * kArgumentStride);
    const auto block = [blocks](uint32_t stage) { return blocks + size_t(stage) * kArgumentStride; };
    for (uint32_t i = 0; i < kLayers; ++i)
        fillLayerArguments(c, layers[i], buffers[i], i, block(kFirstLayer + i));
    fillInputArguments(c, d, reset, features, block(kInput));
    fillOutputArguments(c, d, reset, values, block(kOutput));
    fillReconstructArguments(c, d, reset, block(kReconstruct));
    fillFilterArguments(c, d, block(kFilter));

    const VkImageLayout general = VK_IMAGE_LAYOUT_GENERAL;
    const auto external = [&](const UsVkImage &image, VkSampler sampler) {
        const VkImageLayout layout = usvkImageLayoutToVkLayout(image.layout);
        return ImageBinding{sampler, image.view, layout == VK_IMAGE_LAYOUT_UNDEFINED ? general : layout};
    };
    const auto smooth = [&](const Image &image) { return ImageBinding{c->linear, image.view, general}; };
    const auto exact = [&](const Image &image) { return ImageBinding{c->nearest, image.view, general}; };
    const auto store = [&](const Image &image) { return ImageBinding{VK_NULL_HANDLE, image.view, general}; };
    const bool hostExposure = d->exposure.view != VK_NULL_HANDLE;
    const ImageBinding colour = external(d->color, c->nearest);
    const ImageBinding exposureNow = hostExposure ? external(d->exposure, c->nearest) : exact(c->exposure[current]);
    const ImageBinding exposureBefore = hostExposure || reset ? exposureNow : exact(c->exposure[previous]);

    const ImageBinding input[] = {
        colour, external(d->motionVectors, c->nearest), exposureNow, exposureBefore,
        smooth(set.motion[previous]), external(d->depth, c->nearest), smooth(c->half), smooth(set.feature[previous]),
        store(set.motion[current]), store(set.motionFar), store(set.motionCentre)
    };
    writeSet(c->device, c->sets[kInput][slot], input, kInputBindings.textures, kInputBindings.surfaces);
    const ImageBinding output[] = {
        exact(set.motion[current]), smooth(set.feature[previous]),
        store(set.feature[current]), store(set.gates), store(set.mix), store(set.covariance)
    };
    writeSet(c->device, c->sets[kOutput][slot], output, kOutputBindings.textures, kOutputBindings.surfaces);
    const ImageBinding reconstruct[] = {
        colour, exposureNow, exposureBefore, exact(set.gates), exact(set.mix), exact(set.covariance),
        smooth(c->history[previous]), exact(set.motion[current]), exact(set.motionFar), smooth(set.motionCentre),
        store(c->history[current]), store(c->half)
    };
    writeSet(c->device, c->sets[kReconstruct][slot], reconstruct,
        kReconstructBindings.textures, kReconstructBindings.surfaces);
    const ImageBinding filter[] = {exposureNow, colour, external(d->output, VK_NULL_HANDLE)};
    writeSet(c->device, c->sets[kFilter][slot], filter, kFilterBindings.textures, kFilterBindings.surfaces);

    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    if (!hostExposure) {
        const ImageBinding images[2] = {colour, store(c->exposure[current])};
        writeSet(c->device, c->sets[kStages][slot], images, 1, 1);
        recordExposure(c, d, c->sets[kStages][slot]);
    }

    const bool close = std::min(float(c->reconstruction.width) / float(d->renderSize.width),
        float(c->reconstruction.height) / float(d->renderSize.height)) < 3.0f;
    for (uint32_t i = 0; i < kStages; ++i) {
        const VkPipelineLayout layout = c->pipelineLayouts[i] ? c->pipelineLayouts[i] : c->layerLayout;
        const VkDeviceAddress address = c->arguments.address + (VkDeviceSize(slot) * kStages + i) * kArgumentStride;
        const VkPipeline pipeline = i > kFirstLayer + 3 && i < kFirstLayer + 9 ? c->pipelines[kFirstLayer + 3]
            : i == kReconstruct && close ? c->reconstructClose : c->pipelines[i];
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(address), &address);
        if (c->pipelineLayouts[i])
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &c->sets[i][slot], 0, nullptr);
        if (i == kInput || i == kOutput)
            vkCmdDispatch(cmd, set.grid.width / 8u, set.grid.height / 8u, 1);
        else if (i <= kLastLayer)
            vkCmdDispatch(cmd, layers[i - kFirstLayer].groupsX, layers[i - kFirstLayer].groupsY, 1);
        else if (i == kReconstruct)
            vkCmdDispatch(cmd, (c->reconstruction.width + 15u) / 16u, (c->reconstruction.height + 31u) / 32u, 1);
        else
            vkCmdDispatch(cmd, (c->output.width + 15u) / 16u, (c->output.height + 15u) / 16u, 1);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        if (usvkStageHook)
            saveStage(c, cmd, i, current);
    }
    c->previousJitter = d->jitterOffset;
    ++c->evaluation;
    return USVK_OK;
}

uint64_t usvkDlss45GetDeviceBytes(const UsVkDlss45Context *context)
{
    return context ? context->bytes : 0u;
}

void usvkDlss45Destroy(UsVkDlss45Context *c)
{
    if (!c)
        return;
    if (c->device) {
        c->upgrades.destroy(c->device);
        for (VkPipeline pipeline : c->pipelines)
            vkDestroyPipeline(c->device, pipeline, nullptr);
        vkDestroyPipeline(c->device, c->reconstructClose, nullptr);
        vkDestroyPipeline(c->device, c->exposurePipeline, nullptr);
        for (VkPipelineLayout layout : c->pipelineLayouts)
            vkDestroyPipelineLayout(c->device, layout, nullptr);
        vkDestroyPipelineLayout(c->device, c->layerLayout, nullptr);
        for (VkDescriptorSetLayout layout : c->setLayouts)
            vkDestroyDescriptorSetLayout(c->device, layout, nullptr);
        vkDestroyDescriptorPool(c->device, c->pool, nullptr);
        vkDestroySampler(c->device, c->linear, nullptr);
        vkDestroySampler(c->device, c->nearest, nullptr);
        destroySet(c, c->set.get());
        for (const std::unique_ptr<RenderSet> &old : c->retired)
            destroySet(c, old.get());
        for (Image *image : {&c->history[0], &c->history[1], &c->half, &c->exposure[0], &c->exposure[1]})
            usvk::destroy(c->device, image);
        for (Buffer *buffer : {&c->weights, &c->staging, &c->arguments, &c->reconstructed})
            usvk::destroy(c->device, buffer);
    }
    delete c;
}
