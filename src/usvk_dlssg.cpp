/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * DLSS Frame Generation (Lite): motion between the two real frames is scattered
 * and filled in, a small U-Net judges how far to trust it, and every generated
 * frame is blended from both real frames at its own point in time.
 */

#include "internal/usvk_dlssg.h"
#include "internal/usvk_framegen_error.h"
#include "internal/usvk_vk.h"
#include "internal/usvk_native.h"
#include "shaders/dlssg_network_spv.h"
#include "shaders/dlssg_transfer_spv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <map>
#include <new>
#include <string>

using namespace usvk;

namespace {

constexpr uint32_t kSlots = 4;
constexpr uint32_t kMaxGenerated = USVK_FRAMEGEN_MAX_SLOTS - 1;
constexpr uint32_t kArgumentStride = 256;
constexpr uint32_t kLevels = 7;
constexpr uint32_t kTransferFull = 0x7FFFFFFFu; /* "nothing landed here" in the scatter buffers */

/* Defaults Streamline documents for separating objects by depth. */
constexpr float kDepthSeparation = 40.0f;
constexpr float kDepthScale = 1.0f;
constexpr float kDepthLimit = 600.0f;

enum Kernel : uint32_t {
    kDownsample, kMotion, kScatter, kUnpackPull, kPullMiddle, kPush, kPushFine, kWarpMask, kResetConfidence,
    kNetworkInput, kNetworkOutput, kIntermediate, kWeights, kBlend, kKernelCount
};

struct KernelInfo {
    const char *file;
    uint32_t textures;
    uint32_t surfaces;
};

constexpr KernelInfo kKernels[kKernelCount] = {
    {"DownsampleRGBAndEstimateUIFused", 4, 6},
    {"InputMvecProcessing", 2, 2},
    {"EstimatePrev2CurrScatter", 2, 1},
    {"Prev2CurrUnpackPull", 3, 2},
    {"Prev2CurrPullMiddle", 0, 0},
    {"Prev2CurrPush", 0, 1},
    {"Prev2CurrPushFine", 0, 1},
    {"Scatter3d", 1, 1},
    {"InitMvecQualityMask", 1, 1},
    {"DL1Net_Input", 10, 2},
    {"DL1Net_Output", 3, 3},
    {"EstimateIntermMvecsScatter", 4, 0},
    {"WarpBlendingWeights", 2, 1},
    {"BlendCandidatesFGLite", 8, 1},
};

enum LayerKind : uint32_t { kConvolution, kPool, kUpscaleAdd };

/* Tensors: network input, five skips, two scratch, network output. */
enum Tensor : uint32_t { kIn, kSkip0, kSkip1, kSkip2, kSkip3, kSkip4, kX, kY, kOut, kTensorCount };

struct Layer {
    LayerKind kind;
    uint32_t inputs, outputs, taps;
    uint32_t level; /* halvings of the grid the layer writes */
    Tensor source, target, skip;
};

constexpr Layer kNetwork[] = {
    {kConvolution, 48, 32, 3, 0, kIn, kSkip0, kIn},   {kPool, 32, 32, 1, 1, kSkip0, kX, kIn},
    {kConvolution, 32, 64, 1, 1, kX, kSkip1, kIn},    {kPool, 64, 64, 1, 2, kSkip1, kX, kIn},
    {kConvolution, 64, 128, 3, 2, kX, kSkip2, kIn},   {kPool, 128, 128, 1, 3, kSkip2, kX, kIn},
    {kConvolution, 128, 128, 3, 3, kX, kSkip3, kIn},  {kPool, 128, 128, 1, 4, kSkip3, kX, kIn},
    {kConvolution, 128, 256, 3, 4, kX, kSkip4, kIn},  {kPool, 256, 256, 1, 5, kSkip4, kX, kIn},
    {kConvolution, 256, 512, 1, 5, kX, kY, kIn},      {kConvolution, 512, 256, 1, 5, kY, kX, kIn},
    {kUpscaleAdd, 256, 256, 1, 4, kX, kY, kSkip4},
    {kConvolution, 256, 256, 1, 4, kY, kX, kIn},      {kConvolution, 256, 128, 1, 4, kX, kY, kIn},
    {kUpscaleAdd, 128, 128, 1, 3, kY, kX, kSkip3},
    {kConvolution, 128, 128, 1, 3, kX, kY, kIn},      {kConvolution, 128, 128, 1, 3, kY, kX, kIn},
    {kUpscaleAdd, 128, 128, 1, 2, kX, kY, kSkip2},
    {kConvolution, 128, 128, 1, 2, kY, kX, kIn},      {kConvolution, 128, 64, 1, 2, kX, kY, kIn},
    {kUpscaleAdd, 64, 64, 1, 1, kY, kX, kSkip1},
    {kConvolution, 64, 64, 1, 1, kX, kY, kIn},        {kConvolution, 64, 32, 1, 1, kY, kX, kIn},
    {kUpscaleAdd, 32, 32, 1, 0, kX, kY, kSkip0},
    {kConvolution, 32, 32, 1, 0, kY, kX, kIn},        {kConvolution, 32, 16, 1, 0, kX, kOut, kIn},
};
constexpr uint32_t kLayerCount = sizeof(kNetwork) / sizeof(kNetwork[0]);

struct NetworkArguments {
    VkDeviceAddress source, skip, target, weights;
    int32_t sourceWidth, sourceHeight, targetWidth, targetHeight;
};

struct TransferArguments {
    uint32_t mode;
    float peak;
};

uint32_t groups(uint32_t size, uint32_t group)
{
    return (size + group - 1u) / group;
}

} // namespace

struct UsVkDlssgContext : usvk::Device {
    UsVkExtent2D display{};
    UsVkDlssgLayout layout{};
    UsVkExtent2D levels[kLevels + 1]{};
    bool invertedDepth = false;
    bool linearColour = false;
    bool initialised = false;
    bool ready = false; /* both real frames are present, so frames can be generated */
    uint32_t frame = 0;
    uint32_t generated = 0;
    float peak = 1.0f;

    /* Pairs swap between the current and the previous frame. */
    Image scene[2], overlay[2], colour[2], ui[2], depthIds[2], landed[2], warpMask[2], confidence[2];
    Image encoded, luminance, motion, flow, holes, networkMask, networkFlow, history, weights, result;

    Buffer landedPrevious, landedCurrent, pull[kLevels + 1], tensors[kTensorCount];
    Buffer model, staging, arguments;
    uint32_t weightOffsets[kLayerCount] = {};

    VkSampler linear = VK_NULL_HANDLE, nearest = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayouts[kKernelCount] = {}, transferSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout layouts[kKernelCount] = {}, networkLayout = VK_NULL_HANDLE, transferLayout = VK_NULL_HANDLE;
    VkPipeline kernels[kKernelCount] = {}, network[kLayerCount] = {}, transfer = VK_NULL_HANDLE;
    std::vector<VkPipeline> networkPipelines;

    struct Slot {
        VkDescriptorPool pool = VK_NULL_HANDLE;
        std::vector<VkImageView> views;
        uint32_t arguments = 0;
    } slots[kSlots];

    template <typename F>
    void eachImage(F f)
    {
        for (Image *pair : {scene, overlay, colour, ui, depthIds, landed, warpMask, confidence}) {
            f(&pair[0]);
            f(&pair[1]);
        }
        for (Image *image : {&encoded, &luminance, &motion, &flow, &holes, &networkMask, &networkFlow, &history,
                 &weights, &result})
            f(image);
    }
    template <typename F>
    void eachBuffer(F f)
    {
        for (Buffer *buffer : {&landedPrevious, &landedCurrent, &model, &staging, &arguments})
            f(buffer);
        for (Buffer &buffer : pull)
            f(&buffer);
        for (Buffer &buffer : tensors)
            f(&buffer);
    }
};

namespace {

constexpr uint32_t kArgumentsPerSlot = 12 + 3 * kMaxGenerated;

bool readAsset(const UsVkAssetLoader *loader, const std::string &name, std::vector<uint8_t> *out)
{
    uint8_t *bytes = nullptr;
    size_t size = 0;
    if (!usvkAssetLoaderReadBinary(loader, (USVK_DLSSG_ASSET_DIR + name).c_str(), &bytes, &size))
        return false;
    out->assign(bytes, bytes + size);
    usvkAssetLoaderFreeBinary(loader, bytes);
    return true;
}

bool createImages(UsVkDlssgContext *c)
{
    const UsVkExtent2D full = c->display, motion = c->layout.motion, colour = c->layout.colour;
    const auto make = [c](UsVkExtent2D size, VkFormat format, std::initializer_list<Image *> images) {
        for (Image *image : images)
            if (!createImage(c, size.width, size.height, format, image))
                return false;
        return true;
    };
    return make(full, VK_FORMAT_R16G16B16A16_SFLOAT, {&c->scene[0], &c->scene[1], &c->overlay[0], &c->overlay[1]}) &&
        (!c->linearColour || make(full, VK_FORMAT_R16G16B16A16_SFLOAT, {&c->encoded, &c->result})) &&
        make(colour, VK_FORMAT_R16G16B16A16_SFLOAT, {&c->colour[0], &c->colour[1]}) &&
        make(colour, VK_FORMAT_R8_UNORM, {&c->ui[0], &c->ui[1], &c->warpMask[0], &c->warpMask[1],
            &c->networkMask}) &&
        make(colour, VK_FORMAT_R16_SFLOAT, {&c->luminance, &c->history}) &&
        make(colour, VK_FORMAT_R16G16_SFLOAT, {&c->confidence[0], &c->confidence[1], &c->networkFlow}) &&
        make(motion, VK_FORMAT_R32_UINT, {&c->depthIds[0], &c->depthIds[1]}) &&
        make(motion, VK_FORMAT_R8_UNORM, {&c->landed[0], &c->landed[1], &c->holes}) &&
        make(motion, VK_FORMAT_R32G32_SFLOAT, {&c->motion}) &&
        make(motion, VK_FORMAT_R16G16_SFLOAT, {&c->flow, &c->weights});
}

bool createBuffers(UsVkDlssgContext *c)
{
    const auto make = [c](Buffer *buffer, VkDeviceSize size, bool host = false) {
        return createBuffer(c, (size + 255u) & ~VkDeviceSize(255u), host, buffer);
    };
    const VkDeviceSize pixels = VkDeviceSize(c->layout.motion.width) * c->layout.motion.height;
    if (!make(&c->landedPrevious, pixels * 8u) || !make(&c->landedCurrent, pixels * 8u) || !make(&c->pull[0], pixels))
        return false;
    c->levels[0] = c->layout.motion;
    for (uint32_t i = 1; i <= kLevels; ++i) {
        c->levels[i] = {(c->levels[i - 1].width + 1u) / 2u, (c->levels[i - 1].height + 1u) / 2u};
        if (!make(&c->pull[i], VkDeviceSize(c->levels[i].width) * c->levels[i].height * 6u))
            return false;
    }
    VkDeviceSize sizes[kTensorCount] = {};
    const VkDeviceSize cells = VkDeviceSize(c->layout.tensor.width) * c->layout.tensor.height;
    sizes[kIn] = cells * 48u * 2u;
    for (const Layer &layer : kNetwork)
        sizes[layer.target] = std::max(sizes[layer.target], (cells >> (2u * layer.level)) * layer.outputs * 2u);
    for (uint32_t i = 0; i < kTensorCount; ++i)
        if (!make(&c->tensors[i], sizes[i]))
            return false;
    return make(&c->model, USVK_DLSSG_WEIGHT_BYTES) && make(&c->staging, USVK_DLSSG_WEIGHT_BYTES, true) &&
        make(&c->arguments, VkDeviceSize(kArgumentStride) * kArgumentsPerSlot * kSlots, true);
}

UsVkResult createContext(UsVkDlssgContext *c, const UsVkFrameGenCreateInfo *info, std::string *reason)
{
    c->physicalDevice = info->physicalDevice;
    c->device = info->device;
    c->display = {info->displayWidth, info->displayHeight};
    c->invertedDepth = (info->flags & USVK_FRAMEGEN_FLAG_DEPTH_INVERTED) != 0u;
    c->linearColour = (info->flags & USVK_FRAMEGEN_FLAG_LINEAR_COLOR) != 0u;
    if (!usvkDlssgGetLayout(c->display.width, c->display.height, &c->layout)) {
        *reason = "output must be larger than 1024 and at most 4096 pixels on its longer side, and at least 256 on the other";
        return USVK_ERROR_UNSUPPORTED;
    }

    std::vector<uint8_t> weights;
    std::array<std::vector<uint8_t>, kKernelCount> shaders;
    std::string missing;
    if (!readAsset(info->assetLoader, "weights.bin", &weights))
        missing = "weights.bin";
    for (uint32_t i = 0; i < kKernelCount && missing.empty(); ++i)
        if (!readAsset(info->assetLoader, std::string(kKernels[i].file) + ".spv", &shaders[i]))
            missing = std::string(kKernels[i].file) + ".spv";
    if (!missing.empty() || weights.size() != USVK_DLSSG_WEIGHT_BYTES) {
        *reason = missing.empty() ? "weights.bin has the wrong size" : "missing " USVK_DLSSG_ASSET_DIR + missing;
        return USVK_ERROR_MISSING_ASSETS;
    }

    *reason = "could not allocate its images and buffers";
    if (!createImages(c) || !createBuffers(c))
        return USVK_ERROR_OUT_OF_MEMORY;
    std::memcpy(c->staging.mapped, weights.data(), weights.size());

    *reason = "could not create its Vulkan objects";
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->nearest) != VK_SUCCESS)
        return USVK_ERROR_VULKAN;
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->linear) != VK_SUCCESS ||
        !createSetLayout(c->device, 1, 1, &c->transferSetLayout) ||
        !createPipelineLayout(c->device, c->transferSetLayout, sizeof(TransferArguments), &c->transferLayout) ||
        !createPipelineLayout(c->device, VK_NULL_HANDLE, sizeof(NetworkArguments), &c->networkLayout))
        return USVK_ERROR_VULKAN;
    for (uint32_t i = 0; i < kKernelCount; ++i)
        if (!createSetLayout(c->device, kKernels[i].textures, kKernels[i].surfaces, &c->setLayouts[i]) ||
            !createPipelineLayout(c->device, c->setLayouts[i], 8, &c->layouts[i]))
            return USVK_ERROR_VULKAN;

    const uint32_t sets = kArgumentsPerSlot + 2u + kMaxGenerated;
    const VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 48u + 16u * kMaxGenerated},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32u + 4u * kMaxGenerated}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = sets;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    for (auto &slot : c->slots)
        if (vkCreateDescriptorPool(c->device, &pool, nullptr, &slot.pool) != VK_SUCCESS)
            return USVK_ERROR_VULKAN;

    c->transfer = createPipeline(c->device, kDlssgTransferSpirv, sizeof(kDlssgTransferSpirv), c->transferLayout, false);
    std::array<std::future<VkPipeline>, kKernelCount> kernels;
    for (uint32_t i = 0; i < kKernelCount; ++i)
        kernels[i] = usvk::async(createPipeline, c->device, shaders[i].data(), shaders[i].size(),
            c->layouts[i], false, std::vector<uint32_t>());
    std::map<std::vector<uint32_t>, std::future<VkPipeline>> pending;
    std::array<std::vector<uint32_t>, kLayerCount> constants;
    uint32_t offset = 0;
    for (uint32_t i = 0; i < kLayerCount; ++i) {
        const Layer &layer = kNetwork[i];
        constants[i] = {layer.kind, layer.inputs, layer.outputs, layer.taps, i + 1 != kLayerCount ? 1u : 0u};
        if (!pending.count(constants[i]))
            pending[constants[i]] = usvk::async(createPipeline, c->device, kDlssgNetworkSpirv,
                sizeof(kDlssgNetworkSpirv), c->networkLayout, false, constants[i]);
        if (layer.kind == kConvolution) {
            c->weightOffsets[i] = offset;
            offset += layer.outputs * (layer.taps * layer.taps * layer.inputs + 1u) * 2u;
            offset = (offset + 255u) & ~255u;
        }
    }
    bool complete = c->transfer != VK_NULL_HANDLE && offset == USVK_DLSSG_WEIGHT_BYTES;
    for (uint32_t i = 0; i < kKernelCount; ++i)
        complete = (c->kernels[i] = kernels[i].get()) != VK_NULL_HANDLE && complete;
    std::map<std::vector<uint32_t>, VkPipeline> built;
    for (auto &entry : pending) {
        const VkPipeline pipeline = entry.second.get();
        built[entry.first] = pipeline;
        c->networkPipelines.push_back(pipeline);
        complete = complete && pipeline != VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < kLayerCount; ++i)
        c->network[i] = built[constants[i]];
    if (!complete) {
        *reason = "shaders failed to compile on this driver";
        return USVK_ERROR_VULKAN;
    }
    return USVK_OK;
}

/* Records one frame's compute work out of a slot's descriptor sets and argument blocks. */
struct Recorder {
    UsVkDlssgContext *c;
    VkCommandBuffer cmd;
    UsVkDlssgContext::Slot *slot;
    bool failed = false;

    void barrier() const
    {
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    VkImageView view(const UsVkFrameGenImage &image)
    {
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = image.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = image.format;
        info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView out = VK_NULL_HANDLE;
        if (vkCreateImageView(c->device, &info, nullptr, &out) != VK_SUCCESS)
            failed = true;
        else
            slot->views.push_back(out);
        return out;
    }

    ImageBinding external(const UsVkFrameGenImage &image, VkSampler sampler)
    {
        return {sampler, view(image), image.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : image.layout};
    }

    VkDescriptorSet allocate(VkDescriptorSetLayout layout)
    {
        VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        info.descriptorPool = slot->pool;
        info.descriptorSetCount = 1;
        info.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(c->device, &info, &set) != VK_SUCCESS)
            failed = true;
        return set;
    }

    void run(Kernel kernel, const uint8_t *block, std::initializer_list<ImageBinding> images, uint32_t x, uint32_t y,
        bool wait = true)
    {
        if (failed || slot->arguments >= kArgumentsPerSlot) {
            failed = true;
            return;
        }
        const uint32_t index = uint32_t(slot - c->slots) * kArgumentsPerSlot + slot->arguments++;
        std::memcpy(static_cast<uint8_t *>(c->arguments.mapped) + size_t(index) * kArgumentStride, block, kArgumentStride);
        const VkDeviceAddress address = c->arguments.address + VkDeviceSize(index) * kArgumentStride;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->kernels[kernel]);
        if (images.size()) {
            const VkDescriptorSet set = allocate(c->setLayouts[kernel]);
            if (failed)
                return;
            writeSet(c->device, set, images.begin(), kKernels[kernel].textures, kKernels[kernel].surfaces);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layouts[kernel], 0, 1, &set, 0, nullptr);
        }
        vkCmdPushConstants(cmd, c->layouts[kernel], VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &address);
        vkCmdDispatch(cmd, x, y, 1);
        if (wait)
            barrier();
    }

    void convert(const ImageBinding &from, const ImageBinding &to, uint32_t mode)
    {
        const VkDescriptorSet set = allocate(c->transferSetLayout);
        if (failed)
            return;
        const ImageBinding images[2] = {from, to};
        writeSet(c->device, set, images, 1, 1);
        const TransferArguments arguments{mode, c->peak};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->transfer);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->transferLayout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, c->transferLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(arguments), &arguments);
        vkCmdDispatch(cmd, groups(c->display.width, 8), groups(c->display.height, 8), 1);
        barrier();
    }

    void fill(const Image &image, float value) const
    {
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
            1, &before, 0, nullptr, 0, nullptr);
        const VkClearColorValue colour{{value, value, value, value}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, &colour, 1, &range);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }

    /* Empties the buffers that motion is scattered into. */
    void clearLanded(std::initializer_list<const Buffer *> buffers) const
    {
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
            1, &before, 0, nullptr, 0, nullptr);
        for (const Buffer *buffer : buffers)
            vkCmdFillBuffer(cmd, buffer->buffer, 0, VK_WHOLE_SIZE, kTransferFull);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
};

struct Arguments {
    uint8_t bytes[kArgumentStride] = {};
    Arguments &u(uint32_t offset, uint32_t value) { put(bytes, offset, value); return *this; }
    Arguments &f(uint32_t offset, float value) { put(bytes, offset, value); return *this; }
    Arguments &a(uint32_t offset, const Buffer &buffer) { put(bytes, offset, buffer.address); return *this; }
    Arguments &size(uint32_t offset, UsVkExtent2D s) { put2(bytes, offset, s.width, s.height); return *this; }
    Arguments &inverse(uint32_t offset, UsVkExtent2D s)
    {
        put2(bytes, offset, 1.0f / float(s.width), 1.0f / float(s.height));
        return *this;
    }
    Arguments &depth(uint32_t offset, bool inverted)
    {
        return f(offset, kDepthSeparation).f(offset + 4, kDepthScale).f(offset + 8, kDepthLimit).u(offset + 12, inverted);
    }
    Arguments &identity(uint32_t offset)
    {
        for (uint32_t i = 0; i < 4; ++i)
            f(offset + 20 * i, 1.0f);
        return *this;
    }
};

void recordNetwork(const UsVkDlssgContext *c, VkCommandBuffer cmd)
{
    for (uint32_t i = 0; i < kLayerCount; ++i) {
        const Layer &layer = kNetwork[i];
        const uint32_t from = layer.kind == kPool ? layer.level - 1 : layer.kind == kUpscaleAdd ? layer.level + 1 : layer.level;
        const UsVkExtent2D grid = c->layout.tensor;
        const NetworkArguments arguments{
            c->tensors[layer.source].address, c->tensors[layer.skip].address, c->tensors[layer.target].address,
            c->model.address + c->weightOffsets[i],
            int32_t(grid.width >> from), int32_t(grid.height >> from),
            int32_t(grid.width >> layer.level), int32_t(grid.height >> layer.level)};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->network[i]);
        vkCmdPushConstants(cmd, c->networkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(arguments), &arguments);
        vkCmdDispatch(cmd, groups(uint32_t(arguments.targetWidth), 8), groups(uint32_t(arguments.targetHeight), 8),
            layer.outputs / 16u);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
}

float separation(const UsVkDlssgContext *c, float fraction)
{
    const float distance = float(c->layout.motion.height) * fraction;
    return distance * distance;
}

} // namespace

bool usvkDlssgGetLayout(uint32_t displayWidth, uint32_t displayHeight, UsVkDlssgLayout *out)
{
    const uint32_t longer = std::max(displayWidth, displayHeight), shorter = std::min(displayWidth, displayHeight);
    if (!out || longer <= 1024u || longer > 4096u || shorter < 256u)
        return false;
    *out = {};
    out->motion = {(displayWidth + 1u) / 2u, (displayHeight + 1u) / 2u};
    out->colourDivisor = uint64_t(displayWidth) * displayHeight > 3440ull * 1440ull ? 4u : 2u;
    const uint32_t d = out->colourDivisor;
    out->colour = {(displayWidth + d - 1u) / d, (displayHeight + d - 1u) / d};
    /* Five halvings, so each side is a multiple of 32. */
    const uint32_t width = out->colour.width / 2u, height = out->colour.height / 2u;
    out->tensor = {(width + 31u) & ~31u, (height + 31u) & ~31u};
    out->padding[0] = (out->tensor.width - width) / 2u;
    out->padding[1] = out->tensor.width - width - out->padding[0];
    out->padding[2] = (out->tensor.height - height) / 2u;
    out->padding[3] = out->tensor.height - height - out->padding[2];
    for (uint32_t side = std::max(out->motion.width, out->motion.height) - 1u; side; side >>= 1)
        ++out->levels;
    return true;
}

UsVkResult usvkDlssgCreate(const UsVkFrameGenCreateInfo *info, UsVkDlssgContext **outContext)
{
    if (!info || !outContext || !info->assetLoader)
        return USVK_ERROR_INVALID_ARGUMENT;
    *outContext = nullptr;
    auto *context = new (std::nothrow) UsVkDlssgContext();
    if (!context)
        return USVK_ERROR_OUT_OF_MEMORY;
    std::string reason;
    UsVkResult result;
    try {
        result = createContext(context, info, &reason);
    } catch (const std::exception &error) {
        reason = error.what();
        result = USVK_ERROR_INTERNAL;
    }
    if (result != USVK_OK) {
        usvkFrameGenSetError(info, reason.c_str());
        usvkDlssgDestroy(context);
        return result;
    }
    *outContext = context;
    return USVK_OK;
}

UsVkResult usvkDlssgPrepare(UsVkDlssgContext *c, const UsVkFrameGenPrepareDesc *d)
{
    if (!c || !d || !d->commandBuffer)
        return USVK_ERROR_INVALID_ARGUMENT;
    const VkCommandBuffer cmd = d->commandBuffer;
    ++c->frame;
    c->generated = 0;
    c->peak = d->transferFunction == USVK_FRAMEGEN_TRANSFER_SCRGB ? std::max(d->maxLuminance, 80.0f) / 80.0f : 1.0f;
    auto &slot = c->slots[c->frame % kSlots];
    vkResetDescriptorPool(c->device, slot.pool, 0);
    for (VkImageView view : slot.views)
        vkDestroyImageView(c->device, view, nullptr);
    slot.views.clear();
    slot.arguments = 0;

    if (!c->initialised) {
        const VkBufferCopy copy{0, 0, USVK_DLSSG_WEIGHT_BYTES};
        vkCmdCopyBuffer(cmd, c->staging.buffer, c->model.buffer, 1, &copy);
        std::vector<const Image *> images;
        c->eachImage([&](Image *image) {
            if (image->image)
                images.push_back(image);
        });
        clearImages(cmd, images);
        c->initialised = true;
    }

    const bool reset = d->reset || !c->ready;
    const uint32_t now = c->frame & 1u, before = now ^ 1u;
    const UsVkExtent2D motion = c->layout.motion, colour = c->layout.colour, tensor = c->layout.tensor;
    const auto linear = [c](const Image &image) { return ImageBinding{c->linear, image.view}; };
    const auto nearest = [c](const Image &image) { return ImageBinding{c->nearest, image.view}; };
    const auto surface = [](const Image &image) { return ImageBinding{VK_NULL_HANDLE, image.view}; };

    Recorder r{c, cmd, &slot};
    r.barrier();
    ImageBinding frame = r.external(d->color, c->linear);
    if (c->linearColour) {
        r.convert(frame, surface(c->encoded), 0);
        frame = linear(c->encoded);
    }

    Arguments a;
    a.size(32, c->display).inverse(40, c->display).u(136, 1).u(140, c->layout.colourDivisor).u(144, 1).u(148, 1)
        .size(152, c->display).size(160, colour);
    r.run(kDownsample, a.bytes, {frame, frame, frame, linear(c->scene[before]),
        surface(c->colour[now]), surface(c->luminance), surface(c->ui[now]), surface(c->scene[now]),
        surface(c->overlay[now]), surface(c->overlay[now])},
        groups(c->display.width, 16), groups(c->display.height, 16));

    const UsVkExtent2D render{d->renderWidth, d->renderHeight};
    const ImageBinding depth = r.external(d->depth, c->nearest), vectors = r.external(d->motionVectors, c->nearest);
    a = {};
    /* Inputs may cover only part of their images. */
    a.size(16, render).inverse(24, {d->motionVectors.width, d->motionVectors.height})
        .size(56, render).inverse(64, {d->depth.width, d->depth.height}).depth(72, c->invertedDepth)
        .size(144, motion);
    put2(a.bytes, 152, d->motionVectorScaleX / float(render.width), d->motionVectorScaleY / float(render.height));
    r.run(kMotion, a.bytes, {vectors, depth, surface(c->motion), surface(c->depthIds[now])},
        groups(motion.width, 16), groups(motion.height, 16));

    r.clearLanded({&c->landedPrevious});
    a = {};
    a.a(16, c->landedPrevious).inverse(40, render).size(48, motion).f(56, separation(c, 1.0f / 15.0f))
        .f(60, separation(c, 0.02f)).depth(64, c->invertedDepth).identity(80);
    r.run(kScatter, a.bytes, {nearest(c->motion), nearest(c->depthIds[now]), surface(c->landed[now])},
        groups(motion.width, 16), groups(motion.height, 16));

    a = {};
    a.a(24, c->landedPrevious).a(48, c->pull[0]).a(56, c->pull[1]).a(64, c->pull[2]).a(72, c->pull[3]).a(80, c->pull[4])
        .inverse(128, render).size(136, motion).depth(144, c->invertedDepth).identity(160);
    r.run(kUnpackPull, a.bytes, {nearest(c->motion), nearest(c->depthIds[before]), nearest(c->landed[before]),
        surface(c->flow), surface(c->holes)}, groups(motion.width, 16), groups(motion.height, 16));

    a = {};
    a.a(0, c->pull[4]).a(8, c->pull[5]).a(16, c->pull[6]).a(24, c->pull[7]).u(40, c->layout.levels - 9u).size(44, c->levels[4]);
    r.run(kPullMiddle, a.bytes, {}, groups(c->levels[4].width, 16), groups(c->levels[4].height, 16));

    const uint32_t first = c->layout.levels - 9u;
    a = {};
    for (uint32_t i = 0; i < 5; ++i)
        a.a(8 * i, c->pull[first + i]);
    a.size(40, c->levels[first]);
    r.run(kPush, a.bytes, {surface(c->flow)}, groups(c->levels[first].width, 16), groups(c->levels[first].height, 16));

    a = {};
    for (uint32_t i = 0; i < 5; ++i)
        a.a(8 + 8 * i, c->pull[i]);
    a.u(48, c->layout.levels).size(52, motion);
    r.run(kPushFine, a.bytes, {surface(c->flow)}, groups(motion.width, 16), groups(motion.height, 16));

    /* The kernel only marks what motion reaches; everything else stays uncovered. */
    r.fill(c->warpMask[now], 1.0f);
    a = {};
    a.size(20, motion).inverse(28, colour).size(36, colour).f(44, separation(c, 0.02f));
    r.run(kWarpMask, a.bytes, {nearest(c->flow), surface(c->warpMask[now])}, groups(colour.width, 16), groups(colour.height, 16));

    if (reset) {
        r.fill(c->history, 0.5f);
        a = {};
        a.size(24, colour);
        r.run(kResetConfidence, a.bytes, {linear(c->colour[now]), surface(c->confidence[now])},
            groups(colour.width, 16), groups(colour.height, 16));
    } else {
        a = {};
        a.a(80, c->tensors[kIn]).size(152, motion).size(160, colour).size(168, tensor);
        for (uint32_t i = 0; i < 4; ++i)
            a.u(176 + 4 * i, c->layout.padding[i]);
        r.run(kNetworkInput, a.bytes, {linear(c->colour[before]), linear(c->colour[now]), nearest(c->warpMask[now]),
            nearest(c->warpMask[before]), linear(c->confidence[before]), linear(c->luminance), linear(c->history),
            nearest(c->motion), nearest(c->flow), nearest(c->holes), surface(c->networkMask), surface(c->confidence[now])},
            groups(tensor.width, 8), groups(tensor.height, 8));
        recordNetwork(c, cmd);
        a = {};
        a.a(0, c->tensors[kOut]).u(8, 1).u(24, 1).size(136, colour).size(144, tensor);
        for (uint32_t i = 0; i < 4; ++i)
            a.u(152 + 4 * i, c->layout.padding[i]);
        r.run(kNetworkOutput, a.bytes, {nearest(c->networkMask), nearest(c->ui[before]), nearest(c->ui[now]),
            surface(c->networkFlow), surface(c->confidence[before]), surface(c->history)},
            groups(colour.width, 16), groups(colour.height, 16));
    }
    c->ready = !r.failed;
    if (reset)
        c->generated = kMaxGenerated; /* nothing to interpolate from yet */
    return r.failed ? USVK_ERROR_VULKAN : USVK_OK;
}

UsVkResult usvkDlssgDispatch(UsVkDlssgContext *c, const UsVkFrameGenDispatchDesc *d)
{
    if (!c || !d || !d->commandBuffer)
        return USVK_ERROR_INVALID_ARGUMENT;
    const uint32_t now = c->frame & 1u, before = now ^ 1u;
    const UsVkExtent2D motion = c->layout.motion, colour = c->layout.colour;
    const auto linear = [c](const Image &image) { return ImageBinding{c->linear, image.view}; };
    const auto nearest = [c](const Image &image) { return ImageBinding{c->nearest, image.view}; };
    const auto surface = [](const Image &image) { return ImageBinding{VK_NULL_HANDLE, image.view}; };
    Recorder r{c, d->commandBuffer, &c->slots[c->frame % kSlots]};
    const ImageBinding output = r.external(d->output, VK_NULL_HANDLE);
    if (d->reset || !c->ready || c->generated >= kMaxGenerated) {
        r.convert(r.external(d->color, c->nearest), output, 2);
        return r.failed ? USVK_ERROR_VULKAN : USVK_OK;
    }
    ++c->generated;
    const float phase = d->interpolationPhase > 0.0f && d->interpolationPhase < 1.0f ? d->interpolationPhase : 0.5f;

    r.clearLanded({&c->landedPrevious, &c->landedCurrent});
    Arguments a;
    a.f(32, phase).a(40, c->landedPrevious).a(48, c->landedCurrent).size(112, motion).f(120, separation(c, 0.02f))
        .depth(124, c->invertedDepth);
    r.run(kIntermediate, a.bytes, {nearest(c->motion), nearest(c->flow), nearest(c->depthIds[now]),
        nearest(c->depthIds[before])}, groups(motion.width, 16), groups(motion.height, 16));

    a = {};
    a.size(0, colour).size(8, motion).a(32, c->landedPrevious).a(40, c->landedCurrent);
    r.run(kWeights, a.bytes, {linear(c->networkFlow), linear(c->confidence[before]), surface(c->weights)},
        groups(motion.width, 16), groups(motion.height, 16));

    a = {};
    a.a(24, c->landedPrevious).a(32, c->landedCurrent).size(112, motion).size(120, c->display).f(144, phase).u(168, 1)
        .size(192, c->display).inverse(200, c->display).size(224, c->display).inverse(232, c->display);
    const ImageBinding unused = linear(c->scene[now]);
    r.run(kBlend, a.bytes, {linear(c->scene[before]), linear(c->scene[now]), linear(c->confidence[now]), linear(c->weights),
        unused, unused, linear(c->overlay[now]), linear(c->overlay[before]),
        c->linearColour ? surface(c->result) : output},
        groups(c->display.width, 16), groups(c->display.height, 16));
    if (c->linearColour)
        r.convert(nearest(c->result), output, 1);
    return r.failed ? USVK_ERROR_VULKAN : USVK_OK;
}

uint64_t usvkDlssgGetDeviceBytes(const UsVkDlssgContext *context)
{
    return context ? context->bytes : 0u;
}

void usvkDlssgDestroy(UsVkDlssgContext *c)
{
    if (!c)
        return;
    if (c->device) {
        for (VkPipeline pipeline : c->networkPipelines)
            vkDestroyPipeline(c->device, pipeline, nullptr);
        for (uint32_t i = 0; i < kKernelCount; ++i) {
            vkDestroyPipeline(c->device, c->kernels[i], nullptr);
            vkDestroyPipelineLayout(c->device, c->layouts[i], nullptr);
            vkDestroyDescriptorSetLayout(c->device, c->setLayouts[i], nullptr);
        }
        vkDestroyPipeline(c->device, c->transfer, nullptr);
        vkDestroyPipelineLayout(c->device, c->transferLayout, nullptr);
        vkDestroyPipelineLayout(c->device, c->networkLayout, nullptr);
        vkDestroyDescriptorSetLayout(c->device, c->transferSetLayout, nullptr);
        for (auto &slot : c->slots) {
            vkDestroyDescriptorPool(c->device, slot.pool, nullptr);
            for (VkImageView view : slot.views)
                vkDestroyImageView(c->device, view, nullptr);
        }
        vkDestroySampler(c->device, c->linear, nullptr);
        vkDestroySampler(c->device, c->nearest, nullptr);
        c->eachImage([c](Image *image) { usvk::destroy(c->device, image); });
        c->eachBuffer([c](Buffer *buffer) { usvk::destroy(c->device, buffer); });
    }
    delete c;
}
