/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Frame setup follows Arm's MIT-licensed ffxm_fsr2.cpp, itself based on AMD FSR 2.
 */

#include "internal/usvk_asr.h"
#include "internal/usvk_vk.h"
#include "internal/usvk_native.h"
#include "shaders/asr_spv.h"

#include <algorithm>
#include <cmath>
#include <new>

#include "../upstream/arm-asr-25.06/ffxm_fsr2_maximum_bias.h"

using namespace usvk;

namespace {

constexpr uint32_t kSlots = 8; /* dispatches whose descriptors may still be in use */
constexpr uint32_t kLutWidth = 128;
constexpr uint32_t kBiasSize = 16;
constexpr uint32_t kShadingChangeMip = 4;
constexpr VkDeviceSize kBlockStride = 256; /* the largest offset alignment Vulkan allows */

enum Pass { kLuminance, kReconstruct, kDepthClip, kLock, kAccumulate, kAccumulateSharpen, kSharpen, kPasses };

/* Textures come first in each set, then storage images. */
constexpr struct { uint32_t textures, surfaces; } kBindings[kPasses] = {
    {1, 4}, {4, 4}, {10, 2}, {1, 2}, {11, 5}, {11, 5}, {2, 1}};

struct FrameConstants {
    int32_t renderSize[2];
    int32_t maxRenderSize[2];
    int32_t displaySize[2];
    int32_t inputColorSize[2];
    int32_t lumaMipSize[2];
    int32_t lumaMipLevel;
    int32_t frameIndex;
    float deviceToViewDepth[4];
    float jitter[2];
    float motionScale[2];
    float downscaleFactor[2];
    float jitterCancellation[2];
    float preExposure;
    float previousPreExposure;
    float tanHalfFov;
    float jitterPhaseCount;
    float deltaTime;
    float dynamicResolutionChange;
    float viewSpaceToMeters;
    float pad;
};
static_assert(sizeof(FrameConstants) == 128);

struct PyramidConstants {
    uint32_t mips;
    uint32_t workGroups;
    uint32_t offset[2];
    uint32_t renderSize[2];
};

float lanczos2(float x)
{
    const float pi = 3.14159265358979323846f;
    return std::fabs(x) < 1e-6f ? 1.0f
        : (std::sin(pi * x) / (pi * x)) * (std::sin(0.5f * pi * x) / (0.5f * pi * x));
}

int16_t toSnorm(float value)
{
    return static_cast<int16_t>(std::lround(value * 32767.0f));
}

} // namespace

struct UsVkAsrContext : Device {
    bool inverted = false;
    bool initialised = false;
    uint32_t dispatches = 0;
    UsVkExtent2D maxRender{}, output{};
    uint32_t mips = 0;
    FrameConstants constants{};

    Image reconstructedDepth, dilatedDepth, dilatedMotion[2], lockLuma, newLocks, lockStatus[2];
    Image prepared, masks, history[2], lumaHistory[2], luminance, atomicCounter, exposure;
    Image lanczosLut, biasLut, noMask;
    VkImageView luminanceMip4 = VK_NULL_HANDLE, luminanceMip5 = VK_NULL_HANDLE;
    Buffer uniforms, upload;

    VkSampler nearest = VK_NULL_HANDLE, linear = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout commonLayout = VK_NULL_HANDLE;
    VkDescriptorSet commonSets[kSlots][3] = {}; /* by second block: none, pyramid, sharpening */
    VkDescriptorSetLayout layouts[kPasses] = {};
    VkPipelineLayout pipelineLayouts[kPasses] = {};
    VkPipeline pipelines[kPasses] = {};
    VkDescriptorSet sets[kSlots][kPasses] = {};
};

namespace {

bool createUniforms(UsVkAsrContext *c)
{
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = kBlockStride * 3 * kSlots;
    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    const auto create = [&](Buffer *out) {
        if (vkCreateBuffer(c->device, &info, nullptr, &out->buffer) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(c->device, out->buffer, &req);
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(c->physicalDevice, &props);
        UsVkMemorySelectionInput select{};
        select.memoryTypeBits = req.memoryTypeBits;
        select.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const uint32_t type = usvkSelectMemoryTypeIndex(&props, &select);
        const VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, type};
        return type != UINT32_MAX && vkAllocateMemory(c->device, &alloc, nullptr, &out->memory) == VK_SUCCESS &&
            vkBindBufferMemory(c->device, out->buffer, out->memory, 0) == VK_SUCCESS &&
            vkMapMemory(c->device, out->memory, 0, VK_WHOLE_SIZE, 0, &out->mapped) == VK_SUCCESS;
    };
    if (!create(&c->uniforms))
        return false;
    info.size = sizeof(int16_t) * (kLutWidth + kBiasSize * kBiasSize);
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (!create(&c->upload))
        return false;
    int16_t *table = static_cast<int16_t *>(c->upload.mapped);
    for (uint32_t i = 0; i < kLutWidth; ++i)
        *table++ = toSnorm(lanczos2(2.0f * float(i) / float(kLutWidth - 1)));
    for (uint32_t i = 0; i < kBiasSize * kBiasSize; ++i)
        *table++ = toSnorm(ffxmFsr2MaximumBias[i] / 2.0f);
    return true;
}

bool createImages(UsVkAsrContext *c)
{
    const uint32_t rw = c->maxRender.width, rh = c->maxRender.height, ow = c->output.width, oh = c->output.height;
    /* The passes write mips 4 and 5 whatever the size, so there must be at least six. */
    const uint32_t lw = std::max(rw / 2, 32u), lh = std::max(rh / 2, 32u);
    c->mips = 1;
    while (std::max(lw, lh) >> c->mips)
        ++c->mips;
    for (int i = 0; i < 2; ++i)
        if (!createImage(c, rw, rh, VK_FORMAT_R16G16_SFLOAT, &c->dilatedMotion[i]) ||
            !createImage(c, ow, oh, VK_FORMAT_R16G16_SFLOAT, &c->lockStatus[i]) ||
            !createImage(c, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, &c->history[i]) ||
            !createImage(c, ow, oh, VK_FORMAT_R8G8B8A8_UNORM, &c->lumaHistory[i]))
            return false;
    if (!createImage(c, rw, rh, VK_FORMAT_R32_UINT, &c->reconstructedDepth) ||
        !createImage(c, rw, rh, VK_FORMAT_R32_SFLOAT, &c->dilatedDepth) ||
        !createImage(c, rw, rh, VK_FORMAT_R16_SFLOAT, &c->lockLuma) ||
        !createImage(c, ow, oh, VK_FORMAT_R8_UNORM, &c->newLocks) ||
        !createImage(c, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, &c->prepared) ||
        !createImage(c, rw, rh, VK_FORMAT_R8G8_UNORM, &c->masks) ||
        !createImage(c, rw, rh, VK_FORMAT_R8_UNORM, &c->noMask) ||
        !createImage(c, 1, 1, VK_FORMAT_R32_UINT, &c->atomicCounter) ||
        !createImage(c, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, &c->exposure) ||
        !createImage(c, kLutWidth, 1, VK_FORMAT_R16_SNORM, &c->lanczosLut, 1, false) ||
        !createImage(c, kBiasSize, kBiasSize, VK_FORMAT_R16_SNORM, &c->biasLut, 1, false) ||
        !createImage(c, lw, lh, VK_FORMAT_R16_SFLOAT, &c->luminance, c->mips))
        return false;
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = c->luminance.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = VK_FORMAT_R16_SFLOAT;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, kShadingChangeMip, 1, 0, 1};
    if (vkCreateImageView(c->device, &view, nullptr, &c->luminanceMip4) != VK_SUCCESS)
        return false;
    view.subresourceRange.baseMipLevel = 5;
    return vkCreateImageView(c->device, &view, nullptr, &c->luminanceMip5) == VK_SUCCESS;
}

bool createLayouts(UsVkAsrContext *c)
{
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->nearest) != VK_SUCCESS)
        return false;
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->linear) != VK_SUCCESS)
        return false;

    const VkShaderStageFlags stage = VK_SHADER_STAGE_COMPUTE_BIT;
    const VkDescriptorSetLayoutBinding common[4] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, stage, &c->nearest},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, stage, &c->linear},
        {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stage, nullptr},
        {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stage, nullptr}};
    VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    info.bindingCount = 4;
    info.pBindings = common;
    if (vkCreateDescriptorSetLayout(c->device, &info, nullptr, &c->commonLayout) != VK_SUCCESS)
        return false;

    uint32_t textures = 0, surfaces = 0;
    for (int pass = 0; pass < kPasses; ++pass) {
        VkDescriptorSetLayoutBinding bindings[16];
        const uint32_t count = kBindings[pass].textures + kBindings[pass].surfaces;
        for (uint32_t i = 0; i < count; ++i)
            bindings[i] = {i, i < kBindings[pass].textures
                ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, stage, nullptr};
        info.bindingCount = count;
        info.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(c->device, &info, nullptr, &c->layouts[pass]) != VK_SUCCESS)
            return false;
        const VkDescriptorSetLayout both[2] = {c->commonLayout, c->layouts[pass]};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 2;
        layout.pSetLayouts = both;
        if (vkCreatePipelineLayout(c->device, &layout, nullptr, &c->pipelineLayouts[pass]) != VK_SUCCESS)
            return false;
        textures += kBindings[pass].textures;
        surfaces += kBindings[pass].surfaces;
    }

    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLER, kSlots * 3 * 2}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSlots * 3 * 2},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSlots * textures}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlots * surfaces}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = kSlots * (3 + kPasses);
    pool.poolSizeCount = 4;
    pool.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(c->device, &pool, nullptr, &c->pool) != VK_SUCCESS)
        return false;

    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = c->pool;
    const VkDescriptorSetLayout commons[3] = {c->commonLayout, c->commonLayout, c->commonLayout};
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
        allocate.descriptorSetCount = 3;
        allocate.pSetLayouts = commons;
        if (vkAllocateDescriptorSets(c->device, &allocate, c->commonSets[slot]) != VK_SUCCESS)
            return false;
        allocate.descriptorSetCount = kPasses;
        allocate.pSetLayouts = c->layouts;
        if (vkAllocateDescriptorSets(c->device, &allocate, c->sets[slot]) != VK_SUCCESS)
            return false;
        for (uint32_t i = 0; i < 3; ++i) {
            const VkDeviceSize base = kBlockStride * 3 * slot;
            const VkDescriptorBufferInfo blocks[2] = {
                {c->uniforms.buffer, base, kBlockStride}, {c->uniforms.buffer, base + kBlockStride * i, kBlockStride}};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = c->commonSets[slot][i];
            write.dstBinding = 2;
            write.descriptorCount = 2; /* runs on into binding 3 */
            write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            write.pBufferInfo = blocks;
            vkUpdateDescriptorSets(c->device, 1, &write, 0, nullptr);
        }
    }
    return true;
}

bool createPipelines(UsVkAsrContext *c)
{
    const bool inv = c->inverted;
    const struct { const uint32_t *code; size_t size; } modules[kPasses] = {
        {kAsrLuminanceSpirv, sizeof(kAsrLuminanceSpirv)},
        {inv ? kAsrReconstructInvertedSpirv : kAsrReconstructSpirv,
         inv ? sizeof(kAsrReconstructInvertedSpirv) : sizeof(kAsrReconstructSpirv)},
        {inv ? kAsrDepthClipInvertedSpirv : kAsrDepthClipSpirv,
         inv ? sizeof(kAsrDepthClipInvertedSpirv) : sizeof(kAsrDepthClipSpirv)},
        {inv ? kAsrLockInvertedSpirv : kAsrLockSpirv, inv ? sizeof(kAsrLockInvertedSpirv) : sizeof(kAsrLockSpirv)},
        {kAsrAccumulateSpirv, sizeof(kAsrAccumulateSpirv)},
        {kAsrAccumulateSharpenSpirv, sizeof(kAsrAccumulateSharpenSpirv)},
        {kAsrSharpenSpirv, sizeof(kAsrSharpenSpirv)}};
    for (int pass = 0; pass < kPasses; ++pass) {
        c->pipelines[pass] = createPipeline(c->device, modules[pass].code, modules[pass].size,
            c->pipelineLayouts[pass], false);
        if (!c->pipelines[pass])
            return false;
    }
    return true;
}

void clear(VkCommandBuffer cmd, const Image &image, VkClearColorValue value, uint32_t mips = 1)
{
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
    vkCmdClearColorImage(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
}

void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags written, VkPipelineStageFlags to,
    VkAccessFlags wanted)
{
    const VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, written, wanted};
    vkCmdPipelineBarrier(cmd, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

void recordFirstUse(UsVkAsrContext *c, VkCommandBuffer cmd)
{
    clearImages(cmd, {&c->dilatedMotion[0], &c->dilatedMotion[1], &c->lockStatus[0], &c->lockStatus[1],
        &c->history[0], &c->history[1], &c->lumaHistory[0], &c->lumaHistory[1], &c->dilatedDepth, &c->lockLuma,
        &c->newLocks, &c->prepared, &c->masks, &c->noMask, &c->atomicCounter, &c->exposure,
        &c->reconstructedDepth, &c->lanczosLut, &c->biasLut});
    VkImageMemoryBarrier mips{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    mips.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mips.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    mips.srcQueueFamilyIndex = mips.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    mips.image = c->luminance.image;
    mips.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, c->mips, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
        0, nullptr, 1, &mips);

    const VkPipelineStageFlags transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
    barrier(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {kLutWidth, 1, 1};
    vkCmdCopyBufferToImage(cmd, c->upload.buffer, c->lanczosLut.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    copy.bufferOffset = sizeof(int16_t) * kLutWidth;
    copy.imageExtent = {kBiasSize, kBiasSize, 1};
    vkCmdCopyBufferToImage(cmd, c->upload.buffer, c->biasLut.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
}

void updateConstants(UsVkAsrContext *c, const UsVkUpscalerDispatchDesc *d, bool reset)
{
    FrameConstants &k = c->constants;
    const float width = float(d->renderSize.width), height = float(d->renderSize.height);
    k.renderSize[0] = int32_t(d->renderSize.width);
    k.renderSize[1] = int32_t(d->renderSize.height);
    k.maxRenderSize[0] = int32_t(c->maxRender.width);
    k.maxRenderSize[1] = int32_t(c->maxRender.height);
    k.displaySize[0] = int32_t(c->output.width);
    k.displaySize[1] = int32_t(c->output.height);
    k.inputColorSize[0] = int32_t(std::max(d->color.extent.width, d->renderSize.width));
    k.inputColorSize[1] = int32_t(std::max(d->color.extent.height, d->renderSize.height));
    k.lumaMipLevel = kShadingChangeMip;
    k.lumaMipSize[0] = k.maxRenderSize[0] / (2 << kShadingChangeMip);
    k.lumaMipSize[1] = k.maxRenderSize[1] / (2 << kShadingChangeMip);
    k.frameIndex = reset ? 0 : k.frameIndex + 1;

    float nearPlane = d->cameraNear > 0.0f ? d->cameraNear : 0.1f;
    float farPlane = d->cameraFar > nearPlane ? d->cameraFar : 1000.0f;
    if (c->inverted)
        std::swap(nearPlane, farPlane);
    const float q = farPlane / (nearPlane - farPlane);
    const float fov = d->cameraFovVerticalRadians > 0.0f ? d->cameraFovVerticalRadians : 1.0f;
    const float tanHalf = std::tan(0.5f * fov);
    k.deviceToViewDepth[0] = -q;
    k.deviceToViewDepth[1] = q * nearPlane;
    k.deviceToViewDepth[2] = tanHalf * width / height;
    k.deviceToViewDepth[3] = tanHalf;
    k.tanHalfFov = tanHalf * width / height;

    k.jitter[0] = d->jitterOffset.x;
    k.jitter[1] = d->jitterOffset.y;
    k.motionScale[0] = (d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x : width) / width;
    k.motionScale[1] = (d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y : height) / height;
    k.downscaleFactor[0] = width / float(c->output.width);
    k.downscaleFactor[1] = height / float(c->output.height);
    k.previousPreExposure = k.preExposure;
    k.preExposure = d->preExposure > 0.0f ? d->preExposure : 1.0f;
    if (reset)
        k.previousPreExposure = k.preExposure;

    /* The count drifts one step a frame, so a change of render size doesn't unsettle the locks. */
    const float phases = float(usvkUpscalerGetJitterPhaseCount(USVK_SCALER_ASR, d->renderSize.width, c->output.width));
    if (reset || k.jitterPhaseCount == 0.0f)
        k.jitterPhaseCount = phases;
    else
        k.jitterPhaseCount += std::clamp(phases - k.jitterPhaseCount, -1.0f, 1.0f);
    k.deltaTime = std::clamp(d->frameTimeMilliseconds / 1000.0f, 0.0f, 1.0f);
    k.viewSpaceToMeters = d->viewSpaceToMeters > 0.0f ? d->viewSpaceToMeters : 1.0f;
}

} // namespace

UsVkResult usvkAsrCreate(const UsVkUpscalerCreateInfo *info, UsVkAsrContext **outContext)
{
    if (!info || !outContext || !info->device || !info->physicalDevice ||
        !info->maxRenderExtent.width || !info->maxRenderExtent.height ||
        !info->maxOutputExtent.width || !info->maxOutputExtent.height)
        return USVK_ERROR_INVALID_ARGUMENT;
    *outContext = nullptr;
    UsVkAsrContext *c = new (std::nothrow) UsVkAsrContext;
    if (!c)
        return USVK_ERROR_OUT_OF_MEMORY;
    c->physicalDevice = info->physicalDevice;
    c->device = info->device;
    c->inverted = (info->flags & USVK_UPSCALER_FLAG_INVERTED_DEPTH) != 0;
    c->maxRender = info->maxRenderExtent;
    c->output = info->maxOutputExtent;
    if (!createUniforms(c) || !createImages(c) || !createLayouts(c) || !createPipelines(c)) {
        usvkAsrDestroy(c);
        return USVK_ERROR_VULKAN;
    }
    *outContext = c;
    return USVK_OK;
}

UsVkResult usvkAsrDispatch(UsVkAsrContext *c, const UsVkUpscalerDispatchDesc *d)
{
    if (!c || !d || !d->commandBuffer || !d->color.view || !d->depth.view || !d->motionVectors.view ||
        !d->output.view || !d->renderSize.width || !d->renderSize.height ||
        d->renderSize.width > c->maxRender.width || d->renderSize.height > c->maxRender.height ||
        d->outputSize.width != c->output.width || d->outputSize.height != c->output.height)
        return USVK_ERROR_INVALID_ARGUMENT;

    const VkCommandBuffer cmd = d->commandBuffer;
    const uint32_t slot = c->dispatches % kSlots;
    const uint32_t before = c->dispatches & 1u, now = before ^ 1u;
    ++c->dispatches;
    const bool reset = d->reset || !c->initialised;
    const float sharpness = std::clamp(d->sharpness, 0.0f, 1.0f);
    const bool sharpen = sharpness > 0.0f;
    const VkPipelineStageFlags transfer = VK_PIPELINE_STAGE_TRANSFER_BIT, compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkAccessFlags shaderAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    if (reset) {
        if (!c->initialised)
            recordFirstUse(c, cmd);
        c->initialised = true;
        barrier(cmd, transfer | compute, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
        const VkClearColorValue zero{};
        clear(cmd, c->lockStatus[before], zero);
        clear(cmd, c->history[before], zero);
        clear(cmd, c->newLocks, zero);
        clear(cmd, c->luminance, zero, c->mips);
        VkClearColorValue unset{}, farthest{};
        unset.float32[0] = -1.0f;
        unset.float32[1] = 1e8f;
        clear(cmd, c->exposure, unset);
        farthest.uint32[0] = c->inverted ? 0u : 0x3f800000u; /* 1.0 */
        clear(cmd, c->reconstructedDepth, farthest);
        barrier(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, compute, shaderAccess);
    }

    updateConstants(c, d, reset);
    uint8_t *blocks = static_cast<uint8_t *>(c->uniforms.mapped) + kBlockStride * 3 * slot;
    std::memcpy(blocks, &c->constants, sizeof(c->constants));
    PyramidConstants pyramid{};
    const uint32_t groupsX = (d->renderSize.width + 63) / 64, groupsY = (d->renderSize.height + 63) / 64;
    pyramid.mips = 0;
    while (pyramid.mips < 12 && (std::max(d->renderSize.width, d->renderSize.height) >> (pyramid.mips + 1)))
        ++pyramid.mips;
    pyramid.workGroups = groupsX * groupsY;
    pyramid.renderSize[0] = d->renderSize.width;
    pyramid.renderSize[1] = d->renderSize.height;
    std::memcpy(blocks + kBlockStride, &pyramid, sizeof(pyramid));
    const float sharpenConstants[4] = {std::exp2(-2.0f * (1.0f - sharpness)), 0.0f, 0.0f, 0.0f};
    std::memcpy(blocks + kBlockStride * 2, sharpenConstants, sizeof(sharpenConstants));

    const auto external = [](const UsVkImage &image) {
        const VkImageLayout layout = usvkImageLayoutToVkLayout(image.layout);
        return ImageBinding{VK_NULL_HANDLE, image.view,
            layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : layout};
    };
    const auto own = [](const Image &image) {
        return ImageBinding{VK_NULL_HANDLE, image.view, VK_IMAGE_LAYOUT_GENERAL};
    };
    const auto run = [&](Pass pass, uint32_t common, std::initializer_list<ImageBinding> images, uint32_t x, uint32_t y) {
        VkDescriptorImageInfo infos[16];
        VkWriteDescriptorSet writes[2];
        uint32_t count = 0;
        for (const ImageBinding &image : images)
            infos[count++] = {VK_NULL_HANDLE, image.view, image.layout};
        for (uint32_t i = 0; i < 2; ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = c->sets[slot][pass];
            writes[i].dstBinding = i ? kBindings[pass].textures : 0;
            writes[i].descriptorCount = i ? kBindings[pass].surfaces : kBindings[pass].textures;
            writes[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            writes[i].pImageInfo = infos + writes[i].dstBinding;
        }
        vkUpdateDescriptorSets(c->device, 2, writes, 0, nullptr);
        const VkDescriptorSet both[2] = {c->commonSets[slot][common], c->sets[slot][pass]};
        memoryBarrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[pass]);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelineLayouts[pass], 0, 2, both, 0, nullptr);
        vkCmdDispatch(cmd, x, y, 1);
    };

    const ImageBinding colour = external(d->color), depth = external(d->depth), motion = external(d->motionVectors);
    const ImageBinding output = external(d->output);
    const ImageBinding exposure = d->exposure.view ? external(d->exposure) : own(c->exposure);
    const ImageBinding reactive = d->reactiveMask.view ? external(d->reactiveMask) : own(c->noMask);
    const ImageBinding composition = d->transparencyAndComposition.view
        ? external(d->transparencyAndComposition) : own(c->noMask);
    const uint32_t renderX = (d->renderSize.width + 7) / 8, renderY = (d->renderSize.height + 7) / 8;
    const uint32_t outputX = (c->output.width + 7) / 8, outputY = (c->output.height + 7) / 8;

    run(kLuminance, 1, {colour, own(c->atomicCounter), {VK_NULL_HANDLE, c->luminanceMip4, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, c->luminanceMip5, VK_IMAGE_LAYOUT_GENERAL}, own(c->exposure)}, groupsX, groupsY);
    run(kReconstruct, 0, {motion, depth, colour, exposure, own(c->reconstructedDepth), own(c->dilatedDepth),
        own(c->dilatedMotion[now]), own(c->lockLuma)}, renderX, renderY);
    run(kDepthClip, 0, {own(c->reconstructedDepth), own(c->dilatedMotion[now]), own(c->dilatedDepth), reactive,
        composition, own(c->dilatedMotion[before]), motion, colour, depth, exposure, own(c->masks),
        own(c->prepared)}, renderX, renderY);
    run(kLock, 0, {own(c->lockLuma), own(c->newLocks), own(c->reconstructedDepth)}, renderX, renderY);
    run(sharpen ? kAccumulateSharpen : kAccumulate, 0, {exposure, own(c->masks), own(c->dilatedMotion[now]),
        own(c->history[before]), own(c->lockStatus[before]), own(c->prepared), own(c->lanczosLut), own(c->biasLut),
        own(c->luminance), own(c->exposure), own(c->lumaHistory[before]), own(c->newLocks), own(c->history[now]),
        own(c->lockStatus[now]), own(c->lumaHistory[now]), output}, outputX, outputY);
    if (sharpen)
        run(kSharpen, 2, {exposure, own(c->history[now]), output}, outputX, outputY);
    return USVK_OK;
}

uint64_t usvkAsrGetDeviceBytes(const UsVkAsrContext *c)
{
    return c ? c->bytes : 0;
}

void usvkAsrDestroy(UsVkAsrContext *c)
{
    if (!c)
        return;
    vkDestroyImageView(c->device, c->luminanceMip4, nullptr);
    vkDestroyImageView(c->device, c->luminanceMip5, nullptr);
    for (Image *image : {&c->reconstructedDepth, &c->dilatedDepth, &c->dilatedMotion[0], &c->dilatedMotion[1],
             &c->lockLuma, &c->newLocks, &c->lockStatus[0], &c->lockStatus[1], &c->prepared, &c->masks,
             &c->history[0], &c->history[1], &c->lumaHistory[0], &c->lumaHistory[1], &c->luminance,
             &c->atomicCounter, &c->exposure, &c->lanczosLut, &c->biasLut, &c->noMask})
        destroy(c->device, image);
    destroy(c->device, &c->uniforms);
    destroy(c->device, &c->upload);
    for (int pass = 0; pass < kPasses; ++pass) {
        vkDestroyPipeline(c->device, c->pipelines[pass], nullptr);
        vkDestroyPipelineLayout(c->device, c->pipelineLayouts[pass], nullptr);
        vkDestroyDescriptorSetLayout(c->device, c->layouts[pass], nullptr);
    }
    vkDestroyDescriptorSetLayout(c->device, c->commonLayout, nullptr);
    vkDestroyDescriptorPool(c->device, c->pool, nullptr);
    vkDestroySampler(c->device, c->nearest, nullptr);
    vkDestroySampler(c->device, c->linear, nullptr);
    delete c;
}
