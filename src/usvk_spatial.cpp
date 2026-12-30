/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 */

#include "internal/usvk_spatial.h"
#include "internal/usvk_vk.h"
#include "internal/usvk_native.h"
#include "shaders/fsr1_easu_spv.h"
#include "shaders/fsr1_rcas_spv.h"
#include "shaders/sgsr1_spv.h"

#include <algorithm>
#include <new>

using namespace usvk;

namespace {

constexpr uint32_t kSlots = 8; /* dispatches whose descriptors may still be in use */

struct Constants {
    uint32_t inputSize[2];
    uint32_t outputSize[2];
    float sharpness;
    float preExposure;
    uint32_t hdr;
    uint32_t lastPass;
};

} // namespace

struct UsVkSpatialContext : Device {
    bool hdr = false;
    bool initialised = false;
    uint32_t dispatches = 0;
    UsVkExtent2D maxOutput{};
    Image sharpenInput;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline scale = VK_NULL_HANDLE;
    VkPipeline sharpen = VK_NULL_HANDLE; /* FSR 1 only */
    VkDescriptorSet sets[kSlots * 2] = {};
};

namespace {

bool build(UsVkSpatialContext *c, UsVkScalerId scaler)
{
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlots * 2}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlots * 2}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = kSlots * 2;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    if (vkCreateSampler(c->device, &sampler, nullptr, &c->sampler) != VK_SUCCESS ||
        vkCreateDescriptorPool(c->device, &pool, nullptr, &c->pool) != VK_SUCCESS ||
        !createSetLayout(c->device, 1, 1, &c->setLayout) ||
        !createPipelineLayout(c->device, c->setLayout, sizeof(Constants), &c->pipelineLayout))
        return false;

    VkDescriptorSetLayout layouts[kSlots * 2];
    std::fill(std::begin(layouts), std::end(layouts), c->setLayout);
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = c->pool;
    allocate.descriptorSetCount = kSlots * 2;
    allocate.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(c->device, &allocate, c->sets) != VK_SUCCESS)
        return false;

    if (scaler == USVK_SCALER_SGSR1) {
        c->scale = createPipeline(c->device, kSgsr1Spirv, sizeof(kSgsr1Spirv), c->pipelineLayout, false);
        return c->scale != VK_NULL_HANDLE;
    }
    c->scale = createPipeline(c->device, kFsr1EasuSpirv, sizeof(kFsr1EasuSpirv), c->pipelineLayout, false);
    c->sharpen = createPipeline(c->device, kFsr1RcasSpirv, sizeof(kFsr1RcasSpirv), c->pipelineLayout, false);
    return c->scale != VK_NULL_HANDLE && c->sharpen != VK_NULL_HANDLE &&
        createImage(c, c->maxOutput.width, c->maxOutput.height, VK_FORMAT_R16G16B16A16_SFLOAT, &c->sharpenInput);
}

} // namespace

UsVkResult usvkSpatialCreate(const UsVkUpscalerCreateInfo *info, UsVkSpatialContext **outContext)
{
    if (!info || !outContext || !info->device || !info->physicalDevice ||
        !info->maxOutputExtent.width || !info->maxOutputExtent.height)
        return USVK_ERROR_INVALID_ARGUMENT;
    *outContext = nullptr;
    UsVkSpatialContext *c = new (std::nothrow) UsVkSpatialContext;
    if (!c)
        return USVK_ERROR_OUT_OF_MEMORY;
    c->physicalDevice = info->physicalDevice;
    c->device = info->device;
    c->hdr = (info->flags & USVK_UPSCALER_FLAG_HDR_INPUT) != 0;
    c->maxOutput = info->maxOutputExtent;
    if (!build(c, info->scaler)) {
        usvkSpatialDestroy(c);
        return USVK_ERROR_VULKAN;
    }
    *outContext = c;
    return USVK_OK;
}

UsVkResult usvkSpatialDispatch(UsVkSpatialContext *c, const UsVkUpscalerDispatchDesc *d)
{
    if (!c || !d || !d->commandBuffer || !d->color.view || !d->output.view ||
        !d->renderSize.width || !d->renderSize.height || !d->outputSize.width || !d->outputSize.height ||
        d->outputSize.width > c->maxOutput.width || d->outputSize.height > c->maxOutput.height)
        return USVK_ERROR_INVALID_ARGUMENT;

    const VkCommandBuffer cmd = d->commandBuffer;
    const float sharpness = std::clamp(d->sharpness, 0.0f, 1.0f);
    const bool sharpen = c->sharpen != VK_NULL_HANDLE && sharpness > 0.0f;
    Constants constants{};
    constants.inputSize[0] = d->renderSize.width;
    constants.inputSize[1] = d->renderSize.height;
    constants.outputSize[0] = d->outputSize.width;
    constants.outputSize[1] = d->outputSize.height;
    constants.sharpness = sharpness;
    constants.preExposure = d->preExposure > 0.0f ? d->preExposure : 1.0f;
    constants.hdr = c->hdr;
    constants.lastPass = !sharpen;

    if (sharpen && !c->initialised) {
        clearImages(cmd, {&c->sharpenInput});
        c->initialised = true;
    }

    const auto external = [](const UsVkImage &image, VkSampler sampler) {
        const VkImageLayout layout = usvkImageLayoutToVkLayout(image.layout);
        return ImageBinding{sampler, image.view, layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : layout};
    };
    const auto run = [&](VkPipeline pipeline, VkDescriptorSet set, const ImageBinding &from, const ImageBinding &to) {
        const ImageBinding images[2] = {from, to};
        writeSet(c->device, set, images, 1, 1);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelineLayout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, c->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
        vkCmdDispatch(cmd, (d->outputSize.width + 7) / 8, (d->outputSize.height + 7) / 8, 1);
    };

    const VkDescriptorSet *sets = &c->sets[(c->dispatches++ % kSlots) * 2];
    const ImageBinding input = external(d->color, c->sampler), output = external(d->output, VK_NULL_HANDLE);
    if (sharpen) {
        const VkImageView middle = c->sharpenInput.view;
        run(c->scale, sets[0], input, {VK_NULL_HANDLE, middle, VK_IMAGE_LAYOUT_GENERAL});
        run(c->sharpen, sets[1], {c->sampler, middle, VK_IMAGE_LAYOUT_GENERAL}, output);
    } else {
        run(c->scale, sets[0], input, output);
    }
    return USVK_OK;
}

uint64_t usvkSpatialGetDeviceBytes(const UsVkSpatialContext *c)
{
    return c ? c->bytes : 0;
}

void usvkSpatialDestroy(UsVkSpatialContext *c)
{
    if (!c)
        return;
    destroy(c->device, &c->sharpenInput);
    vkDestroyPipeline(c->device, c->scale, nullptr);
    vkDestroyPipeline(c->device, c->sharpen, nullptr);
    vkDestroyPipelineLayout(c->device, c->pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(c->device, c->setLayout, nullptr);
    vkDestroyDescriptorPool(c->device, c->pool, nullptr);
    vkDestroySampler(c->device, c->sampler, nullptr);
    delete c;
}
