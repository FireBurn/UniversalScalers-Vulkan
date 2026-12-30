/*
 * The MIT License(MIT)
 *
 * Copyright(c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Copyright(c) 2026 Q2RTX FSR Vulkan contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "internal/usvk_nis.h"
#include "internal/usvk_vk.h"
#include "internal/usvk_backend_common.h"
#include "shaders/nis_scaler_spv.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FFX_VK_NIS_RING_SLOTS 8u
#define NIS_BLOCK_WIDTH 32u
#define NIS_BLOCK_HEIGHT 24u

typedef struct FfxVkNisUniforms {
    float kDetectRatio;
    float kDetectThres;
    float kMinContrastRatio;
    float kRatioNorm;

    float kContrastBoost;
    float kEps;
    float kSharpStartY;
    float kSharpScaleY;

    float kSharpStrengthMin;
    float kSharpStrengthScale;
    float kSharpLimitMin;
    float kSharpLimitScale;

    float kScaleX;
    float kScaleY;
    float kDstNormX;
    float kDstNormY;

    float kSrcNormX;
    float kSrcNormY;
    uint32_t kInputViewportOriginX;
    uint32_t kInputViewportOriginY;

    uint32_t kInputViewportWidth;
    uint32_t kInputViewportHeight;
    uint32_t kOutputViewportOriginX;
    uint32_t kOutputViewportOriginY;

    uint32_t kOutputViewportWidth;
    uint32_t kOutputViewportHeight;
    uint32_t kHdrMode;
    float kPreExposure;

    float kInvPreExposure;
    float reserved0;
    float reserved1;
    float reserved2;
} FfxVkNisUniforms;

struct FfxVkNisContext {
    VkDevice device;
    VkPhysicalDevice physicalDevice;
    VkAllocationCallbacks allocCallbacks;
    bool hasAllocCallbacks;
    VkBool32 deviceCoherentMemoryEnabled;
    VkBool32 hdrLinear;
    VkExtent2D maxRenderSize;
    VkExtent2D maxDisplaySize;

    VkSampler linearSampler;
    VkDescriptorPool descriptorPool;
    VkDescriptorSetLayout setLayout;
    VkPipelineLayout pipeLayout;
    VkShaderModule shaderModule;
    VkPipeline pipeline;
    VkDescriptorSet descriptorSets[FFX_VK_NIS_RING_SLOTS];

    VkBuffer uniformBuffer;
    VkDeviceMemory uniformMemory;
    VkMemoryPropertyFlags uniformMemFlags;
    void *uniformMapped;
    VkDeviceSize uniformStride;
    VkDeviceSize nonCoherentAtomSize;

    uint64_t frameIndex;
};

static const VkAllocationCallbacks *ctx_alloc(const FfxVkNisContext *ctx)
{
    return (ctx && ctx->hasAllocCallbacks) ? &ctx->allocCallbacks : NULL;
}

static bool valid_extent(FfxVkPortableExtent2D e)
{
    return e.width > 0u && e.height > 0u;
}

static float clampf_nis(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void fill_nis_config(
    FfxVkNisUniforms *cfg,
    uint32_t inW,
    uint32_t inH,
    uint32_t inTexW,
    uint32_t inTexH,
    uint32_t outW,
    uint32_t outH,
    uint32_t outTexW,
    uint32_t outTexH,
    float sharpness,
    float preExposure,
    bool hdrLinear)
{
    memset(cfg, 0, sizeof(*cfg));
    float s = clampf_nis(sharpness, 0.0f, 1.0f);
    float slider = s - 0.5f;
    float maxScale = (slider >= 0.0f) ? 1.25f : 1.75f;
    float minScale = (slider >= 0.0f) ? 1.25f : 1.0f;
    float limitScale = (slider >= 0.0f) ? 1.25f : 1.0f;

    cfg->kDetectRatio = 2.0f * 1127.0f / 1024.0f;
    float kDetectThres = 64.0f / 1024.0f;
    float kMinContrastRatio = 2.0f;
    float kMaxContrastRatio = 10.0f;
    float kSharpStartY = 0.45f;
    float kSharpEndY = 0.9f;
    float kSharpStrengthMin = fmaxf(0.0f, 0.4f + slider * minScale * 1.2f);
    float kSharpStrengthMax = 1.6f + slider * maxScale * 1.8f;
    float kSharpLimitMin = fmaxf(0.1f, 0.14f + slider * limitScale * 0.32f);
    float kSharpLimitMax = 0.5f + slider * limitScale * 0.6f;

    if (hdrLinear) {
        kDetectThres = 32.0f / 1024.0f;
        kMinContrastRatio = 1.5f;
        kMaxContrastRatio = 5.0f;
        kSharpStartY = 0.3f;
        kSharpEndY = 0.5f;
        kSharpStrengthMin = fmaxf(0.0f, 0.4f + slider * minScale * 1.1f);
        kSharpStrengthMax = 2.2f + slider * maxScale * 1.8f;
        kSharpLimitMin = fmaxf(0.06f, 0.10f + slider * limitScale * 0.28f);
        kSharpLimitMax = 0.6f + slider * limitScale * 0.6f;
    }

    cfg->kDetectThres = kDetectThres;
    cfg->kMinContrastRatio = kMinContrastRatio;
    cfg->kRatioNorm = 1.0f / (kMaxContrastRatio - kMinContrastRatio);
    cfg->kContrastBoost = 1.0f;
    cfg->kEps = 1.0f / 255.0f;
    cfg->kSharpStartY = kSharpStartY;
    cfg->kSharpScaleY = 1.0f / (kSharpEndY - kSharpStartY);
    cfg->kSharpStrengthMin = kSharpStrengthMin;
    cfg->kSharpStrengthScale = kSharpStrengthMax - kSharpStrengthMin;
    cfg->kSharpLimitMin = kSharpLimitMin;
    cfg->kSharpLimitScale = kSharpLimitMax - kSharpLimitMin;

    cfg->kScaleX = (float)inW / (float)outW;
    cfg->kScaleY = (float)inH / (float)outH;
    cfg->kDstNormX = 1.0f / (float)outTexW;
    cfg->kDstNormY = 1.0f / (float)outTexH;
    cfg->kSrcNormX = 1.0f / (float)inTexW;
    cfg->kSrcNormY = 1.0f / (float)inTexH;
    cfg->kInputViewportWidth = inW;
    cfg->kInputViewportHeight = inH;
    cfg->kOutputViewportWidth = outW;
    cfg->kOutputViewportHeight = outH;
    cfg->kHdrMode = hdrLinear ? 1u : 0u;
    cfg->kPreExposure = preExposure;
    cfg->kInvPreExposure = 1.0f / preExposure;
}

static void record_image_barrier(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags srcStage,
    VkPipelineStageFlags dstStage,
    VkAccessFlags srcAccess,
    VkAccessFlags dstAccess)
{
    VkImageMemoryBarrier barrier = {0};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.levelCount = 1u;
    barrier.subresourceRange.layerCount = 1u;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0u, 0u, NULL, 0u, NULL, 1u, &barrier);
}

FfxVkPortableResult ffxVkNisCreate(
    const FfxVkNisCreateInfo *createInfo,
    FfxVkNisContext **outContext)
{
    if (!createInfo || !outContext)
        return FFX_VK_PORTABLE_ERROR_INVALID_POINTER;
    *outContext = NULL;
    if (createInfo->structSize != sizeof(*createInfo))
        return FFX_VK_PORTABLE_ERROR_INVALID_STRUCT_SIZE;
    if (createInfo->deviceInfo.structSize != sizeof(createInfo->deviceInfo))
        return FFX_VK_PORTABLE_ERROR_INVALID_STRUCT_SIZE;
    if (createInfo->deviceInfo.physicalDevice == VK_NULL_HANDLE ||
        createInfo->deviceInfo.device == VK_NULL_HANDLE)
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    if (!valid_extent(createInfo->maxRenderSize) || !valid_extent(createInfo->maxDisplaySize))
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;

    FfxVkNisContext *ctx = (FfxVkNisContext *)calloc(1u, sizeof(*ctx));
    if (!ctx)
        return FFX_VK_PORTABLE_ERROR_OUT_OF_MEMORY;

    ctx->device = createInfo->deviceInfo.device;
    ctx->physicalDevice = createInfo->deviceInfo.physicalDevice;
    ctx->deviceCoherentMemoryEnabled = createInfo->deviceInfo.deviceCoherentMemoryEnabled;
    ctx->hdrLinear = createInfo->hdrLinear;
    if (createInfo->deviceInfo.allocationCallbacks) {
        ctx->allocCallbacks = *createInfo->deviceInfo.allocationCallbacks;
        ctx->hasAllocCallbacks = true;
    }
    ctx->maxRenderSize = (VkExtent2D){createInfo->maxRenderSize.width, createInfo->maxRenderSize.height};
    ctx->maxDisplaySize = (VkExtent2D){createInfo->maxDisplaySize.width, createInfo->maxDisplaySize.height};

    VkPhysicalDeviceMemoryProperties memProps = {0};
    vkGetPhysicalDeviceMemoryProperties(ctx->physicalDevice, &memProps);
    VkPhysicalDeviceProperties devProps = {0};
    vkGetPhysicalDeviceProperties(ctx->physicalDevice, &devProps);
    VkDeviceSize minUboAlign = devProps.limits.minUniformBufferOffsetAlignment;
    if (minUboAlign < 16u)
        minUboAlign = 16u;
    ctx->nonCoherentAtomSize = devProps.limits.nonCoherentAtomSize > 0u
        ? devProps.limits.nonCoherentAtomSize : 64u;
    ctx->uniformStride = (sizeof(FfxVkNisUniforms) + minUboAlign - 1u) & ~(minUboAlign - 1u);

    const VkAllocationCallbacks *ac = ctx_alloc(ctx);

    VkSamplerCreateInfo sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1.0f;
    if (vkCreateSampler(ctx->device, &sci, ac, &ctx->linearSampler) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkDescriptorPoolSize poolSizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, FFX_VK_NIS_RING_SLOTS},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, FFX_VK_NIS_RING_SLOTS},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, FFX_VK_NIS_RING_SLOTS},
    };
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = FFX_VK_NIS_RING_SLOTS;
    dpci.poolSizeCount = 3u;
    dpci.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(ctx->device, &dpci, ac, &ctx->descriptorPool) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    const VkDescriptorSetLayoutBinding bindings[3] = {
        {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3u;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dslci, ac, &ctx->setLayout) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &ctx->setLayout;
    if (vkCreatePipelineLayout(ctx->device, &plci, ac, &ctx->pipeLayout) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(kNisScalerSpirv);
    smci.pCode = kNisScalerSpirv;
    if (vkCreateShaderModule(ctx->device, &smci, ac, &ctx->shaderModule) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = ctx->shaderModule;
    cpci.stage.pName = "main";
    cpci.layout = ctx->pipeLayout;
    if (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1u, &cpci, ac, &ctx->pipeline) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkDescriptorSetLayout layouts[FFX_VK_NIS_RING_SLOTS];
    for (uint32_t i = 0u; i < FFX_VK_NIS_RING_SLOTS; ++i)
        layouts[i] = ctx->setLayout;
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->descriptorPool;
    dsai.descriptorSetCount = FFX_VK_NIS_RING_SLOTS;
    dsai.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, ctx->descriptorSets) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = ctx->uniformStride * FFX_VK_NIS_RING_SLOTS;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bci, ac, &ctx->uniformBuffer) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkMemoryRequirements uReqs = {0};
    vkGetBufferMemoryRequirements(ctx->device, ctx->uniformBuffer, &uReqs);
    uint32_t memIdx = ffxVkSelectMemoryTypeIndex(
        &memProps,
        uReqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        ctx->deviceCoherentMemoryEnabled,
        &ctx->uniformMemFlags);
    if (memIdx == UINT32_MAX) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_OUT_OF_MEMORY;
    }
    VkMemoryAllocateInfo uMai = {0};
    uMai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    uMai.allocationSize = uReqs.size;
    uMai.memoryTypeIndex = memIdx;
    if (vkAllocateMemory(ctx->device, &uMai, ac, &ctx->uniformMemory) != VK_SUCCESS ||
        vkBindBufferMemory(ctx->device, ctx->uniformBuffer, ctx->uniformMemory, 0u) != VK_SUCCESS ||
        vkMapMemory(ctx->device, ctx->uniformMemory, 0u, bci.size, 0u, &ctx->uniformMapped) != VK_SUCCESS) {
        ffxVkNisDestroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    *outContext = ctx;
    return FFX_VK_PORTABLE_OK;
}

FfxVkPortableResult ffxVkNisDispatch(
    FfxVkNisContext *context,
    const FfxVkNisDispatchInfo *dispatchInfo)
{
    if (!context || !dispatchInfo)
        return FFX_VK_PORTABLE_ERROR_INVALID_POINTER;
    if (dispatchInfo->structSize != sizeof(*dispatchInfo))
        return FFX_VK_PORTABLE_ERROR_INVALID_STRUCT_SIZE;
    if (dispatchInfo->commandBuffer == VK_NULL_HANDLE ||
        dispatchInfo->color.view == VK_NULL_HANDLE ||
        dispatchInfo->output.image == VK_NULL_HANDLE ||
        dispatchInfo->output.view == VK_NULL_HANDLE)
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    if (!valid_extent(dispatchInfo->renderSize) || !valid_extent(dispatchInfo->displaySize))
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    if (dispatchInfo->renderSize.width > context->maxRenderSize.width ||
        dispatchInfo->renderSize.height > context->maxRenderSize.height ||
        dispatchInfo->displaySize.width > context->maxDisplaySize.width ||
        dispatchInfo->displaySize.height > context->maxDisplaySize.height ||
        dispatchInfo->renderSize.width > dispatchInfo->displaySize.width ||
        dispatchInfo->renderSize.height > dispatchInfo->displaySize.height)
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    if (!isfinite(dispatchInfo->sharpness) || !isfinite(dispatchInfo->preExposure) ||
        dispatchInfo->preExposure < 0.0f)
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;

    const float preExp = dispatchInfo->preExposure > 0.0f ? dispatchInfo->preExposure : 1.0f;
    const uint32_t inTexW = dispatchInfo->color.extent.width > 0u
        ? dispatchInfo->color.extent.width : dispatchInfo->renderSize.width;
    const uint32_t inTexH = dispatchInfo->color.extent.height > 0u
        ? dispatchInfo->color.extent.height : dispatchInfo->renderSize.height;
    const uint32_t outTexW = dispatchInfo->output.extent.width > 0u
        ? dispatchInfo->output.extent.width : dispatchInfo->displaySize.width;
    const uint32_t outTexH = dispatchInfo->output.extent.height > 0u
        ? dispatchInfo->output.extent.height : dispatchInfo->displaySize.height;

    FfxVkNisUniforms ubo;
    fill_nis_config(
        &ubo,
        dispatchInfo->renderSize.width,
        dispatchInfo->renderSize.height,
        inTexW,
        inTexH,
        dispatchInfo->displaySize.width,
        dispatchInfo->displaySize.height,
        outTexW,
        outTexH,
        dispatchInfo->sharpness,
        preExp,
        context->hdrLinear == VK_TRUE);

    const uint32_t slot = (uint32_t)(context->frameIndex % FFX_VK_NIS_RING_SLOTS);
    const VkDeviceSize uboOffset = (VkDeviceSize)slot * context->uniformStride;
    memcpy((uint8_t *)context->uniformMapped + uboOffset, &ubo, sizeof(ubo));
    if ((context->uniformMemFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u) {
        VkMappedMemoryRange range = {0};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = context->uniformMemory;
        range.offset = (uboOffset / context->nonCoherentAtomSize) * context->nonCoherentAtomSize;
        VkDeviceSize end = uboOffset + sizeof(ubo);
        range.size = ((end - range.offset + context->nonCoherentAtomSize - 1u) / context->nonCoherentAtomSize) *
                     context->nonCoherentAtomSize;
        vkFlushMappedMemoryRanges(context->device, 1u, &range);
    }

    VkCommandBuffer cmd = dispatchInfo->commandBuffer;
    record_image_barrier(
        cmd,
        dispatchInfo->output.image,
        dispatchInfo->output.state == FFX_VK_PORTABLE_RESOURCE_STATE_UNDEFINED
            ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u,
        VK_ACCESS_SHADER_WRITE_BIT);

    VkDescriptorBufferInfo bufInfo = {context->uniformBuffer, uboOffset, sizeof(FfxVkNisUniforms)};
    VkDescriptorImageInfo inImg = {context->linearSampler, dispatchInfo->color.view, sampled_layout(&dispatchInfo->color)};
    VkDescriptorImageInfo outImg = {VK_NULL_HANDLE, dispatchInfo->output.view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[3];
    memset(writes, 0, sizeof(writes));
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = context->descriptorSets[slot];
    writes[0].dstBinding = 0u;
    writes[0].descriptorCount = 1u;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &bufInfo;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = context->descriptorSets[slot];
    writes[1].dstBinding = 1u;
    writes[1].descriptorCount = 1u;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &inImg;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = context->descriptorSets[slot];
    writes[2].dstBinding = 2u;
    writes[2].descriptorCount = 1u;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &outImg;

    vkUpdateDescriptorSets(context->device, 3u, writes, 0u, NULL);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->pipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->pipeLayout, 0u, 1u, &context->descriptorSets[slot], 0u, NULL);
    vkCmdDispatch(
        cmd,
        (dispatchInfo->displaySize.width + NIS_BLOCK_WIDTH - 1u) / NIS_BLOCK_WIDTH,
        (dispatchInfo->displaySize.height + NIS_BLOCK_HEIGHT - 1u) / NIS_BLOCK_HEIGHT,
        1u);

    record_image_barrier(
        cmd,
        dispatchInfo->output.image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);

    context->frameIndex += 1u;
    return FFX_VK_PORTABLE_OK;
}

void ffxVkNisDestroy(FfxVkNisContext *context)
{
    if (!context)
        return;
    const VkAllocationCallbacks *ac = ctx_alloc(context);
    if (context->device != VK_NULL_HANDLE) {
        if (context->uniformMapped && context->uniformMemory != VK_NULL_HANDLE)
            vkUnmapMemory(context->device, context->uniformMemory);
        if (context->uniformBuffer != VK_NULL_HANDLE)
            vkDestroyBuffer(context->device, context->uniformBuffer, ac);
        if (context->uniformMemory != VK_NULL_HANDLE)
            vkFreeMemory(context->device, context->uniformMemory, ac);
        if (context->pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(context->device, context->pipeline, ac);
        if (context->shaderModule != VK_NULL_HANDLE)
            vkDestroyShaderModule(context->device, context->shaderModule, ac);
        if (context->pipeLayout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(context->device, context->pipeLayout, ac);
        if (context->setLayout != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(context->device, context->setLayout, ac);
        if (context->descriptorPool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(context->device, context->descriptorPool, ac);
        if (context->linearSampler != VK_NULL_HANDLE)
            vkDestroySampler(context->device, context->linearSampler, ac);
    }
    free(context);
}
