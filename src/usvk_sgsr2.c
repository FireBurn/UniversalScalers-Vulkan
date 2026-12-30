/*
 * Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
 * Copyright (c) 2026 Q2RTX FSR Vulkan contributors
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "internal/usvk_sgsr2.h"
#include "internal/usvk_vk.h"
#include "internal/usvk_backend_common.h"
#include "shaders/sgsr2_convert_spv.h"
#include "shaders/sgsr2_upscale_spv.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FFX_VK_SGSR2_RING_SLOTS 8u
#define SGSR2_FLAG_DEPTH_INVERTED 1u

typedef struct FfxVkSgsr2Uniforms {
    uint32_t renderSize[2];
    uint32_t displaySize[2];
    float renderSizeRcp[2];
    float displaySizeRcp[2];
    float jitterOffset[2];
    float motionVectorScale[2];
    float clipToPrevClip[16];
    float preExposure;
    float cameraFovAngleHor;
    float cameraNear;
    float minLerpContribution;
    uint32_t sameCameraFrmNum;
    uint32_t reset;
    float cameraFar;
    uint32_t flags;
} FfxVkSgsr2Uniforms;

typedef struct FfxVkSgsr2Image {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
    bool initialized;
} FfxVkSgsr2Image;

struct FfxVkSgsr2Context {
    VkDevice device;
    VkPhysicalDevice physicalDevice;
    VkAllocationCallbacks allocCallbacks;
    bool hasAllocCallbacks;
    VkBool32 deviceCoherentMemoryEnabled;
    VkPhysicalDeviceMemoryProperties memProps;
    VkExtent2D maxRenderSize;
    VkExtent2D maxDisplaySize;
    VkBool32 depthInverted;

    VkSampler linearSampler;
    VkSampler nearestSampler;
    VkDescriptorPool descriptorPool;

    VkDescriptorSetLayout convertSetLayout;
    VkPipelineLayout convertPipeLayout;
    VkShaderModule convertShader;
    VkPipeline convertPipeline;
    VkDescriptorSet convertSets[FFX_VK_SGSR2_RING_SLOTS];

    VkDescriptorSetLayout upscaleSetLayout;
    VkPipelineLayout upscalePipeLayout;
    VkShaderModule upscaleShader;
    VkPipeline upscalePipeline;
    VkDescriptorSet upscaleSets[FFX_VK_SGSR2_RING_SLOTS];

    VkBuffer uniformBuffer;
    VkDeviceMemory uniformMemory;
    VkMemoryPropertyFlags uniformMemFlags;
    void *uniformMapped;
    VkDeviceSize uniformStride;
    VkDeviceSize nonCoherentAtomSize;

    FfxVkSgsr2Image motionDepthClipAlpha;
    FfxVkSgsr2Image ycocgColor;
    FfxVkSgsr2Image history[2];

    uint32_t historyIndex;
    uint64_t frameIndex;
};

static const VkAllocationCallbacks *ctx_alloc(const FfxVkSgsr2Context *ctx)
{
    return (ctx && ctx->hasAllocCallbacks) ? &ctx->allocCallbacks : NULL;
}

static bool valid_extent(FfxVkPortableExtent2D e)
{
    return e.width > 0u && e.height > 0u;
}

static bool valid_finite(float v)
{
    return isfinite(v);
}

static void destroy_owned_image(FfxVkSgsr2Context *ctx, FfxVkSgsr2Image *img)
{
    const VkAllocationCallbacks *ac = ctx_alloc(ctx);
    if (img->view != VK_NULL_HANDLE)
        vkDestroyImageView(ctx->device, img->view, ac);
    if (img->image != VK_NULL_HANDLE)
        vkDestroyImage(ctx->device, img->image, ac);
    if (img->memory != VK_NULL_HANDLE)
        vkFreeMemory(ctx->device, img->memory, ac);
    memset(img, 0, sizeof(*img));
}

static VkResult create_owned_image(
    FfxVkSgsr2Context *ctx,
    uint32_t width,
    uint32_t height,
    VkFormat format,
    VkImageUsageFlags usage,
    FfxVkSgsr2Image *outImg)
{
    const VkAllocationCallbacks *ac = ctx_alloc(ctx);
    VkImageCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent.width = width;
    ici.extent.height = height;
    ici.extent.depth = 1u;
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult res = vkCreateImage(ctx->device, &ici, ac, &outImg->image);
    if (res != VK_SUCCESS)
        return res;

    VkMemoryRequirements reqs = {0};
    vkGetImageMemoryRequirements(ctx->device, outImg->image, &reqs);
    uint32_t memIdx = ffxVkSelectMemoryTypeIndex(
        &ctx->memProps,
        reqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        ctx->deviceCoherentMemoryEnabled,
        NULL);
    if (memIdx == UINT32_MAX) {
        destroy_owned_image(ctx, outImg);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }

    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = memIdx;
    res = vkAllocateMemory(ctx->device, &mai, ac, &outImg->memory);
    if (res != VK_SUCCESS) {
        destroy_owned_image(ctx, outImg);
        return res;
    }

    res = vkBindImageMemory(ctx->device, outImg->image, outImg->memory, 0u);
    if (res != VK_SUCCESS) {
        destroy_owned_image(ctx, outImg);
        return res;
    }

    VkImageViewCreateInfo vci = {0};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = outImg->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.levelCount = 1u;
    vci.subresourceRange.layerCount = 1u;
    res = vkCreateImageView(ctx->device, &vci, ac, &outImg->view);
    if (res != VK_SUCCESS) {
        destroy_owned_image(ctx, outImg);
        return res;
    }

    outImg->initialized = false;
    return VK_SUCCESS;
}

static VkResult create_compute_stage(
    FfxVkSgsr2Context *ctx,
    const uint32_t *spvWords,
    size_t spvBytes,
    const VkDescriptorSetLayoutBinding *bindings,
    uint32_t bindingCount,
    VkDescriptorSetLayout *outSetLayout,
    VkPipelineLayout *outPipeLayout,
    VkShaderModule *outModule,
    VkPipeline *outPipeline,
    VkDescriptorSet outSets[FFX_VK_SGSR2_RING_SLOTS])
{
    const VkAllocationCallbacks *ac = ctx_alloc(ctx);

    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = bindingCount;
    dslci.pBindings = bindings;
    VkResult res = vkCreateDescriptorSetLayout(ctx->device, &dslci, ac, outSetLayout);
    if (res != VK_SUCCESS)
        return res;

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = outSetLayout;
    res = vkCreatePipelineLayout(ctx->device, &plci, ac, outPipeLayout);
    if (res != VK_SUCCESS)
        return res;

    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spvBytes;
    smci.pCode = spvWords;
    res = vkCreateShaderModule(ctx->device, &smci, ac, outModule);
    if (res != VK_SUCCESS)
        return res;

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = *outModule;
    cpci.stage.pName = "main";
    cpci.layout = *outPipeLayout;
    res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1u, &cpci, ac, outPipeline);
    if (res != VK_SUCCESS)
        return res;

    VkDescriptorSetLayout layouts[FFX_VK_SGSR2_RING_SLOTS];
    for (uint32_t i = 0u; i < FFX_VK_SGSR2_RING_SLOTS; ++i)
        layouts[i] = *outSetLayout;

    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->descriptorPool;
    dsai.descriptorSetCount = FFX_VK_SGSR2_RING_SLOTS;
    dsai.pSetLayouts = layouts;
    return vkAllocateDescriptorSets(ctx->device, &dsai, outSets);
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

FfxVkPortableResult ffxVkSgsr2Create(
    const FfxVkSgsr2CreateInfo *createInfo,
    FfxVkSgsr2Context **outContext)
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

    FfxVkSgsr2Context *ctx = (FfxVkSgsr2Context *)calloc(1u, sizeof(*ctx));
    if (!ctx)
        return FFX_VK_PORTABLE_ERROR_OUT_OF_MEMORY;

    ctx->device = createInfo->deviceInfo.device;
    ctx->physicalDevice = createInfo->deviceInfo.physicalDevice;
    ctx->deviceCoherentMemoryEnabled = createInfo->deviceInfo.deviceCoherentMemoryEnabled;
    if (createInfo->deviceInfo.allocationCallbacks) {
        ctx->allocCallbacks = *createInfo->deviceInfo.allocationCallbacks;
        ctx->hasAllocCallbacks = true;
    }
    ctx->maxRenderSize = (VkExtent2D){createInfo->maxRenderSize.width, createInfo->maxRenderSize.height};
    ctx->maxDisplaySize = (VkExtent2D){createInfo->maxDisplaySize.width, createInfo->maxDisplaySize.height};
    ctx->depthInverted = createInfo->depthInverted;

    vkGetPhysicalDeviceMemoryProperties(ctx->physicalDevice, &ctx->memProps);
    VkPhysicalDeviceProperties devProps = {0};
    vkGetPhysicalDeviceProperties(ctx->physicalDevice, &devProps);

    VkDeviceSize minUboAlign = devProps.limits.minUniformBufferOffsetAlignment;
    if (minUboAlign < 16u)
        minUboAlign = 16u;
    ctx->nonCoherentAtomSize = devProps.limits.nonCoherentAtomSize > 0u
        ? devProps.limits.nonCoherentAtomSize : 64u;
    VkDeviceSize rawStride = sizeof(FfxVkSgsr2Uniforms);
    ctx->uniformStride = (rawStride + minUboAlign - 1u) & ~(minUboAlign - 1u);

    const VkAllocationCallbacks *ac = ctx_alloc(ctx);

    /* Linear + nearest samplers. */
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
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(ctx->device, &sci, ac, &ctx->nearestSampler) != VK_SUCCESS) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    VkDescriptorPoolSize poolSizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2u * FFX_VK_SGSR2_RING_SLOTS},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6u * FFX_VK_SGSR2_RING_SLOTS},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4u * FFX_VK_SGSR2_RING_SLOTS},
    };
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2u * FFX_VK_SGSR2_RING_SLOTS;
    dpci.poolSizeCount = 3u;
    dpci.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(ctx->device, &dpci, ac, &ctx->descriptorPool) != VK_SUCCESS) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    const VkDescriptorSetLayoutBinding convertBindings[6] = {
        {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    if (create_compute_stage(
            ctx,
            kSgsr2ConvertSpirv,
            sizeof(kSgsr2ConvertSpirv),
            convertBindings,
            6u,
            &ctx->convertSetLayout,
            &ctx->convertPipeLayout,
            &ctx->convertShader,
            &ctx->convertPipeline,
            ctx->convertSets) != VK_SUCCESS) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    const VkDescriptorSetLayoutBinding upscaleBindings[6] = {
        {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    if (create_compute_stage(
            ctx,
            kSgsr2UpscaleSpirv,
            sizeof(kSgsr2UpscaleSpirv),
            upscaleBindings,
            6u,
            &ctx->upscaleSetLayout,
            &ctx->upscalePipeLayout,
            &ctx->upscaleShader,
            &ctx->upscalePipeline,
            ctx->upscaleSets) != VK_SUCCESS) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    /* Uniform ring buffer. */
    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = ctx->uniformStride * FFX_VK_SGSR2_RING_SLOTS;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bci, ac, &ctx->uniformBuffer) != VK_SUCCESS) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }
    VkMemoryRequirements uReqs = {0};
    vkGetBufferMemoryRequirements(ctx->device, ctx->uniformBuffer, &uReqs);
    uint32_t uMemIdx = ffxVkSelectMemoryTypeIndex(
        &ctx->memProps,
        uReqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        ctx->deviceCoherentMemoryEnabled,
        &ctx->uniformMemFlags);
    if (uMemIdx == UINT32_MAX) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_OUT_OF_MEMORY;
    }
    VkMemoryAllocateInfo uMai = {0};
    uMai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    uMai.allocationSize = uReqs.size;
    uMai.memoryTypeIndex = uMemIdx;
    if (vkAllocateMemory(ctx->device, &uMai, ac, &ctx->uniformMemory) != VK_SUCCESS ||
        vkBindBufferMemory(ctx->device, ctx->uniformBuffer, ctx->uniformMemory, 0u) != VK_SUCCESS ||
        vkMapMemory(ctx->device, ctx->uniformMemory, 0u, bci.size, 0u, &ctx->uniformMapped) != VK_SUCCESS) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    /* Intermediate and ping-pong history images allocated upfront. */
    if (create_owned_image(
            ctx,
            ctx->maxRenderSize.width,
            ctx->maxRenderSize.height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
            &ctx->motionDepthClipAlpha) != VK_SUCCESS ||
        create_owned_image(
            ctx,
            ctx->maxRenderSize.width,
            ctx->maxRenderSize.height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
            &ctx->ycocgColor) != VK_SUCCESS ||
        create_owned_image(
            ctx,
            ctx->maxDisplaySize.width,
            ctx->maxDisplaySize.height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &ctx->history[0]) != VK_SUCCESS ||
        create_owned_image(
            ctx,
            ctx->maxDisplaySize.width,
            ctx->maxDisplaySize.height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &ctx->history[1]) != VK_SUCCESS) {
        ffxVkSgsr2Destroy(ctx);
        return FFX_VK_PORTABLE_ERROR_VULKAN;
    }

    *outContext = ctx;
    return FFX_VK_PORTABLE_OK;
}

FfxVkPortableResult ffxVkSgsr2Dispatch(
    FfxVkSgsr2Context *context,
    const FfxVkSgsr2DispatchInfo *dispatchInfo)
{
    if (!context || !dispatchInfo)
        return FFX_VK_PORTABLE_ERROR_INVALID_POINTER;
    if (dispatchInfo->structSize != sizeof(*dispatchInfo))
        return FFX_VK_PORTABLE_ERROR_INVALID_STRUCT_SIZE;
    if (dispatchInfo->commandBuffer == VK_NULL_HANDLE ||
        dispatchInfo->color.view == VK_NULL_HANDLE ||
        dispatchInfo->depth.view == VK_NULL_HANDLE ||
        dispatchInfo->motionVectors.view == VK_NULL_HANDLE ||
        dispatchInfo->output.image == VK_NULL_HANDLE ||
        dispatchInfo->output.view == VK_NULL_HANDLE)
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    if (!valid_extent(dispatchInfo->renderSize) || !valid_extent(dispatchInfo->displaySize))
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    if (dispatchInfo->renderSize.width > context->maxRenderSize.width ||
        dispatchInfo->renderSize.height > context->maxRenderSize.height ||
        dispatchInfo->displaySize.width > context->maxDisplaySize.width ||
        dispatchInfo->displaySize.height > context->maxDisplaySize.height)
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    if (!valid_finite(dispatchInfo->jitterOffset.x) || !valid_finite(dispatchInfo->jitterOffset.y) ||
        !valid_finite(dispatchInfo->motionVectorScale.x) || !valid_finite(dispatchInfo->motionVectorScale.y) ||
        !valid_finite(dispatchInfo->preExposure) || dispatchInfo->preExposure <= 0.0f)
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;

    const uint32_t slot = (uint32_t)(context->frameIndex % FFX_VK_SGSR2_RING_SLOTS);
    const VkDeviceSize uboOffset = (VkDeviceSize)slot * context->uniformStride;
    FfxVkSgsr2Uniforms ubo = {0};
    ubo.renderSize[0] = dispatchInfo->renderSize.width;
    ubo.renderSize[1] = dispatchInfo->renderSize.height;
    ubo.displaySize[0] = dispatchInfo->displaySize.width;
    ubo.displaySize[1] = dispatchInfo->displaySize.height;
    ubo.renderSizeRcp[0] = 1.0f / (float)dispatchInfo->renderSize.width;
    ubo.renderSizeRcp[1] = 1.0f / (float)dispatchInfo->renderSize.height;
    ubo.displaySizeRcp[0] = 1.0f / (float)dispatchInfo->displaySize.width;
    ubo.displaySizeRcp[1] = 1.0f / (float)dispatchInfo->displaySize.height;
    ubo.jitterOffset[0] = dispatchInfo->jitterOffset.x;
    ubo.jitterOffset[1] = dispatchInfo->jitterOffset.y;
    ubo.motionVectorScale[0] = dispatchInfo->motionVectorScale.x;
    ubo.motionVectorScale[1] = dispatchInfo->motionVectorScale.y;
    /* Identity fallback for optional clipToPrevClip. */
    ubo.clipToPrevClip[0] = 1.0f;
    ubo.clipToPrevClip[5] = 1.0f;
    ubo.clipToPrevClip[10] = 1.0f;
    ubo.clipToPrevClip[15] = 1.0f;
    ubo.preExposure = dispatchInfo->preExposure > 0.0f ? dispatchInfo->preExposure : 1.0f;
    ubo.cameraFovAngleHor = dispatchInfo->cameraFovHorizontalRadians > 0.0f
        ? dispatchInfo->cameraFovHorizontalRadians : 1.5707963f;
    ubo.cameraNear = dispatchInfo->cameraNear > 0.0f ? dispatchInfo->cameraNear : 0.1f;
    ubo.cameraFar = dispatchInfo->cameraFar > ubo.cameraNear ? dispatchInfo->cameraFar : 10000.0f;
    ubo.minLerpContribution = dispatchInfo->minLerpContribution;
    ubo.sameCameraFrmNum = dispatchInfo->sameCameraFrame ? 1u : 0u;
    const bool doReset = (dispatchInfo->reset != VK_FALSE) || (context->frameIndex == 0u);
    ubo.reset = doReset ? 1u : 0u;
    ubo.flags = context->depthInverted ? SGSR2_FLAG_DEPTH_INVERTED : 0u;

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

    const uint32_t prevHistIdx = context->historyIndex;
    const uint32_t currHistIdx = 1u - context->historyIndex;
    FfxVkSgsr2Image *prevHist = &context->history[prevHistIdx];
    FfxVkSgsr2Image *currHist = &context->history[currHistIdx];
    VkCommandBuffer cmd = dispatchInfo->commandBuffer;

    /* Ensure prevHist & currHist have valid initial layouts and cleared on reset. */
    if (!prevHist->initialized || doReset) {
        record_image_barrier(
            cmd,
            prevHist->image,
            prevHist->initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT);
        VkClearColorValue zero = {{0.0f, 0.0f, 0.0f, 0.0f}};
        VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(cmd, prevHist->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &rng);
        record_image_barrier(
            cmd,
            prevHist->image,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT);
        prevHist->initialized = true;
    }
    record_image_barrier(
        cmd,
        currHist->image,
        currHist->initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        currHist->initialized ? VK_ACCESS_SHADER_READ_BIT : 0u,
        VK_ACCESS_SHADER_WRITE_BIT);
    currHist->initialized = true;

    record_image_barrier(
        cmd,
        context->motionDepthClipAlpha.image,
        context->motionDepthClipAlpha.initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        context->motionDepthClipAlpha.initialized ? VK_ACCESS_SHADER_READ_BIT : 0u,
        VK_ACCESS_SHADER_WRITE_BIT);
    context->motionDepthClipAlpha.initialized = true;

    record_image_barrier(
        cmd,
        context->ycocgColor.image,
        context->ycocgColor.initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        context->ycocgColor.initialized ? VK_ACCESS_SHADER_READ_BIT : 0u,
        VK_ACCESS_SHADER_WRITE_BIT);
    context->ycocgColor.initialized = true;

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

    /* Update descriptors for Pass 1 (Convert) & Pass 2 (Upscale). */
    VkDescriptorBufferInfo bufInfo = {context->uniformBuffer, uboOffset, sizeof(FfxVkSgsr2Uniforms)};
    VkDescriptorImageInfo cColor = {context->nearestSampler, dispatchInfo->color.view, sampled_layout(&dispatchInfo->color)};
    VkDescriptorImageInfo cDepth = {context->nearestSampler, dispatchInfo->depth.view, sampled_layout(&dispatchInfo->depth)};
    VkDescriptorImageInfo cMotion = {context->nearestSampler, dispatchInfo->motionVectors.view, sampled_layout(&dispatchInfo->motionVectors)};
    VkDescriptorImageInfo cMdaOut = {VK_NULL_HANDLE, context->motionDepthClipAlpha.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo cYcocgOut = {VK_NULL_HANDLE, context->ycocgColor.view, VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorImageInfo uPrevHist = {context->linearSampler, prevHist->view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo uMdaIn = {context->linearSampler, context->motionDepthClipAlpha.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo uYcocgIn = {context->nearestSampler, context->ycocgColor.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo uSceneOut = {VK_NULL_HANDLE, dispatchInfo->output.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo uCurrHist = {VK_NULL_HANDLE, currHist->view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[12];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0u; i < 6u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = context->convertSets[slot];
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &bufInfo;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &cColor;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &cDepth;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[3].pImageInfo = &cMotion;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[4].pImageInfo = &cMdaOut;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[5].pImageInfo = &cYcocgOut;

    for (uint32_t i = 0u; i < 6u; ++i) {
        writes[6u + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[6u + i].dstSet = context->upscaleSets[slot];
        writes[6u + i].dstBinding = i;
        writes[6u + i].descriptorCount = 1u;
    }
    writes[6].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[6].pBufferInfo = &bufInfo;
    writes[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[7].pImageInfo = &uPrevHist;
    writes[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[8].pImageInfo = &uMdaIn;
    writes[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[9].pImageInfo = &uYcocgIn;
    writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[10].pImageInfo = &uSceneOut;
    writes[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[11].pImageInfo = &uCurrHist;

    vkUpdateDescriptorSets(context->device, 12u, writes, 0u, NULL);

    /* Pass 1: Convert (8x8 threads per group covering renderSize). */
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->convertPipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->convertPipeLayout, 0u, 1u, &context->convertSets[slot], 0u, NULL);
    vkCmdDispatch(
        cmd,
        (dispatchInfo->renderSize.width + 7u) / 8u,
        (dispatchInfo->renderSize.height + 7u) / 8u,
        1u);

    /* Barrier Pass 1 -> Pass 2 on internal buffers. */
    record_image_barrier(
        cmd,
        context->motionDepthClipAlpha.image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT);
    record_image_barrier(
        cmd,
        context->ycocgColor.image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT);

    /* Pass 2: Upscale (8x8 threads per group covering displaySize). */
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->upscalePipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->upscalePipeLayout, 0u, 1u, &context->upscaleSets[slot], 0u, NULL);
    vkCmdDispatch(
        cmd,
        (dispatchInfo->displaySize.width + 7u) / 8u,
        (dispatchInfo->displaySize.height + 7u) / 8u,
        1u);

    /* Make output & new history visible to subsequent passes. */
    record_image_barrier(
        cmd,
        currHist->image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT);
    record_image_barrier(
        cmd,
        dispatchInfo->output.image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);

    context->historyIndex = currHistIdx;
    context->frameIndex += 1u;
    return FFX_VK_PORTABLE_OK;
}

void ffxVkSgsr2Destroy(FfxVkSgsr2Context *context)
{
    if (!context)
        return;
    const VkAllocationCallbacks *ac = ctx_alloc(context);
    if (context->device != VK_NULL_HANDLE) {
        destroy_owned_image(context, &context->motionDepthClipAlpha);
        destroy_owned_image(context, &context->ycocgColor);
        destroy_owned_image(context, &context->history[0]);
        destroy_owned_image(context, &context->history[1]);

        if (context->uniformMapped && context->uniformMemory != VK_NULL_HANDLE)
            vkUnmapMemory(context->device, context->uniformMemory);
        if (context->uniformBuffer != VK_NULL_HANDLE)
            vkDestroyBuffer(context->device, context->uniformBuffer, ac);
        if (context->uniformMemory != VK_NULL_HANDLE)
            vkFreeMemory(context->device, context->uniformMemory, ac);

        if (context->upscalePipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(context->device, context->upscalePipeline, ac);
        if (context->upscaleShader != VK_NULL_HANDLE)
            vkDestroyShaderModule(context->device, context->upscaleShader, ac);
        if (context->upscalePipeLayout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(context->device, context->upscalePipeLayout, ac);
        if (context->upscaleSetLayout != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(context->device, context->upscaleSetLayout, ac);

        if (context->convertPipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(context->device, context->convertPipeline, ac);
        if (context->convertShader != VK_NULL_HANDLE)
            vkDestroyShaderModule(context->device, context->convertShader, ac);
        if (context->convertPipeLayout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(context->device, context->convertPipeLayout, ac);
        if (context->convertSetLayout != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(context->device, context->convertSetLayout, ac);

        if (context->descriptorPool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(context->device, context->descriptorPool, ac);
        if (context->nearestSampler != VK_NULL_HANDLE)
            vkDestroySampler(context->device, context->nearestSampler, ac);
        if (context->linearSampler != VK_NULL_HANDLE)
            vkDestroySampler(context->device, context->linearSampler, ac);
    }
    free(context);
}
