/*
 * Copyright (c) 2026 Q2RTX FSR Vulkan contributors
 * SPDX-License-Identifier: MIT
 */

#include "internal/usvk_dlssg.h"
#include "internal/usvk_vk.h"
#include "internal/usvk_xefg.h"
#include "usvk_framegen.h"
#include "usvk_mlfg.h"
#include "internal/usvk_fsr3_bridge.h"
#include "internal/usvk_backend_common.h"
#include "internal/usvk_framegen_error.h"
#include "internal/usvk_native.h"
#include "shaders/framegen_flow_motion_spv.h"

#include "ffx_interface.h"
#include "ffx_frameinterpolation.h"
#include "ffx_opticalflow.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeCreatePipeline(
    FfxInterface*, FfxShaderBlob*, const FfxPipelineDescription*, FfxUInt32, FfxPipelineState*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeDestroyPipeline(
    FfxInterface*, FfxPipelineState*, FfxUInt32);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeCreateResource(
    FfxInterface*, const FfxCreateResourceDescription*, FfxUInt32, FfxResourceInternal*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeDestroyResource(
    FfxInterface*, FfxResourceInternal, FfxUInt32);
extern "C" FfxApiResource ffxVkFsr3_3_1_5BridgeGetResource(
    FfxInterface*, FfxResourceInternal);
extern "C" FfxApiResourceDescription ffxVkFsr3_3_1_5BridgeGetResourceDescription(
    FfxInterface*, FfxResourceInternal);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeRegisterResource(
    FfxInterface*, const FfxApiResource*, FfxUInt32, FfxResourceInternal*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeUnregisterResources(
    FfxInterface*, FfxCommandList, FfxUInt32);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeScheduleGpuJob(
    FfxInterface*, const FfxGpuJobDescription*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeExecuteGpuJobs(
    FfxInterface*, FfxCommandList, FfxUInt32);
extern "C" FfxVersionNumber ffxVkFsr3_3_1_5BridgeGetSDKVersion(FfxInterface*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeCreateBackendContext(
    FfxInterface*, FfxEffect, FfxEffectBindlessConfig*, FfxUInt32*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeDestroyBackendContext(FfxInterface*, FfxUInt32);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeGetDeviceCapabilities(
    FfxInterface*, FfxDeviceCapabilities*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeGetEffectGpuMemoryUsage(
    FfxInterface*, FfxUInt32, FfxApiEffectMemoryUsage*);
extern "C" FfxErrorCode ffxVkFsr3_3_1_5BridgeStageConstantBufferData(
    FfxInterface*, void*, FfxUInt32, FfxConstantBuffer*);
FfxErrorCode usvkFrameInterpolationStoreSource(FfxFrameInterpolationContext* context, FfxCommandList commandList,
    const FfxApiResource* source, uint64_t frameID, bool reset);
extern "C" FfxApiResource ffxVkFsr3_3_1_5BridgeResolveResource(
    FfxVkFsr3_3_1_5Bridge*, FfxVkFsr3_3_1_5Resource);

namespace {

struct OwnedSharedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize allocationSize = 0u;
    FfxVkFsr3_3_1_5Resource imported{};
    FfxApiResource resource{};
};

static UsVkResult result_from_ffx(FfxErrorCode result)
{
    if (result == FFX_OK)
        return USVK_OK;
    if (result == static_cast<FfxErrorCode>(FFX_ERROR_OUT_OF_MEMORY))
        return USVK_ERROR_OUT_OF_MEMORY;
    if (result == static_cast<FfxErrorCode>(FFX_ERROR_INVALID_POINTER) ||
        result == static_cast<FfxErrorCode>(FFX_ERROR_INVALID_ARGUMENT))
        return USVK_ERROR_INVALID_ARGUMENT;
    return USVK_ERROR_VULKAN;
}

static VkFormat to_vk_format(FfxApiSurfaceFormat format)
{
    switch (format) {
    case FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
    case FFX_API_SURFACE_FORMAT_R16G16_SINT: return VK_FORMAT_R16G16_SINT;
    case FFX_API_SURFACE_FORMAT_R16G16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
    case FFX_API_SURFACE_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
    case FFX_API_SURFACE_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
    case FFX_API_SURFACE_FORMAT_R8_UINT: return VK_FORMAT_R8_UINT;
    default: return VK_FORMAT_UNDEFINED;
    }
}

static FfxApiSurfaceFormat to_ffx_format(VkFormat format)
{
    switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM: return FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_UNORM: return FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
    default: return FFX_API_SURFACE_FORMAT_UNKNOWN;
    }
}

static uint32_t find_memory_type(VkPhysicalDevice physicalDevice, uint32_t bits,
                                 VkMemoryPropertyFlags required)
{
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &properties);
    return ffxVkSelectMemoryTypeIndex(&properties, bits, required, VK_FALSE, nullptr);
}

static bool make_shared_image(VkPhysicalDevice physicalDevice, VkDevice device,
                              FfxVkFsr3_3_1_5Bridge* bridge,
                              const FfxApiResourceDescription& description,
                              OwnedSharedImage* outImage)
{
    if (!outImage || !bridge || description.type != FFX_API_RESOURCE_TYPE_TEXTURE2D) {
        std::fprintf(stderr, "FSR3.1.6 shared resource is not a 2D image: type=%u format=%u extent=%ux%u\n",
                     description.type, description.format, description.width, description.height);
        return false;
    }
    const VkFormat format = to_vk_format(static_cast<FfxApiSurfaceFormat>(description.format));
    if (format == VK_FORMAT_UNDEFINED || description.width == 0u || description.height == 0u) {
        std::fprintf(stderr, "FSR3.1.6 shared image unsupported: format=%u extent=%ux%u mip=%u\n",
                     description.format, description.width, description.height, description.mipCount);
        return false;
    }
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = {description.width, description.height, 1u};
    imageInfo.mipLevels = description.mipCount ? description.mipCount : 1u;
    imageInfo.arrayLayers = 1u;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(device, &imageInfo, nullptr, &outImage->image) != VK_SUCCESS) {
        std::fprintf(stderr, "FSR3.1.6 shared image vkCreateImage failed: format=%d\n", (int)format);
        return false;
    }
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device, outImage->image, &requirements);
    VkMemoryAllocateInfo allocationInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocationInfo.allocationSize = requirements.size;
    allocationInfo.memoryTypeIndex = find_memory_type(
        physicalDevice, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (allocationInfo.memoryTypeIndex == UINT32_MAX ||
        vkAllocateMemory(device, &allocationInfo, nullptr, &outImage->memory) != VK_SUCCESS ||
        vkBindImageMemory(device, outImage->image, outImage->memory, 0u) != VK_SUCCESS) {
        std::fprintf(stderr, "FSR3.1.6 shared image allocation/bind failed: format=%d bits=%x\n",
                     (int)format, requirements.memoryTypeBits);
        return false;
    }
    outImage->allocationSize = requirements.size;
    FfxVkFsr3_3_1_5ImportedImageDescription imported{};
    imported.image = outImage->image;
    imported.format = format;
    imported.width = description.width;
    imported.height = description.height;
    imported.mipCount = imageInfo.mipLevels;
    imported.arrayLayers = 1u;
    imported.layout = VK_IMAGE_LAYOUT_GENERAL;
    imported.state = FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS;
    imported.usage = imageInfo.usage;
    outImage->imported = ffxVkFsr3_3_1_5BridgeImportImage(bridge, &imported);
    outImage->resource = ffxVkFsr3_3_1_5BridgeResolveResource(bridge, outImage->imported);
    if (!outImage->imported.resource || !outImage->resource.resource) {
        std::fprintf(stderr, "FSR3.1.6 shared image bridge import failed: format=%d extent=%ux%u\n",
                     (int)format, description.width, description.height);
        return false;
    }
    return true;
}

static void destroy_shared_image(VkDevice device, FfxVkFsr3_3_1_5Bridge* bridge,
                                 OwnedSharedImage* image)
{
    if (!image)
        return;
    if (bridge && image->imported.resource)
        ffxVkFsr3_3_1_5BridgeReleaseImportedImage(bridge, image->imported);
    if (image->memory)
        vkFreeMemory(device, image->memory, nullptr);
    if (image->image)
        vkDestroyImage(device, image->image, nullptr);
    *image = {};
}

static void initialize_backend(FfxInterface* backend, FfxVkFsr3_3_1_5Bridge* bridge)
{
    backend->device = bridge;
    backend->fpGetSDKVersion = ffxVkFsr3_3_1_5BridgeGetSDKVersion;
    backend->fpCreateBackendContext = ffxVkFsr3_3_1_5BridgeCreateBackendContext;
    backend->fpDestroyBackendContext = ffxVkFsr3_3_1_5BridgeDestroyBackendContext;
    backend->fpGetDeviceCapabilities = ffxVkFsr3_3_1_5BridgeGetDeviceCapabilities;
    backend->fpGetEffectGpuMemoryUsage = ffxVkFsr3_3_1_5BridgeGetEffectGpuMemoryUsage;
    backend->fpStageConstantBufferDataFunc = ffxVkFsr3_3_1_5BridgeStageConstantBufferData;
    backend->fpCreateResource = ffxVkFsr3_3_1_5BridgeCreateResource;
    backend->fpDestroyResource = ffxVkFsr3_3_1_5BridgeDestroyResource;
    backend->fpGetResource = ffxVkFsr3_3_1_5BridgeGetResource;
    backend->fpGetResourceDescription = ffxVkFsr3_3_1_5BridgeGetResourceDescription;
    backend->fpRegisterResource = ffxVkFsr3_3_1_5BridgeRegisterResource;
    backend->fpUnregisterResources = ffxVkFsr3_3_1_5BridgeUnregisterResources;
    backend->fpScheduleGpuJob = ffxVkFsr3_3_1_5BridgeScheduleGpuJob;
    backend->fpExecuteGpuJobs = ffxVkFsr3_3_1_5BridgeExecuteGpuJobs;
    backend->fpCreatePipeline = ffxVkFsr3_3_1_5BridgeCreatePipeline;
    backend->fpDestroyPipeline = ffxVkFsr3_3_1_5BridgeDestroyPipeline;
}

static bool valid_image(const UsVkFrameGenImage& image,
                        VkFormat format, uint32_t width, uint32_t height, bool writable)
{
    const VkImageUsageFlags required = writable ?
        (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT) : VK_IMAGE_USAGE_SAMPLED_BIT;
    return image.image != VK_NULL_HANDLE && image.format == format &&
           image.width >= width && image.height >= height &&
           (image.usage & required) == required;
}

static bool valid_motion_image(const UsVkFrameGenImage& image,
                               uint32_t width, uint32_t height)
{
    /* The SDK contract consumes XY motion. Q2RTX stores the same normalized
     * float XY pair in FLAT_MOTION.RG while retaining depth derivatives in BA;
     * sampled SPIR-V has no storage-image format restriction on this input. */
    return (image.format == VK_FORMAT_R16G16_SFLOAT || image.format == VK_FORMAT_R32G32_SFLOAT ||
            image.format == VK_FORMAT_R16G16B16A16_SFLOAT) &&
           valid_image(image, image.format, width, height, false);
}

static bool finite_value(float value)
{
    return std::isfinite(value);
}

static bool finite_positive_value(float value)
{
    return finite_value(value) && value > 0.0f;
}

static bool finite_nonnegative_value(float value)
{
    return finite_value(value) && value >= 0.0f;
}

static bool finite_vector3(const float value[3])
{
    return finite_value(value[0]) && finite_value(value[1]) && finite_value(value[2]);
}

static FfxVkFsr3_3_1_5Resource import_frame_image(
    FfxVkFsr3_3_1_5Bridge* bridge,
    const UsVkFrameGenImage& image, bool writable)
{
    FfxVkFsr3_3_1_5ImportedImageDescription description{};
    description.image = image.image;
    description.format = image.format;
    description.width = image.width;
    description.height = image.height;
    description.mipCount = 1u;
    description.arrayLayers = 1u;
    description.layout = image.layout;
    description.state = writable ? FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS :
                                   FFX_VK_FSR3_3_1_5_RESOURCE_STATE_COMPUTE_READ;
    description.usage = image.usage;
    return ffxVkFsr3_3_1_5BridgeImportImage(bridge, &description);
}

static void initialize_shared_image_layouts(
    VkCommandBuffer commandBuffer, const OwnedSharedImage* images, uint32_t count)
{
    VkImageMemoryBarrier barriers[5]{};
    for (uint32_t index = 0u; index < count; ++index) {
        barriers[index].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[index].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barriers[index].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[index].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barriers[index].image = images[index].image;
        barriers[index].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[index].subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
        barriers[index].subresourceRange.layerCount = 1u;
    }
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr,
                         0u, nullptr, count, barriers);
}

/* Pictures the size of the display that stand in for the caller's, when the backend or the device can't use its format. */
struct Stage {
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool blit = false; /* between formats that hold the channels differently */
    usvk::Image color;
    usvk::Image output;
};

constexpr VkImageUsageFlags kStageUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

static bool device_supports(VkPhysicalDevice physicalDevice, VkFormat format, VkFormatFeatureFlags features)
{
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &properties);
    return (properties.optimalTilingFeatures & features) == features;
}

/* The format to generate in, and how to get there. False if there is no way. */
static bool choose_format(VkPhysicalDevice physicalDevice, bool forFfx, VkFormat format, Stage* stage)
{
    const auto usable = [&](VkFormat f) {
        return (!forFfx || to_ffx_format(f) != FFX_API_SURFACE_FORMAT_UNKNOWN) &&
            device_supports(physicalDevice, f, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
    };
    const bool srgb = format == VK_FORMAT_R8G8B8A8_SRGB || format == VK_FORMAT_B8G8R8A8_SRGB;
    const bool bgra = format == VK_FORMAT_B8G8R8A8_SRGB || format == VK_FORMAT_B8G8R8A8_UNORM;
    if (srgb) {
        /* A copy keeps the encoded values. Swapped red and blue come out in their places again. */
        stage->format = bgra && usable(VK_FORMAT_B8G8R8A8_UNORM) ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
        return true;
    }
    if (usable(format))
        return true;
    stage->blit = true;
    stage->format = !bgra && usable(VK_FORMAT_A2B10G10R10_UNORM_PACK32) ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
        : bgra ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R16G16B16A16_SFLOAT;
    return device_supports(physicalDevice, format, VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT) &&
        device_supports(physicalDevice, stage->format, VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT);
}

static void copy_picture(VkCommandBuffer cmd, VkImage from, VkImageLayout fromLayout, VkImage to, VkImageLayout toLayout,
    uint32_t width, uint32_t height, bool blit)
{
    VkImageMemoryBarrier barriers[2]{};
    for (VkImageMemoryBarrier& barrier : barriers) {
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    }
    barriers[0].image = from;
    barriers[0].oldLayout = fromLayout;
    barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barriers[1].image = to;
    barriers[1].oldLayout = toLayout;
    barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0u, 0u, nullptr, 0u, nullptr, 2u, barriers);
    const VkImageSubresourceLayers layers{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    if (blit) {
        const VkOffset3D corner{static_cast<int32_t>(width), static_cast<int32_t>(height), 1};
        const VkImageBlit region{layers, {{}, corner}, layers, {{}, corner}};
        vkCmdBlitImage(cmd, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1u, &region, VK_FILTER_NEAREST);
    } else {
        const VkImageCopy region{layers, {}, layers, {}, {width, height, 1u}};
        vkCmdCopyImage(cmd, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1u, &region);
    }
    for (VkImageMemoryBarrier& barrier : barriers) {
        barrier.srcAccessMask = barrier.newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ? VK_ACCESS_TRANSFER_WRITE_BIT : 0u;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        std::swap(barrier.oldLayout, barrier.newLayout);
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0u, 0u, nullptr, 0u, nullptr, 2u, barriers);
}

/* Callers that leave the layout out mean GENERAL. */
static VkImageLayout layout_of(const UsVkFrameGenImage& image)
{
    return image.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : image.layout;
}

} // namespace

struct UsVkFrameGenContext {
    UsVkFunctions functions = *usvkVk;
    UsVkFrameGenBackend backendKind = USVK_FRAMEGEN_BACKEND_FSR3;
    UsVkMlfgContext* mlfg = nullptr;
    UsVkDlssgContext* dlssg = nullptr;
    UsVkXefgContext* xefg = nullptr;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t maxRenderWidth = 0u;
    uint32_t maxRenderHeight = 0u;
    uint32_t displayWidth = 0u;
    uint32_t displayHeight = 0u;
    FfxVkFsr3_3_1_5Bridge* bridge = nullptr;
    FfxInterface backend{};
    FfxOpticalflowContext opticalFlow{};
    FfxFrameInterpolationContext interpolation{};
    bool opticalFlowCreated = false;
    bool interpolationCreated = false;
    bool colorOnly = false;
    bool staged = false;
    bool ownImagesReady = false;
    VkFormat userFormat = VK_FORMAT_UNDEFINED;
    VkImage userColorImage = VK_NULL_HANDLE;
    usvk::Device own{};
    Stage stage{};
    usvk::Image flatDepth{};
    usvk::Image flowMotion{}; /* what the optical flow found, or still */
    VkImageView flowView = VK_NULL_HANDLE;
    VkSampler flowSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout flowSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout flowLayout = VK_NULL_HANDLE;
    VkPipeline flowPipeline = VK_NULL_HANDLE;
    VkDescriptorPool flowPool = VK_NULL_HANDLE;
    VkDescriptorSet flowSet = VK_NULL_HANDLE;
    bool initialized = false;
    bool prepared = false;
    uint64_t frameId = 0u;
    uint64_t importFrameId = 0u;
    uint32_t renderWidth = 0u;
    uint32_t renderHeight = 0u;
    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    VkImage preparedColorImage = VK_NULL_HANDLE;
    VkImage preparedDepthImage = VK_NULL_HANDLE;
    VkImage preparedMotionVectorImage = VK_NULL_HANDLE;
    FfxApiResource color{};
    OwnedSharedImage opticalFlowVector{};
    OwnedSharedImage opticalFlowScd{};
    OwnedSharedImage dilatedDepth{};
    OwnedSharedImage dilatedMotionVectors{};
    OwnedSharedImage reconstructedPreviousDepth{};
    std::vector<FfxVkFsr3_3_1_5Resource> pendingImports;
    struct RetainedFrame {
        uint64_t frameId = 0u;
        std::vector<FfxVkFsr3_3_1_5Resource> imports;
    };
    std::vector<RetainedFrame> retainedFrames;
};

extern "C" const UsVkFunctions* usvkFrameGenGetFunctions(const UsVkFrameGenContext* context)
{
    return context ? &context->functions : nullptr;
}

static FfxErrorCode create_flow(UsVkFrameGenContext* context, const char** failureStage)
{
    context->bridge = ffxVkFsr3_3_1_5CreateBridgeWithPhysicalDevice(context->physicalDevice, context->device, nullptr);
    if (!context->bridge)
        return static_cast<FfxErrorCode>(FFX_ERROR_OUT_OF_MEMORY);
    initialize_backend(&context->backend, context->bridge);
    FfxOpticalflowContextDescription description{};
    description.backendInterface = context->backend;
    description.resolution = {context->displayWidth, context->displayHeight};
    FfxErrorCode result = ffxOpticalflowContextCreate(&context->opticalFlow, &description);
    context->opticalFlowCreated = result == FFX_OK;
    FfxOpticalflowSharedResourceDescriptions shared{};
    if (result == FFX_OK)
        result = ffxOpticalflowGetSharedResourceDescriptions(&context->opticalFlow, &shared);
    if (result != FFX_OK)
        return result;
    if (make_shared_image(context->physicalDevice, context->device, context->bridge,
                          shared.opticalFlowVector.resourceDescription, &context->opticalFlowVector) &&
        make_shared_image(context->physicalDevice, context->device, context->bridge,
                          shared.opticalFlowSCD.resourceDescription, &context->opticalFlowScd))
        return FFX_OK;
    *failureStage = "could not allocate its images";
    return static_cast<FfxErrorCode>(FFX_ERROR_OUT_OF_MEMORY);
}

static UsVkResult create_context(
    const UsVkFrameGenCreateInfo* createInfo,
    UsVkFrameGenContext** outContext)
{
    if (createInfo->backend == USVK_FRAMEGEN_BACKEND_FSR4_ML ||
        createInfo->backend == USVK_FRAMEGEN_BACKEND_DLSS ||
        createInfo->backend == USVK_FRAMEGEN_BACKEND_XESS) {
        UsVkFrameGenContext* context = new (std::nothrow) UsVkFrameGenContext;
        if (!context)
            return USVK_ERROR_OUT_OF_MEMORY;
        context->backendKind = createInfo->backend;
        context->physicalDevice = createInfo->physicalDevice;
        context->device = createInfo->device;
        context->maxRenderWidth = createInfo->maxRenderWidth;
        context->maxRenderHeight = createInfo->maxRenderHeight;
        context->displayWidth = createInfo->displayWidth;
        context->displayHeight = createInfo->displayHeight;
        context->colorFormat = createInfo->colorFormat;
        const UsVkResult mlRes = createInfo->backend == USVK_FRAMEGEN_BACKEND_DLSS
            ? usvkDlssgCreate(createInfo, &context->dlssg)
            : createInfo->backend == USVK_FRAMEGEN_BACKEND_XESS ? usvkXefgCreate(createInfo, &context->xefg)
            : usvkMlfgCreate(createInfo, &context->mlfg);
        if (mlRes != USVK_OK || (!context->mlfg && !context->dlssg && !context->xefg)) {
            delete context;
            return (mlRes != USVK_OK) ? mlRes : USVK_ERROR_INTERNAL;
        }
        *outContext = context;
        return USVK_OK;
    }

    if (createInfo->backend != USVK_FRAMEGEN_BACKEND_FSR3 ||
        to_ffx_format(createInfo->colorFormat) == FFX_API_SURFACE_FORMAT_UNKNOWN)
        return USVK_ERROR_INVALID_ARGUMENT;

    UsVkFrameGenContext* context = new (std::nothrow) UsVkFrameGenContext;
    if (!context)
        return USVK_ERROR_OUT_OF_MEMORY;
    context->backendKind = USVK_FRAMEGEN_BACKEND_FSR3;
    context->physicalDevice = createInfo->physicalDevice;
    context->device = createInfo->device;
    context->maxRenderWidth = createInfo->maxRenderWidth;
    context->maxRenderHeight = createInfo->maxRenderHeight;
    context->displayWidth = createInfo->displayWidth;
    context->displayHeight = createInfo->displayHeight;
    context->colorFormat = createInfo->colorFormat;
    const char* failureStage = "could not create its Vulkan objects";
    FfxErrorCode result = create_flow(context, &failureStage);
    FfxFrameInterpolationContextDescription interpolationDescription{};
    interpolationDescription.backendInterface = context->backend;
    interpolationDescription.maxRenderSize = {createInfo->maxRenderWidth, createInfo->maxRenderHeight};
    interpolationDescription.displaySize = {createInfo->displayWidth, createInfo->displayHeight};
    interpolationDescription.backBufferFormat = to_ffx_format(context->colorFormat);
    interpolationDescription.previousInterpolationSourceFormat = to_ffx_format(context->colorFormat);
    if (result == FFX_OK)
        result = ffxFrameInterpolationContextCreate(&context->interpolation, &interpolationDescription);
    if (result == FFX_OK)
        context->interpolationCreated = true;
    FfxFrameInterpolationSharedResourceDescriptions interpolationShared{};
    if (result == FFX_OK)
        result = ffxFrameInterpolationGetSharedResourceDescriptions(&context->interpolation,
                                                                     &interpolationShared);
    if (result == FFX_OK)
        failureStage = "could not allocate its images";
    if (result == FFX_OK && !make_shared_image(context->physicalDevice, context->device, context->bridge,
                                                interpolationShared.dilatedDepth.resourceDescription,
                                                &context->dilatedDepth))
        result = static_cast<FfxErrorCode>(FFX_ERROR_OUT_OF_MEMORY);
    if (result == FFX_OK && !make_shared_image(context->physicalDevice, context->device, context->bridge,
                                                interpolationShared.dilatedMotionVectors.resourceDescription,
                                                &context->dilatedMotionVectors))
        result = static_cast<FfxErrorCode>(FFX_ERROR_OUT_OF_MEMORY);
    if (result == FFX_OK && !make_shared_image(context->physicalDevice, context->device, context->bridge,
                                                interpolationShared.reconstructedPrevNearestDepth.resourceDescription,
                                                &context->reconstructedPreviousDepth))
        result = static_cast<FfxErrorCode>(FFX_ERROR_OUT_OF_MEMORY);
    if (result != FFX_OK) {
        const char* why = ffxVkFsr3_3_1_5BridgeGetError(context->bridge);
        usvkFrameGenSetError(createInfo, why[0] ? why : failureStage);
        usvkFrameGenDestroy(context);
        return result_from_ffx(result);
    }
    *outContext = context;
    return USVK_OK;
}

static UsVkResult get_backend_memory_usage(
    const UsVkFrameGenContext* context,
    uint64_t* outTotalBytes,
    uint64_t* outAliasableBytes)
{
    if (context->backendKind == USVK_FRAMEGEN_BACKEND_FSR4_ML)
        return usvkMlfgGetMemoryUsage(context->mlfg, outTotalBytes, outAliasableBytes);
    if (context->backendKind == USVK_FRAMEGEN_BACKEND_DLSS) {
        if (outTotalBytes) *outTotalBytes = usvkDlssgGetDeviceBytes(context->dlssg);
        if (outAliasableBytes) *outAliasableBytes = 0u;
        return USVK_OK;
    }
    if (context->backendKind == USVK_FRAMEGEN_BACKEND_XESS) {
        if (outTotalBytes) *outTotalBytes = usvkXefgGetDeviceBytes(context->xefg);
        if (outAliasableBytes) *outAliasableBytes = 0u;
        return USVK_OK;
    }
    if (!context->opticalFlowCreated ||
        !context->interpolationCreated || !context->backend.fpGetEffectGpuMemoryUsage)
        return USVK_ERROR_INVALID_ARGUMENT;

    FfxApiEffectMemoryUsage bridgeUsage{};
    const FfxErrorCode result = context->backend.fpGetEffectGpuMemoryUsage(
        const_cast<FfxInterface*>(&context->backend), 0u, &bridgeUsage);
    if (result != FFX_OK)
        return result_from_ffx(result);

    const uint64_t sharedUsage = context->opticalFlowVector.allocationSize +
        context->opticalFlowScd.allocationSize + context->dilatedDepth.allocationSize +
        context->dilatedMotionVectors.allocationSize +
        context->reconstructedPreviousDepth.allocationSize;
    if (outTotalBytes) *outTotalBytes = bridgeUsage.totalUsageInBytes + sharedUsage;
    if (outAliasableBytes) *outAliasableBytes = bridgeUsage.aliasableUsageInBytes;
    return USVK_OK;
}

extern "C" UsVkResult
usvkFrameGenGetMemoryUsage(
    const UsVkFrameGenContext* context,
    uint64_t* outTotalBytes,
    uint64_t* outAliasableBytes)
{
    if (!context || (!outTotalBytes && !outAliasableBytes))
        return USVK_ERROR_INVALID_ARGUMENT;
    const UsVkResult result = get_backend_memory_usage(context, outTotalBytes, outAliasableBytes);
    if (result == USVK_OK && outTotalBytes)
        *outTotalBytes += context->own.bytes;
    return result;
}

/* AMD numbers these differently, and has none for a plain gamma. */
static FfxApiBackbufferTransferFunction to_ffx_transfer(UsVkFrameGenTransferFunction transfer)
{
    switch (transfer) {
    case USVK_FRAMEGEN_TRANSFER_PQ: return FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ;
    case USVK_FRAMEGEN_TRANSFER_SCRGB: return FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SCRGB;
    default: return FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
    }
}

/* Imports the images of a frame and finds the motion between it and the last one. Without somewhere to put them, depth
 * and motion are left to the backend. */
static UsVkResult begin_flow(UsVkFrameGenContext* context, const UsVkFrameGenPrepareDesc* info,
                             FfxApiResource* outDepth, FfxApiResource* outMotion)
{
    ffxVkFsr3_3_1_5BridgeBeginFrame(context->bridge, info->frameIndex);
    if (!context->initialized) {
        const OwnedSharedImage shared[] = {
            context->opticalFlowVector, context->opticalFlowScd, context->dilatedDepth,
            context->dilatedMotionVectors, context->reconstructedPreviousDepth};
        initialize_shared_image_layouts(info->commandBuffer, shared, outDepth ? 5u : 2u);
        const FfxErrorCode initResult = ffxVkFsr3_3_1_5BridgeExecuteGpuJobs(
            &context->backend, reinterpret_cast<FfxCommandList>(info->commandBuffer), 1u);
        if (initResult != FFX_OK)
            return result_from_ffx(initResult);
        context->initialized = true;
    }
    if (!context->pendingImports.empty())
        context->retainedFrames.push_back({context->importFrameId, std::move(context->pendingImports)});
    context->pendingImports.clear();
    context->importFrameId = info->frameIndex;
    const auto import = [&](const UsVkFrameGenImage& image) {
        const FfxVkFsr3_3_1_5Resource resource = import_frame_image(context->bridge, image, false);
        if (resource.resource)
            context->pendingImports.push_back(resource);
        return ffxVkFsr3_3_1_5BridgeResolveResource(context->bridge, resource);
    };
    context->color = import(info->color);
    if (!context->color.resource)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (outDepth) {
        *outDepth = import(info->depth);
        *outMotion = import(info->motionVectors);
        if (!outDepth->resource || !outMotion->resource)
            return USVK_ERROR_INVALID_ARGUMENT;
    }
    FfxOpticalflowDispatchDescription flow{};
    flow.commandList = reinterpret_cast<FfxCommandList>(info->commandBuffer);
    flow.color = context->color;
    flow.opticalFlowVector = context->opticalFlowVector.resource;
    flow.opticalFlowSCD = context->opticalFlowScd.resource;
    flow.reset = info->reset;
    flow.backbufferTransferFunction = to_ffx_transfer(info->transferFunction);
    flow.minMaxLuminance = {info->minLuminance, info->maxLuminance};
    const FfxErrorCode result = ffxOpticalflowContextDispatch(&context->opticalFlow, &flow);
    if (result != FFX_OK || !context->flowPipeline)
        return result_from_ffx(result);

    const VkCommandBuffer cmd = info->commandBuffer;
    usvk::memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    const float scale[2] = {
        info->reset ? 0.0f : static_cast<float>(info->renderWidth) / static_cast<float>(context->displayWidth),
        info->reset ? 0.0f : static_cast<float>(info->renderHeight) / static_cast<float>(context->displayHeight)};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->flowPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->flowLayout, 0u, 1u, &context->flowSet, 0u, nullptr);
    vkCmdPushConstants(cmd, context->flowLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(scale), scale);
    vkCmdDispatch(cmd, (info->renderWidth + 7u) / 8u, (info->renderHeight + 7u) / 8u, 1u);
    usvk::memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    return USVK_OK;
}

static UsVkResult prepare_frame(
    UsVkFrameGenContext* context,
    const UsVkFrameGenPrepareDesc* info)
{
    if (info->commandBuffer == VK_NULL_HANDLE || info->renderWidth == 0u || info->renderHeight == 0u ||
        info->renderWidth > context->maxRenderWidth ||
        info->renderHeight > context->maxRenderHeight ||
        !finite_value(info->jitterOffsetX) || !finite_value(info->jitterOffsetY) ||
        !finite_value(info->motionVectorScaleX) || !finite_value(info->motionVectorScaleY) ||
        !finite_positive_value(info->frameTimeMilliseconds) ||
        !finite_positive_value(info->cameraNear) ||
        !finite_positive_value(info->cameraFar) || info->cameraFar <= info->cameraNear ||
        !finite_positive_value(info->viewSpaceToMeters) ||
        !finite_positive_value(info->cameraVerticalFovRadians) ||
        !finite_nonnegative_value(info->minLuminance) ||
        !finite_value(info->maxLuminance) || info->maxLuminance < info->minLuminance ||
        !finite_vector3(info->cameraPosition) || !finite_vector3(info->cameraUp) ||
        !finite_vector3(info->cameraRight) || !finite_vector3(info->cameraForward) ||
        info->transferFunction < USVK_FRAMEGEN_TRANSFER_SRGB ||
        info->transferFunction > USVK_FRAMEGEN_TRANSFER_SCRGB ||
        !valid_image(info->color, context->colorFormat,
                     context->displayWidth, context->displayHeight, false) ||
        !valid_image(info->depth, VK_FORMAT_R32_SFLOAT, info->renderWidth, info->renderHeight, false) ||
        !valid_motion_image(info->motionVectors, info->renderWidth, info->renderHeight))
        return USVK_ERROR_INVALID_ARGUMENT;
    if (context->backendKind != USVK_FRAMEGEN_BACKEND_FSR3) {
        if (context->flowPipeline) {
            const UsVkResult flow = begin_flow(context, info, nullptr, nullptr);
            if (flow != USVK_OK)
                return flow;
        }
        const UsVkResult mlRes = context->dlssg
            ? usvkDlssgPrepare(context->dlssg, info)
            : context->xefg ? usvkXefgPrepare(context->xefg, info) : usvkMlfgPrepare(context->mlfg, info);
        if (mlRes == USVK_OK) {
            context->prepared = true;
            context->frameId = info->frameIndex;
            context->renderWidth = info->renderWidth;
            context->renderHeight = info->renderHeight;
            context->preparedColorImage = info->color.image;
            context->preparedDepthImage = info->depth.image;
            context->preparedMotionVectorImage = info->motionVectors.image;
        }
        return mlRes;
    }
    FfxApiResource depthResource{}, motionResource{};
    const UsVkResult flow = begin_flow(context, info, &depthResource, &motionResource);
    if (flow != USVK_OK)
        return flow;
    context->prepared = true;
    context->frameId = info->frameIndex;
    context->renderWidth = info->renderWidth;
    context->renderHeight = info->renderHeight;
    context->preparedColorImage = info->color.image;
    context->preparedDepthImage = info->depth.image;
    context->preparedMotionVectorImage = info->motionVectors.image;
    FfxErrorCode result = FFX_OK;
    FfxFrameInterpolationPrepareDescription prepare{};
    if (result == FFX_OK) {
        prepare.commandList = reinterpret_cast<FfxCommandList>(info->commandBuffer);
        prepare.renderSize = {info->renderWidth, info->renderHeight};
        prepare.depth = depthResource;
        prepare.motionVectors = motionResource;
        prepare.jitterOffset = {info->jitterOffsetX, info->jitterOffsetY};
        prepare.motionVectorScale = {info->motionVectorScaleX, info->motionVectorScaleY};
        prepare.frameTimeDelta = info->frameTimeMilliseconds;
        prepare.cameraNear = info->cameraNear;
        prepare.cameraFar = info->cameraFar;
        prepare.viewSpaceToMetersFactor = info->viewSpaceToMeters;
        prepare.cameraFovAngleVertical = info->cameraVerticalFovRadians;
        prepare.frameID = info->frameIndex;
        prepare.dilatedDepth = context->dilatedDepth.resource;
        prepare.dilatedMotionVectors = context->dilatedMotionVectors.resource;
        prepare.reconstructedPrevDepth = context->reconstructedPreviousDepth.resource;
        std::memcpy(prepare.cameraPosition, info->cameraPosition, sizeof(prepare.cameraPosition));
        std::memcpy(prepare.cameraUp, info->cameraUp, sizeof(prepare.cameraUp));
        std::memcpy(prepare.cameraRight, info->cameraRight, sizeof(prepare.cameraRight));
        std::memcpy(prepare.cameraForward, info->cameraForward, sizeof(prepare.cameraForward));
        result = ffxFrameInterpolationPrepare(&context->interpolation, &prepare);
    }
    if (result == FFX_OK)
        result = usvkFrameInterpolationStoreSource(&context->interpolation, prepare.commandList, &context->color,
                                                   info->frameIndex, info->reset);
    if (result != FFX_OK)
        return result_from_ffx(result);
    return USVK_OK;
}

static UsVkResult dispatch_frame(
    UsVkFrameGenContext* context,
    const UsVkFrameGenDispatchDesc* info)
{
    if (!context->prepared ||
        info->commandBuffer == VK_NULL_HANDLE || info->frameIndex != context->frameId ||
        info->displayWidth != context->displayWidth ||
        info->displayHeight != context->displayHeight ||
        !finite_positive_value(info->frameTimeMilliseconds) ||
        !finite_positive_value(info->cameraNear) ||
        !finite_positive_value(info->cameraFar) || info->cameraFar <= info->cameraNear ||
        !finite_positive_value(info->viewSpaceToMeters) ||
        !finite_positive_value(info->cameraVerticalFovRadians) ||
        !finite_nonnegative_value(info->minLuminance) ||
        !finite_value(info->maxLuminance) || info->maxLuminance < info->minLuminance ||
        info->transferFunction < USVK_FRAMEGEN_TRANSFER_SRGB ||
        info->transferFunction > USVK_FRAMEGEN_TRANSFER_SCRGB ||
        !valid_image(info->color, context->colorFormat, info->displayWidth, info->displayHeight, false) ||
        !valid_image(info->output, context->colorFormat, info->displayWidth, info->displayHeight, true) ||
        (info->distortionField.image != VK_NULL_HANDLE &&
         !valid_image(info->distortionField, VK_FORMAT_R16G16_SFLOAT, 1u, 1u, false)))
        return USVK_ERROR_INVALID_ARGUMENT;
    const bool defaultInterpolationRect =
        info->interpolationX == 0u && info->interpolationY == 0u &&
        info->interpolationWidth == 0u && info->interpolationHeight == 0u;
    if (!defaultInterpolationRect &&
        (info->interpolationWidth == 0u || info->interpolationHeight == 0u ||
         info->interpolationX >= info->displayWidth ||
         info->interpolationY >= info->displayHeight ||
         info->interpolationWidth > info->displayWidth - info->interpolationX ||
         info->interpolationHeight > info->displayHeight - info->interpolationY))
        return USVK_ERROR_INVALID_ARGUMENT;
    if (context->backendKind != USVK_FRAMEGEN_BACKEND_FSR3) {
        if (info->color.image != context->preparedColorImage ||
            info->output.image == context->preparedColorImage ||
            info->output.image == context->preparedDepthImage ||
            info->output.image == context->preparedMotionVectorImage)
            return USVK_ERROR_INVALID_ARGUMENT;
        /* These generate several frames from one prepared pair. */
        return context->dlssg ? usvkDlssgDispatch(context->dlssg, info)
            : context->xefg ? usvkXefgDispatch(context->xefg, info) : usvkMlfgDispatch(context->mlfg, info);
    }
    if (info->color.image != ffxVkFsr3_3_1_5BridgeGetNativeImage(context->bridge, context->color.resource))
        return USVK_ERROR_INVALID_ARGUMENT;
    if (info->output.image == context->preparedColorImage ||
        info->output.image == context->preparedDepthImage ||
        info->output.image == context->preparedMotionVectorImage ||
        (info->distortionField.image != VK_NULL_HANDLE &&
         info->output.image == info->distortionField.image))
        return USVK_ERROR_INVALID_ARGUMENT;
    const FfxVkFsr3_3_1_5Resource output = import_frame_image(context->bridge, info->output, true);
    const FfxApiResource outputResource = ffxVkFsr3_3_1_5BridgeResolveResource(context->bridge, output);
    if (!outputResource.resource) {
        ffxVkFsr3_3_1_5BridgeReleaseImportedImage(context->bridge, output);
        return USVK_ERROR_OUT_OF_MEMORY;
    }
    FfxVkFsr3_3_1_5Resource distortion{};
    FfxApiResource distortionResource{};
    if (info->distortionField.image != VK_NULL_HANDLE) {
        distortion = import_frame_image(context->bridge, info->distortionField, false);
        distortionResource = ffxVkFsr3_3_1_5BridgeResolveResource(context->bridge, distortion);
        if (!distortionResource.resource) {
            ffxVkFsr3_3_1_5BridgeReleaseImportedImage(context->bridge, distortion);
            ffxVkFsr3_3_1_5BridgeReleaseImportedImage(context->bridge, output);
            return USVK_ERROR_OUT_OF_MEMORY;
        }
    }
    context->pendingImports.push_back(output);
    if (distortion.resource)
        context->pendingImports.push_back(distortion);
    FfxFrameInterpolationDispatchDescription dispatch{};
    dispatch.commandList = reinterpret_cast<FfxCommandList>(info->commandBuffer);
    dispatch.displaySize = {info->displayWidth, info->displayHeight};
    dispatch.renderSize = {context->renderWidth, context->renderHeight};
    dispatch.currentBackBuffer = context->color;
    dispatch.output = outputResource;
    dispatch.interpolationRect = {static_cast<int32_t>(info->interpolationX),
                                  static_cast<int32_t>(info->interpolationY),
                                  static_cast<int32_t>(info->interpolationWidth),
                                  static_cast<int32_t>(info->interpolationHeight)};
    if (defaultInterpolationRect) {
        dispatch.interpolationRect.width = static_cast<int32_t>(info->displayWidth);
        dispatch.interpolationRect.height = static_cast<int32_t>(info->displayHeight);
    }
    dispatch.opticalFlowVector = context->opticalFlowVector.resource;
    dispatch.opticalFlowSceneChangeDetection = context->opticalFlowScd.resource;
    dispatch.opticalFlowBufferSize = {context->opticalFlowVector.resource.description.width,
                                      context->opticalFlowVector.resource.description.height};
    /* The public provider normalizes the optical-flow field by the display
     * dimensions.  The FI shaders recover the field extent from this scale;
     * passing 1.0 here collapses that calculation and produces black frames. */
    dispatch.opticalFlowScale = {1.0f / static_cast<float>(info->displayWidth),
                                 1.0f / static_cast<float>(info->displayHeight)};
    dispatch.opticalFlowBlockSize = 8u;
    dispatch.frameTimeDelta = info->frameTimeMilliseconds;
    dispatch.reset = info->reset;
    dispatch.cameraNear = info->cameraNear;
    dispatch.cameraFar = info->cameraFar;
    dispatch.cameraFovAngleVertical = info->cameraVerticalFovRadians;
    dispatch.viewSpaceToMetersFactor = info->viewSpaceToMeters;
    dispatch.backBufferTransferFunction = to_ffx_transfer(info->transferFunction);
    dispatch.minMaxLuminance[0] = info->minLuminance;
    dispatch.minMaxLuminance[1] = info->maxLuminance;
    dispatch.frameID = info->frameIndex;
    dispatch.dilatedDepth = context->dilatedDepth.resource;
    dispatch.dilatedMotionVectors = context->dilatedMotionVectors.resource;
    dispatch.reconstructedPrevDepth = context->reconstructedPreviousDepth.resource;
    dispatch.distortionField = distortionResource;
    dispatch.interpolationPhase = info->interpolationPhase;
    const FfxErrorCode result = ffxFrameInterpolationDispatch(&context->interpolation, &dispatch);
    if (result != FFX_OK)
        return result_from_ffx(result);
    /* More positions of the same frame may follow, so its images stay imported. */
    return USVK_OK;
}

extern "C" UsVkResult
usvkFrameGenRetireFrame(
    UsVkFrameGenContext* context, uint64_t completedFrameId)
{
    if (!context)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (context->prepared && context->frameId <= completedFrameId) {
        context->prepared = false;
        context->renderWidth = 0u;
        context->renderHeight = 0u;
    }
    if (!context->bridge)
        return USVK_OK;
    if (context->importFrameId <= completedFrameId) {
        for (const FfxVkFsr3_3_1_5Resource resource : context->pendingImports)
            ffxVkFsr3_3_1_5BridgeReleaseImportedImage(context->bridge, resource);
        context->pendingImports.clear();
        context->color = {};
    }
    auto retained = context->retainedFrames.begin();
    while (retained != context->retainedFrames.end()) {
        if (retained->frameId <= completedFrameId) {
            for (const FfxVkFsr3_3_1_5Resource resource : retained->imports)
                ffxVkFsr3_3_1_5BridgeReleaseImportedImage(context->bridge, resource);
            retained = context->retainedFrames.erase(retained);
        } else {
            ++retained;
        }
    }
    ffxVkFsr3_3_1_5BridgeRetireFrame(context->bridge, completedFrameId);
    return USVK_OK;
}

extern "C" void usvkFrameGenDestroy(UsVkFrameGenContext* context)
{
    if (!context)
        return;
    for (usvk::Image* image : {&context->stage.color, &context->stage.output, &context->flatDepth, &context->flowMotion})
        usvk::destroy(context->device, image);
    vkDestroyPipeline(context->device, context->flowPipeline, nullptr);
    vkDestroyPipelineLayout(context->device, context->flowLayout, nullptr);
    vkDestroyDescriptorPool(context->device, context->flowPool, nullptr);
    vkDestroyDescriptorSetLayout(context->device, context->flowSetLayout, nullptr);
    vkDestroySampler(context->device, context->flowSampler, nullptr);
    vkDestroyImageView(context->device, context->flowView, nullptr);
    usvkMlfgDestroy(context->mlfg);
    usvkDlssgDestroy(context->dlssg);
    usvkXefgDestroy(context->xefg);
    if (!context->bridge) {
        delete context;
        return;
    }
    for (const FfxVkFsr3_3_1_5Resource resource : context->pendingImports)
        ffxVkFsr3_3_1_5BridgeReleaseImportedImage(context->bridge, resource);
    for (const UsVkFrameGenContext::RetainedFrame& frame :
         context->retainedFrames) {
        for (const FfxVkFsr3_3_1_5Resource resource : frame.imports)
            ffxVkFsr3_3_1_5BridgeReleaseImportedImage(context->bridge, resource);
    }
    if (context->interpolationCreated)
        ffxFrameInterpolationContextDestroy(&context->interpolation);
    if (context->opticalFlowCreated)
        ffxOpticalflowContextDestroy(&context->opticalFlow);
    destroy_shared_image(context->device, context->bridge, &context->opticalFlowVector);
    destroy_shared_image(context->device, context->bridge, &context->opticalFlowScd);
    destroy_shared_image(context->device, context->bridge, &context->dilatedDepth);
    destroy_shared_image(context->device, context->bridge, &context->dilatedMotionVectors);
    destroy_shared_image(context->device, context->bridge, &context->reconstructedPreviousDepth);
    ffxVkFsr3_3_1_5DestroyBridge(context->bridge);
    delete context;
}

extern "C" bool usvkFrameGenAcceptsFormat(UsVkFrameGenBackend backend, VkFormat format)
{
    if (backend < USVK_FRAMEGEN_BACKEND_FSR3 || backend >= USVK_FRAMEGEN_BACKEND_COUNT)
        return false;
    switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return true;
    default:
        return false;
    }
}

/* One of the depth and motion for a block of the optical flow. */
static uint32_t flat_size(uint32_t displaySize)
{
    return (displaySize + 7u) / 8u;
}

/* DLSS and FSR 4 do better with the optical flow as motion vectors. FSR 3 and XeSS find the motion themselves, and do
 * better with none. */
static bool wants_flow(UsVkFrameGenBackend backend)
{
    return backend == USVK_FRAMEGEN_BACKEND_FSR4_ML || backend == USVK_FRAMEGEN_BACKEND_DLSS;
}

/* What turns the optical flow into the motion vectors of a picture without any. */
static bool create_flow_motion(UsVkFrameGenContext* context)
{
    const VkDevice device = context->device;
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = context->opticalFlowVector.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = VK_FORMAT_R16G16_SINT;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    const VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1u;
    pool.poolSizeCount = 2u;
    pool.pPoolSizes = sizes;
    if (vkCreateImageView(device, &view, nullptr, &context->flowView) != VK_SUCCESS ||
        vkCreateSampler(device, &sampler, nullptr, &context->flowSampler) != VK_SUCCESS ||
        vkCreateDescriptorPool(device, &pool, nullptr, &context->flowPool) != VK_SUCCESS ||
        !usvk::createSetLayout(device, 1u, 1u, &context->flowSetLayout) ||
        !usvk::createPipelineLayout(device, context->flowSetLayout, 2u * sizeof(float), &context->flowLayout))
        return false;
    context->flowPipeline = usvk::createPipeline(device, kFramegenFlowMotionSpirv, sizeof(kFramegenFlowMotionSpirv), context->flowLayout, 0u);
    VkDescriptorSetAllocateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set.descriptorPool = context->flowPool;
    set.descriptorSetCount = 1u;
    set.pSetLayouts = &context->flowSetLayout;
    if (!context->flowPipeline || vkAllocateDescriptorSets(device, &set, &context->flowSet) != VK_SUCCESS)
        return false;
    const usvk::ImageBinding images[2] = {{context->flowSampler, context->flowView}, {VK_NULL_HANDLE, context->flowMotion.view}};
    usvk::writeSet(device, context->flowSet, images, 1u, 1u);
    return true;
}

extern "C" UsVkResult usvkFrameGenCreate(const UsVkFrameGenCreateInfo* createInfo, UsVkFrameGenContext** outContext)
{
    if (outContext)
        *outContext = nullptr;
    if (!createInfo)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (createInfo->errorText && createInfo->errorTextSize)
        createInfo->errorText[0] = '\0';
    const auto fail = [createInfo](UsVkResult result, const char* reason) {
        usvkFrameGenSetError(createInfo, reason);
        return result;
    };
    UsVkFrameGenCreateInfo info = *createInfo;
    const bool colorOnly = (info.flags & USVK_FRAMEGEN_FLAG_COLOR_ONLY) != 0u;
    if (colorOnly) {
        info.maxRenderWidth = flat_size(info.displayWidth);
        info.maxRenderHeight = flat_size(info.displayHeight);
        info.flags &= ~uint32_t(USVK_FRAMEGEN_FLAG_DEPTH_INVERTED | USVK_FRAMEGEN_FLAG_DISPLAY_RES_MOTION_VECTORS |
                                USVK_FRAMEGEN_FLAG_MV_JITTER_CANCELLATION);
    }
    if (!outContext || info.physicalDevice == VK_NULL_HANDLE || info.device == VK_NULL_HANDLE ||
        info.maxRenderWidth == 0u || info.maxRenderHeight == 0u || info.displayWidth == 0u || info.displayHeight == 0u)
        return fail(USVK_ERROR_INVALID_ARGUMENT, "a device and the render and display sizes are needed");
    if (info.backend < USVK_FRAMEGEN_BACKEND_FSR3 || info.backend >= USVK_FRAMEGEN_BACKEND_COUNT)
        return fail(USVK_ERROR_INVALID_ARGUMENT, "there is no such backend");
    char text[96];
    std::snprintf(text, sizeof(text), "color format %d is not one that usvkFrameGenAcceptsFormat accepts",
                  static_cast<int>(info.colorFormat));
    if (!usvkFrameGenAcceptsFormat(info.backend, info.colorFormat))
        return fail(USVK_ERROR_INVALID_ARGUMENT, text);
    Stage stage;
    std::snprintf(text, sizeof(text), "this device can't write or convert color format %d",
                  static_cast<int>(info.colorFormat));
    if (!choose_format(info.physicalDevice, info.backend == USVK_FRAMEGEN_BACKEND_FSR3 || (colorOnly && wants_flow(info.backend)), info.colorFormat, &stage))
        return fail(USVK_ERROR_UNSUPPORTED, text);
    const bool staged = stage.format != VK_FORMAT_UNDEFINED;
    if (staged)
        info.colorFormat = stage.format;
    if (createInfo->colorFormat == VK_FORMAT_R8G8B8A8_SRGB || createInfo->colorFormat == VK_FORMAT_B8G8R8A8_SRGB)
        info.flags &= ~uint32_t(USVK_FRAMEGEN_FLAG_LINEAR_COLOR);

    UsVkFrameGenContext* context = nullptr;
    const UsVkResult result = create_context(&info, &context);
    if (result != USVK_OK)
        return fail(result, usvkResultToString(result));
    context->colorOnly = colorOnly;
    context->staged = staged;
    context->stage = stage;
    context->userFormat = createInfo->colorFormat;
    context->own.physicalDevice = info.physicalDevice;
    context->own.device = info.device;
    const auto make = [context](uint32_t width, uint32_t height, VkFormat format, usvk::Image* image) {
        return usvk::createImage(&context->own, width, height, format, image, 1u, true, 0u, VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    };
    if (staged && (!make(info.displayWidth, info.displayHeight, stage.format, &context->stage.color) ||
                   !make(info.displayWidth, info.displayHeight, stage.format, &context->stage.output))) {
        usvkFrameGenDestroy(context);
        return fail(USVK_ERROR_OUT_OF_MEMORY, "could not allocate its images");
    }
    if (colorOnly) {
        const char* reason = "could not set up its optical flow";
        if (!make(info.maxRenderWidth, info.maxRenderHeight, VK_FORMAT_R32_SFLOAT, &context->flatDepth) ||
            !make(info.maxRenderWidth, info.maxRenderHeight, VK_FORMAT_R16G16_SFLOAT, &context->flowMotion)) {
            usvkFrameGenDestroy(context);
            return fail(USVK_ERROR_OUT_OF_MEMORY, "could not allocate its images");
        }
        const bool flow = wants_flow(info.backend);
        if (flow && (create_flow(context, &reason) != FFX_OK || !create_flow_motion(context))) {
            usvkFrameGenDestroy(context);
            return fail(USVK_ERROR_VULKAN, reason);
        }
        FfxApiEffectMemoryUsage usage{};
        if (flow && context->backend.fpGetEffectGpuMemoryUsage(&context->backend, 0u, &usage) == FFX_OK)
            context->own.bytes += usage.totalUsageInBytes + context->opticalFlowVector.allocationSize + context->opticalFlowScd.allocationSize;
    }
    *outContext = context;
    return USVK_OK;
}

static void clear_own_images(UsVkFrameGenContext* context, VkCommandBuffer cmd)
{
    std::vector<const usvk::Image*> images;
    for (const usvk::Image* image : {&context->stage.color, &context->stage.output, &context->flatDepth, &context->flowMotion})
        if (image->image)
            images.push_back(image);
    if (!images.empty())
        usvk::clearImages(cmd, images);
    if (context->flatDepth.image) {
        const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                             1u, &barrier, 0u, nullptr, 0u, nullptr);
        const VkClearColorValue farAway{{1.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(cmd, context->flatDepth.image, VK_IMAGE_LAYOUT_GENERAL, &farAway, 1u, &range);
        usvk::memoryBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    context->ownImagesReady = true;
}

/* Any plain camera: nothing moves against the flat depth. */
template <class Desc>
static void fill_flat_camera(Desc& desc)
{
    desc.cameraNear = 0.1f;
    desc.cameraFar = 1000.0f;
    desc.viewSpaceToMeters = 1.0f;
    desc.cameraVerticalFovRadians = 1.0f;
    if (desc.maxLuminance == 0.0f)
        desc.maxLuminance = desc.transferFunction == USVK_FRAMEGEN_TRANSFER_PQ ||
            desc.transferFunction == USVK_FRAMEGEN_TRANSFER_SCRGB ? 1000.0f : 1.0f;
}

static bool valid_stage_image(const UsVkFrameGenContext* context, const UsVkFrameGenImage& image, VkImageUsageFlags usage)
{
    return image.image != VK_NULL_HANDLE && image.format == context->userFormat &&
        image.width >= context->displayWidth && image.height >= context->displayHeight && (image.usage & usage) == usage;
}

static UsVkFrameGenImage own_image(const usvk::Image& image, VkFormat format, uint32_t width, uint32_t height)
{
    return {image.image, format, width, height, VK_IMAGE_LAYOUT_GENERAL, kStageUsage};
}

extern "C" UsVkResult usvkFrameGenPrepare(UsVkFrameGenContext* context, const UsVkFrameGenPrepareDesc* desc)
{
    if (!context || !desc || !desc->commandBuffer)
        return USVK_ERROR_INVALID_ARGUMENT;
    UsVkFrameGenPrepareDesc info = *desc;
    if (context->staged) {
        if (!valid_stage_image(context, info.color, VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return USVK_ERROR_INVALID_ARGUMENT;
        info.color = own_image(context->stage.color, context->colorFormat, context->displayWidth, context->displayHeight);
    }
    if (context->colorOnly) {
        fill_flat_camera(info);
        info.renderWidth = context->maxRenderWidth;
        info.renderHeight = context->maxRenderHeight;
        info.jitterOffsetX = info.jitterOffsetY = 0.0f;
        info.motionVectorScaleX = info.motionVectorScaleY = 1.0f;
        const float axes[3][3] = {{0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
        std::memset(info.cameraPosition, 0, sizeof(info.cameraPosition));
        std::memcpy(info.cameraUp, axes[0], sizeof(info.cameraUp));
        std::memcpy(info.cameraRight, axes[1], sizeof(info.cameraRight));
        std::memcpy(info.cameraForward, axes[2], sizeof(info.cameraForward));
        info.depth = own_image(context->flatDepth, VK_FORMAT_R32_SFLOAT, info.renderWidth, info.renderHeight);
        info.motionVectors = own_image(context->flowMotion, VK_FORMAT_R16G16_SFLOAT, info.renderWidth, info.renderHeight);
    }
    if (!context->ownImagesReady)
        clear_own_images(context, info.commandBuffer);
    if (context->staged)
        copy_picture(info.commandBuffer, desc->color.image, layout_of(desc->color), info.color.image,
                     VK_IMAGE_LAYOUT_GENERAL, context->displayWidth, context->displayHeight, context->stage.blit);
    const UsVkResult result = prepare_frame(context, &info);
    if (result == USVK_OK)
        context->userColorImage = desc->color.image;
    return result;
}

extern "C" UsVkResult usvkFrameGenDispatch(UsVkFrameGenContext* context, const UsVkFrameGenDispatchDesc* desc)
{
    if (!context || !desc || !desc->commandBuffer)
        return USVK_ERROR_INVALID_ARGUMENT;
    UsVkFrameGenDispatchDesc info = *desc;
    if (context->staged) {
        if (!valid_stage_image(context, info.output, VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
            info.color.image != context->userColorImage || info.output.image == info.color.image)
            return USVK_ERROR_INVALID_ARGUMENT;
        info.color = own_image(context->stage.color, context->colorFormat, context->displayWidth, context->displayHeight);
        info.output = own_image(context->stage.output, context->colorFormat, context->displayWidth, context->displayHeight);
    }
    if (context->colorOnly) {
        fill_flat_camera(info);
        info.displayWidth = context->displayWidth;
        info.displayHeight = context->displayHeight;
    }
    const UsVkResult result = dispatch_frame(context, &info);
    if (result == USVK_OK && context->staged)
        copy_picture(info.commandBuffer, info.output.image, VK_IMAGE_LAYOUT_GENERAL, desc->output.image,
                     layout_of(desc->output), context->displayWidth, context->displayHeight, context->stage.blit);
    return result;
}
