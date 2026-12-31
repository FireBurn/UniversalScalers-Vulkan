// SPDX-License-Identifier: MIT
// UniversalScalers-Vulkan host implementation for Card-Agnostic DLSS 5 Neural Rendering.
// Wraps MIT-licensed DLSSNR-AMD (Copyright (c) 2026 mochizuki0323) with Wave32
// software MMA fallback (AMD RDNA2 RX 6800M, etc.), FP16 CoopMat, and FP8 CoopMat.

#include "usvk_neural_render.h"
#include "internal/usvk_vk.h"
#include "usvk_capabilities.h"
#include "internal/usvk_backend_common.h"
#include "internal/usvk_replacement.hpp"
#include "usvk_store.hpp"

#include "dlssnr/nr_gpu_arch.hpp"
#include "dlssnr/nr_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef USVK_DLSS_NR_DEFAULT_SHADER_DIR
#define USVK_DLSS_NR_DEFAULT_SHADER_DIR ""
#endif

namespace {

constexpr uint32_t kDescriptorRingSize = 8u;

struct PrepPushConstants {
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t is_linear;
    uint32_t src_w;
    uint32_t src_h;
    float white;
};

struct ResolvePushConstants {
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t model_w;
    uint32_t model_h;
    uint32_t is_linear;
    float intensity;
    float white;
};

void copyError(char *outError, uint32_t outErrorSize, const std::string &msg) {
    if (!outError || outErrorSize == 0u) return;
    std::snprintf(outError, outErrorSize, "%s", msg.c_str());
}

std::vector<uint32_t> loadSpirvFile(const std::filesystem::path &p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("missing SPIR-V shader: " + p.string());
    }
    const std::streamsize bytes = f.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) {
        throw std::runtime_error("invalid SPIR-V size: " + p.string());
    }
    std::vector<uint32_t> code(static_cast<size_t>(bytes / 4));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(code.data()), bytes)) {
        throw std::runtime_error("failed reading SPIR-V: " + p.string());
    }
    return code;
}

uint32_t alignUp8(uint32_t v) {
    return (v + 7u) & ~7u;
}

nr::arch::GpuArch tierToArch(UsVkNrTier tier) {
    switch (tier) {
    case USVK_NR_TIER_COOPMAT_FP8: return nr::arch::GpuArch::rdna4;
    case USVK_NR_TIER_COOPMAT_FP16: return nr::arch::GpuArch::rdna3;
    case USVK_NR_TIER_WAVE32_SW: return nr::arch::GpuArch::generic_wave32;
    case USVK_NR_TIER_COOPMAT_ROWS64: return nr::arch::GpuArch::matrix_rows64;
    default: return nr::arch::GpuArch::unknown;
    }
}

const char *tierSubdir(UsVkNrTier tier, bool smallShaders) {
    switch (tier) {
    case USVK_NR_TIER_COOPMAT_FP8: return "rdna4_fp8";
    case USVK_NR_TIER_COOPMAT_FP16: return "rdna3_coopmat";
    case USVK_NR_TIER_COOPMAT_ROWS64: return "matrix_rows64";
    case USVK_NR_TIER_WAVE32_SW: return smallShaders ? "generic_lowreg" : "generic_wave32";
    default: return "";
    }
}

void cmdImageBarrier(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags srcStage,
    VkAccessFlags srcAccess,
    VkPipelineStageFlags dstStage,
    VkAccessFlags dstAccess)
{
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

struct BridgeImage {
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};
};

BridgeImage createBridgeImage(
    VkDevice device,
    const VkPhysicalDeviceMemoryProperties &memProps,
    uint32_t w,
    uint32_t h)
{
    BridgeImage out{};
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult r = vkCreateImage(device, &ci, nullptr, &out.image);
    if (r != VK_SUCCESS) {
        throw std::runtime_error("vkCreateImage failed for DLSS NR bridge image");
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, out.image, &req);
    uint32_t memType = ffxVkSelectMemoryTypeIndex(
        &memProps, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, nullptr);
    if (memType == UINT32_MAX) {
        vkDestroyImage(device, out.image, nullptr);
        throw std::runtime_error("ffxVkSelectMemoryTypeIndex failed for DLSS NR bridge image");
    }

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType;
    r = vkAllocateMemory(device, &ai, nullptr, &out.memory);
    if (r != VK_SUCCESS) {
        vkDestroyImage(device, out.image, nullptr);
        throw std::runtime_error("vkAllocateMemory failed for DLSS NR bridge image");
    }
    vkBindImageMemory(device, out.image, out.memory, 0);

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    r = vkCreateImageView(device, &vi, nullptr, &out.view);
    if (r != VK_SUCCESS) {
        vkDestroyImage(device, out.image, nullptr);
        vkFreeMemory(device, out.memory, nullptr);
        throw std::runtime_error("vkCreateImageView failed for DLSS NR bridge image");
    }
    return out;
}

void destroyBridgeImage(VkDevice device, BridgeImage &im) {
    if (im.view) { vkDestroyImageView(device, im.view, nullptr); im.view = VK_NULL_HANDLE; }
    if (im.image) { vkDestroyImage(device, im.image, nullptr); im.image = VK_NULL_HANDLE; }
    if (im.memory) { vkFreeMemory(device, im.memory, nullptr); im.memory = VK_NULL_HANDLE; }
}

struct BridgePipeline {
    VkDescriptorSetLayout dsl{};
    VkPipelineLayout layout{};
    VkShaderModule module{};
    VkPipeline pipeline{};
    VkDescriptorPool pool{};
    VkDescriptorSet sets[kDescriptorRingSize]{};

    void create(
        VkDevice device,
        const std::filesystem::path &spvPath,
        const std::vector<VkDescriptorType> &bindingTypes,
        uint32_t pushBytes)
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings(bindingTypes.size());
        uint32_t sampledCount = 0;
        uint32_t storageCount = 0;
        for (size_t i = 0; i < bindingTypes.size(); ++i) {
            bindings[i].binding = static_cast<uint32_t>(i);
            bindings[i].descriptorType = bindingTypes[i];
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            if (bindingTypes[i] == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                ++sampledCount;
            } else {
                ++storageCount;
            }
        }

        VkDescriptorSetLayoutCreateInfo dslInfo{};
        dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        dslInfo.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(device, &dslInfo, nullptr, &dsl) != VK_SUCCESS) {
            throw std::runtime_error("vkCreateDescriptorSetLayout failed for bridge shader");
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = pushBytes;

        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = pushBytes ? 1u : 0u;
        pli.pPushConstantRanges = pushBytes ? &pcr : nullptr;
        if (vkCreatePipelineLayout(device, &pli, nullptr, &layout) != VK_SUCCESS) {
            throw std::runtime_error("vkCreatePipelineLayout failed for bridge shader");
        }

        const auto code = loadSpirvFile(spvPath);
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = code.size() * sizeof(uint32_t);
        smi.pCode = code.data();
        if (vkCreateShaderModule(device, &smi, nullptr, &module) != VK_SUCCESS) {
            throw std::runtime_error("vkCreateShaderModule failed for " + spvPath.string());
        }

        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline) != VK_SUCCESS) {
            throw std::runtime_error("vkCreateComputePipelines failed for " + spvPath.string());
        }

        std::vector<VkDescriptorPoolSize> poolSizes;
        if (sampledCount > 0u) {
            poolSizes.push_back({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampledCount * kDescriptorRingSize});
        }
        if (storageCount > 0u) {
            poolSizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storageCount * kDescriptorRingSize});
        }
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = kDescriptorRingSize;
        dpi.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        dpi.pPoolSizes = poolSizes.data();
        if (vkCreateDescriptorPool(device, &dpi, nullptr, &pool) != VK_SUCCESS) {
            throw std::runtime_error("vkCreateDescriptorPool failed for bridge shader");
        }

        std::vector<VkDescriptorSetLayout> setLayouts(kDescriptorRingSize, dsl);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = pool;
        dsai.descriptorSetCount = kDescriptorRingSize;
        dsai.pSetLayouts = setLayouts.data();
        if (vkAllocateDescriptorSets(device, &dsai, sets) != VK_SUCCESS) {
            throw std::runtime_error("vkAllocateDescriptorSets failed for bridge shader");
        }
    }

    void destroy(VkDevice device) {
        if (pool) { vkDestroyDescriptorPool(device, pool, nullptr); pool = VK_NULL_HANDLE; }
        if (pipeline) { vkDestroyPipeline(device, pipeline, nullptr); pipeline = VK_NULL_HANDLE; }
        if (module) { vkDestroyShaderModule(device, module, nullptr); module = VK_NULL_HANDLE; }
        if (layout) { vkDestroyPipelineLayout(device, layout, nullptr); layout = VK_NULL_HANDLE; }
        if (dsl) { vkDestroyDescriptorSetLayout(device, dsl, nullptr); dsl = VK_NULL_HANDLE; }
    }
};

} // namespace

struct UsVkNrContext {
    UsVkFunctions functions = *usvkVk;
    VkDevice device{};
    VkQueue queue{};
    uint32_t queueFamily{};
    uint32_t displayWidth{};
    uint32_t displayHeight{};
    uint32_t modelWidth{};
    uint32_t modelHeight{};
    UsVkNrTier activeTier{USVK_NR_TIER_AUTO};
    bool temporalEnabled{false};
    uint32_t ringSlot{0};

    VkSampler linearSampler{};
    BridgeImage nrIn{};
    BridgeImage nrOut{};
    bool bridgeInitialized{false};
    BridgePipeline prepPipe{};
    BridgePipeline resolvePipe{};
    std::unique_ptr<nr::Runtime> runtime;
};

extern "C" {

extern "C" const UsVkFunctions *usvkNrGetFunctions(const UsVkNrContext *context) {
    return context ? &context->functions : nullptr;
}

const char *usvkNrGetTierName(UsVkNrTier tier) {
    switch (tier) {
    case USVK_NR_TIER_AUTO: return "Auto";
    case USVK_NR_TIER_WAVE32_SW: return "Wave32 FP16 Software MMA";
    case USVK_NR_TIER_COOPMAT_FP16: return "CoopMat FP16 (RDNA3)";
    case USVK_NR_TIER_COOPMAT_FP8: return "CoopMat FP8 (RDNA4)";
    case USVK_NR_TIER_COOPMAT_ROWS64: return "CoopMat FP16 (Adreno)";
    default: break;
    }
    return "Unknown";
}

UsVkResult usvkNrQueryCapabilities(
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    UsVkNrCapabilities *outCaps)
{
    if (!physicalDevice || !outCaps) {
        return USVK_ERROR_INVALID_ARGUMENT;
    }
    std::memset(outCaps, 0, sizeof(*outCaps));
    outCaps->recommendedTier = USVK_NR_TIER_AUTO;

    std::string why;
    const auto aFp8 = nr::arch::detect_card_agnostic(instance, physicalDevice, true, false, false, &why);
    const auto aFp16 = nr::arch::detect_card_agnostic(instance, physicalDevice, false, true, false, &why);
    const auto aGen = nr::arch::detect_card_agnostic(instance, physicalDevice, false, false, true, &why);
    const auto aRows64 = nr::arch::detect_card_agnostic(instance, physicalDevice, false, false, false, &why, true);

    outCaps->supportsCoopMatFp8 = (aFp8 == nr::arch::GpuArch::rdna4);
    outCaps->supportsCoopMatFp16 = (aFp16 == nr::arch::GpuArch::rdna3);
    outCaps->supportsCoopMatRows64 = (aRows64 == nr::arch::GpuArch::matrix_rows64);
    outCaps->supportsWave32SwMma = (aGen == nr::arch::GpuArch::generic_wave32);

    if (outCaps->supportsCoopMatFp8) {
        outCaps->recommendedTier = USVK_NR_TIER_COOPMAT_FP8;
    } else if (outCaps->supportsCoopMatFp16) {
        outCaps->recommendedTier = USVK_NR_TIER_COOPMAT_FP16;
    } else if (outCaps->supportsCoopMatRows64) {
        outCaps->recommendedTier = USVK_NR_TIER_COOPMAT_ROWS64;
    } else if (outCaps->supportsWave32SwMma) {
        outCaps->recommendedTier = USVK_NR_TIER_WAVE32_SW;
    } else {
        std::snprintf(outCaps->reason, sizeof(outCaps->reason), "%s",
                      why.empty() ? "Required Vulkan 1.2/1.3 Wave32/FP16 features unavailable" : why.c_str());
        return USVK_ERROR_INCOMPATIBLE_DEVICE;
    }
    return USVK_OK;
}

UsVkResult usvkNrCreate(
    const UsVkNrCreateInfo *createInfo,
    UsVkNrContext **outContext,
    char *outError,
    uint32_t outErrorSize)
{
    if (outContext) *outContext = nullptr;
    if (!createInfo || !outContext || !createInfo->instance || !createInfo->physicalDevice ||
        !createInfo->device || !createInfo->queue ||
        createInfo->displayWidth == 0u || createInfo->displayHeight == 0u ||
        ((!createInfo->modelDir || !createInfo->modelDir[0]) && !createInfo->assetLoader)) {
        copyError(outError, outErrorSize, "invalid usvkNrCreate arguments");
        return USVK_ERROR_INVALID_ARGUMENT;
    }

    UsVkNrCapabilities caps{};
    usvkNrQueryCapabilities(createInfo->instance, createInfo->physicalDevice, &caps);

    UsVkNrTier chosenTier = createInfo->preferredTier;
    if (chosenTier == USVK_NR_TIER_AUTO) {
        chosenTier = caps.recommendedTier;
    }
    const bool tierSupported =
        (chosenTier == USVK_NR_TIER_COOPMAT_FP8 && caps.supportsCoopMatFp8) ||
        (chosenTier == USVK_NR_TIER_COOPMAT_FP16 && caps.supportsCoopMatFp16) ||
        (chosenTier == USVK_NR_TIER_COOPMAT_ROWS64 && caps.supportsCoopMatRows64) ||
        (chosenTier == USVK_NR_TIER_WAVE32_SW && caps.supportsWave32SwMma);
    if (!tierSupported) {
        copyError(outError, outErrorSize,
                  caps.reason[0] ? caps.reason : "requested DLSS NR tier unavailable on this device");
        return USVK_ERROR_INCOMPATIBLE_DEVICE;
    }

    // A game's shaders are for the library it came with.
    const std::string baseShaderDir = !usvk::replacementFolder().empty()
        ? usvk::store::text(usvk::replacementFolder() / "dlssnr_shaders")
        : (createInfo->shaderDir && createInfo->shaderDir[0])
        ? std::string(createInfo->shaderDir)
        : std::string(USVK_DLSS_NR_DEFAULT_SHADER_DIR);
    if (baseShaderDir.empty()) {
        copyError(outError, outErrorSize, "shaderDir not specified and no default shader directory compiled");
        return USVK_ERROR_MISSING_ASSETS;
    }

    UsVkGpuCapabilities hardware;
    const bool smallShaders = usvkQueryDeviceCapabilities(createInfo->physicalDevice, &hardware) &&
        hardware.needsSmallShaders;
    std::error_code ec;
    const std::filesystem::path tierDir = std::filesystem::path(baseShaderDir) / tierSubdir(chosenTier, smallShaders);
    const std::filesystem::path passesDir = std::filesystem::path(baseShaderDir) / "passes";
    if (!std::filesystem::is_directory(tierDir, ec) || !std::filesystem::is_directory(passesDir, ec)) {
        copyError(outError, outErrorSize, "DLSS NR SPIR-V directory missing: " + tierDir.string());
        return USVK_ERROR_MISSING_ASSETS;
    }

    const std::filesystem::path modelDir = (createInfo->modelDir && createInfo->modelDir[0])
        ? std::filesystem::path(createInfo->modelDir)
        : (std::filesystem::path(createInfo->assetLoader->rootDir) / "dlss_models");
    std::filesystem::path packPath;
    int runtimeNetwork = 0; // SilverAardwold
    if (createInfo->model == USVK_NR_SMALL_FP8) {
        packPath = modelDir / "CC_SMALL_FP8.bin";
        runtimeNetwork = 1;
    } else if (createInfo->model == USVK_NR_AUTO) {
        packPath = modelDir / "CC_SILVER_AARDWOLD.bin";
        runtimeNetwork = 0;
    } else {
        copyError(outError, outErrorSize, "DLSS NR disabled");
        return USVK_ERROR_INVALID_ARGUMENT;
    }
    if (!std::filesystem::is_regular_file(packPath, ec)) {
        copyError(outError, outErrorSize,
                  "missing DLSS 5 model weights (" + packPath.string() +
                  "); usvkAssetsFetch or usvk-setup fetch dlss5 gets them");
        return USVK_ERROR_MISSING_ASSETS;
    }

    float scale = createInfo->modelScale;
    if (scale <= 0.0f) {
        scale = (chosenTier == USVK_NR_TIER_WAVE32_SW || chosenTier == USVK_NR_TIER_COOPMAT_ROWS64) ? 0.5f : 1.0f;
    }
    scale = std::clamp(scale, 0.25f, 1.0f);
    // Android's Adreno driver resets the GPU when one submission takes two seconds.
    if (chosenTier == USVK_NR_TIER_COOPMAT_ROWS64)
        scale = std::min(scale, std::sqrt(1280.0f * 720.0f / (float(createInfo->displayWidth) * float(createInfo->displayHeight))));
    uint32_t modelW = alignUp8(std::max(64u, static_cast<uint32_t>(std::lround(createInfo->displayWidth * scale))));
    uint32_t modelH = alignUp8(std::max(64u, static_cast<uint32_t>(std::lround(createInfo->displayHeight * scale))));
    modelW = std::min(modelW, createInfo->displayWidth >= 64u ? createInfo->displayWidth : modelW);
    modelH = std::min(modelH, createInfo->displayHeight >= 64u ? createInfo->displayHeight : modelH);
    if (scale >= 0.999f) {
        modelW = createInfo->displayWidth;
        modelH = createInfo->displayHeight;
    }

    auto ctx = std::make_unique<UsVkNrContext>();
    ctx->device = createInfo->device;
    ctx->queue = createInfo->queue;
    ctx->queueFamily = createInfo->queueFamilyIndex;
    ctx->displayWidth = createInfo->displayWidth;
    ctx->displayHeight = createInfo->displayHeight;
    ctx->modelWidth = modelW;
    ctx->modelHeight = modelH;
    ctx->activeTier = chosenTier;
    ctx->temporalEnabled = createInfo->enableTemporal;

    try {
        VkPhysicalDeviceMemoryProperties memProps{};
        vkGetPhysicalDeviceMemoryProperties(createInfo->physicalDevice, &memProps);

        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = VK_FILTER_LINEAR;
        si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(ctx->device, &si, nullptr, &ctx->linearSampler) != VK_SUCCESS) {
            throw std::runtime_error("vkCreateSampler failed for DLSS NR bridge");
        }

        ctx->nrIn = createBridgeImage(ctx->device, memProps, modelW, modelH);
        ctx->nrOut = createBridgeImage(ctx->device, memProps, modelW, modelH);

        ctx->prepPipe.create(
            ctx->device,
            passesDir / "nr_prep_in.spv",
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            sizeof(PrepPushConstants));

        ctx->resolvePipe.create(
            ctx->device,
            passesDir / "nr_resolve_out.spv",
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            sizeof(ResolvePushConstants));

        nr::HostDevice host{};
        host.instance = createInfo->instance;
        host.physical = createInfo->physicalDevice;
        host.device = createInfo->device;
        host.queue = createInfo->queue;
        host.queue_family = createInfo->queueFamilyIndex;
        host.buffer_device_address = createInfo->enableBufferDeviceAddress;
        host.arch = tierToArch(chosenTier);

        nr::RuntimeConfig rc{};
        rc.root = baseShaderDir;
        rc.spv_dir = tierDir.string();
        rc.adapter_shaders = (tierDir / "runtime").string();
        rc.model_pack_path = packPath.string();
        rc.width = modelW;
        rc.height = modelH;
        rc.colour_format = VK_FORMAT_R32G32B32A32_SFLOAT;
        rc.network = runtimeNetwork;

        nr::ControlMaskConfig mc{};
        nr::TemporalConfig tc{};
        tc.enable = createInfo->enableTemporal;
        tc.shaders = (tierDir / "temporal").string();

        ctx->runtime = std::make_unique<nr::Runtime>(host, rc, mc, tc);
    } catch (const std::exception &e) {
        copyError(outError, outErrorSize, e.what());
        usvkNrDestroy(ctx.release());
        return USVK_ERROR_VULKAN;
    }

    *outContext = ctx.release();
    return USVK_OK;
}

UsVkResult usvkNrDispatch(
    UsVkNrContext *context,
    const UsVkNrDispatchDesc *desc)
{
    if (!context || !desc || !desc->commandBuffer ||
        !desc->colorInput || !desc->colorInputView ||
        !desc->colorOutput || !desc->colorOutputView ||
        !context->runtime) {
        return USVK_ERROR_INVALID_ARGUMENT;
    }

    VkCommandBuffer cmd = desc->commandBuffer;
    const float white = (std::isfinite(desc->whiteLevel) && desc->whiteLevel > 0.0f)
        ? desc->whiteLevel : 1.0f;
    const uint32_t slot = context->ringSlot;
    context->ringSlot = (context->ringSlot + 1u) % kDescriptorRingSize;

    const bool sameImage = (desc->colorInput == desc->colorOutput);
    const VkImageLayout srcSampleLayout =
        sameImage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    // Initial transition of our persistent bridge images from UNDEFINED -> GENERAL on first frame.
    if (!context->bridgeInitialized) {
        cmdImageBarrier(cmd, context->nrIn.image, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0u,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        cmdImageBarrier(cmd, context->nrOut.image, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0u,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        context->bridgeInitialized = true;
    } else {
        cmdImageBarrier(cmd, context->nrIn.image, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        cmdImageBarrier(cmd, context->nrOut.image, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }

    // Update descriptors for nr_prep_in and nr_resolve_out.
    {
        VkDescriptorImageInfo prepImgs[2] = {
            {context->linearSampler, desc->colorInputView, srcSampleLayout},
            {VK_NULL_HANDLE, context->nrIn.view, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet pw[2]{};
        for (uint32_t i = 0; i < 2u; ++i) {
            pw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            pw[i].dstSet = context->prepPipe.sets[slot];
            pw[i].dstBinding = i;
            pw[i].descriptorCount = 1;
            pw[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                             : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            pw[i].pImageInfo = &prepImgs[i];
        }

        VkDescriptorImageInfo resImgs[4] = {
            {context->linearSampler, desc->colorInputView, srcSampleLayout},
            {context->linearSampler, context->nrIn.view, VK_IMAGE_LAYOUT_GENERAL},
            {context->linearSampler, context->nrOut.view, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, desc->colorOutputView, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet rw[4]{};
        for (uint32_t i = 0; i < 4u; ++i) {
            rw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            rw[i].dstSet = context->resolvePipe.sets[slot];
            rw[i].dstBinding = i;
            rw[i].descriptorCount = 1;
            rw[i].descriptorType = (i < 3u) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                            : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            rw[i].pImageInfo = &resImgs[i];
        }

        VkWriteDescriptorSet allWrites[6] = {pw[0], pw[1], rw[0], rw[1], rw[2], rw[3]};
        vkUpdateDescriptorSets(context->device, 6u, allWrites, 0u, nullptr);
    }

    // Prepare input layout for prep shader sampling.
    cmdImageBarrier(cmd, desc->colorInput, VK_IMAGE_ASPECT_COLOR_BIT,
                    desc->inputLayout, srcSampleLayout,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    // Run nr_prep_in (display extent -> model extent, optional linear->sRGB).
    {
        PrepPushConstants pc{context->modelWidth, context->modelHeight, desc->inputIsLinear ? 1u : 0u,
                             context->displayWidth, context->displayHeight, white};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->prepPipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->prepPipe.layout,
                                0, 1, &context->prepPipe.sets[slot], 0, nullptr);
        vkCmdPushConstants(cmd, context->prepPipe.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (context->modelWidth + 7u) / 8u, (context->modelHeight + 7u) / 8u, 1u);
    }

    nr::Controls controls{};
    controls.enabled = true;
    controls.apply_model = true;
    controls.intensity = 1.0f; // nr_resolve_out performs final intensity mix/residual
    controls.style = static_cast<int>(desc->style);
    controls.seed_fixed = true;

    nr::ColourFrame nrInFrame{};
    nrInFrame.image = context->nrIn.image;
    nrInFrame.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    nrInFrame.width = context->modelWidth;
    nrInFrame.height = context->modelHeight;
    nrInFrame.before = VK_IMAGE_LAYOUT_GENERAL;
    nrInFrame.after = VK_IMAGE_LAYOUT_GENERAL;
    nrInFrame.before_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    nrInFrame.before_access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    nrInFrame.after_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    nrInFrame.after_access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    nrInFrame.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    nr::ColourFrame nrOutFrame = nrInFrame;
    nrOutFrame.image = context->nrOut.image;

    const bool useTemporal = context->temporalEnabled && desc->useTemporal;
    const bool useEngine = useTemporal && (desc->motionImage != VK_NULL_HANDLE);

    try {
        if (useEngine) {
            cmdImageBarrier(cmd, context->nrIn.image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);

            nr::EngineFrame ef{};
            ef.colour = nrInFrame;
            ef.target = nrOutFrame;
            ef.motion.image = desc->motionImage;
            ef.motion.format = desc->motionFormat != VK_FORMAT_UNDEFINED
                ? desc->motionFormat : VK_FORMAT_R16G16_SFLOAT;
            ef.motion.width = desc->motionWidth ? desc->motionWidth : context->displayWidth;
            ef.motion.height = desc->motionHeight ? desc->motionHeight : context->displayHeight;
            ef.motion_texture_width = desc->motionTextureWidth;
            ef.motion_texture_height = desc->motionTextureHeight;
            ef.motion.before = desc->motionLayout;
            ef.motion.after = desc->motionLayout;
            ef.motion_scale_x = (desc->motionScaleX == 0.0f && desc->motionScaleY == 0.0f) ? 1.0f : desc->motionScaleX;
            ef.motion_scale_y = (desc->motionScaleX == 0.0f && desc->motionScaleY == 0.0f) ? 1.0f : desc->motionScaleY;

            if (desc->depthImage != VK_NULL_HANDLE) {
                ef.depth.image = desc->depthImage;
                ef.depth.format = desc->depthFormat != VK_FORMAT_UNDEFINED
                    ? desc->depthFormat : VK_FORMAT_R32_SFLOAT;
                ef.depth.width = ef.motion.width;
                ef.depth.height = ef.motion.height;
                ef.depth.before = desc->depthLayout;
                ef.depth.after = desc->depthLayout;
                ef.depth_inverted = desc->depthInverted;
            }
            ef.reset = desc->reset;
            context->runtime->record_engine(cmd, ef, controls);
        } else {
            // Preserve nrIn untouched as pre-NR reference for matched-residual scaling.
            cmdImageBarrier(cmd, context->nrIn.image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            cmdImageBarrier(cmd, context->nrOut.image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

            VkImageCopy region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.extent = {context->modelWidth, context->modelHeight, 1};
            vkCmdCopyImage(cmd, context->nrIn.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           context->nrOut.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            cmdImageBarrier(cmd, context->nrIn.image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            cmdImageBarrier(cmd, context->nrOut.image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);

            if (useTemporal) {
                nr::TemporalFrame tf{};
                tf.reset = desc->reset;
                context->runtime->record_temporal(cmd, nrOutFrame, controls, tf);
            } else {
                context->runtime->record(cmd, nrOutFrame, controls, desc->reset);
            }
        }
    } catch (const std::exception &) {
        return USVK_ERROR_VULKAN;
    }

    // Prepare nrOut + nrIn for reading, and caller colorOutput for writing in nr_resolve_out.
    cmdImageBarrier(cmd, context->nrOut.image, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    if (!sameImage) {
        cmdImageBarrier(cmd, desc->colorOutput, VK_IMAGE_ASPECT_COLOR_BIT,
                        desc->outputLayout, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    } else {
        // colorInput == colorOutput is already in GENERAL from Phase A; ensure read->write hazard cleared.
        cmdImageBarrier(cmd, desc->colorOutput, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    // Run nr_resolve_out (enlarge/blend back onto caller colorOutput).
    {
        ResolvePushConstants rpc{
            context->displayWidth,
            context->displayHeight,
            context->modelWidth,
            context->modelHeight,
            desc->inputIsLinear ? 1u : 0u,
            std::clamp(desc->intensity, 0.0f, 1.0f),
            white,
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->resolvePipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context->resolvePipe.layout,
                                0, 1, &context->resolvePipe.sets[slot], 0, nullptr);
        vkCmdPushConstants(cmd, context->resolvePipe.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(rpc), &rpc);
        vkCmdDispatch(cmd, (context->displayWidth + 7u) / 8u, (context->displayHeight + 7u) / 8u, 1u);
    }

    // Restore caller image layouts.
    if (sameImage) {
        cmdImageBarrier(cmd, desc->colorOutput, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, desc->outputLayout,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    } else {
        if (srcSampleLayout != desc->inputLayout) {
            cmdImageBarrier(cmd, desc->colorInput, VK_IMAGE_ASPECT_COLOR_BIT,
                            srcSampleLayout, desc->inputLayout,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        }
        cmdImageBarrier(cmd, desc->colorOutput, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, desc->outputLayout,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }

    return USVK_OK;
}

void usvkNrDestroy(UsVkNrContext *context) {
    if (!context) return;
    context->runtime.reset();
    if (context->device) {
        context->resolvePipe.destroy(context->device);
        context->prepPipe.destroy(context->device);
        destroyBridgeImage(context->device, context->nrOut);
        destroyBridgeImage(context->device, context->nrIn);
        if (context->linearSampler) {
            vkDestroySampler(context->device, context->linearSampler, nullptr);
            context->linearSampler = VK_NULL_HANDLE;
        }
    }
    delete context;
}

UsVkNrTier usvkNrGetActiveTier(const UsVkNrContext *context) {
    return context ? context->activeTier : USVK_NR_TIER_AUTO;
}

void usvkNrGetModelExtent(
    const UsVkNrContext *context,
    uint32_t *outWidth,
    uint32_t *outHeight)
{
    if (outWidth) *outWidth = context ? context->modelWidth : 0u;
    if (outHeight) *outHeight = context ? context->modelHeight : 0u;
}

float usvkNrGetLastGpuMs(const UsVkNrContext *context) {
    if (!context || !context->runtime) return 0.0f;
    return context->runtime->last_gpu_ms();
}

} // extern "C"
