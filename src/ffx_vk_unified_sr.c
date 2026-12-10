/*
 * Copyright (c) 2026 Q2RTX FSR Vulkan contributors
 * SPDX-License-Identifier: MIT
 */

#include "ffx_vk_unified_sr.h"
#include "ffx_vk_scaler_catalog.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *ffxVkUnifiedSrGetUpscalerName(FfxVkUpscalerType upscaler)
{
    switch (upscaler) {
    case FFX_VK_UPSCALER_AUTO:
        return "Automatic (hardware recommendation)";
    case FFX_VK_UPSCALER_FSR3:
        return "AMD FidelityFX Super Resolution 3.1";
    case FFX_VK_UPSCALER_FSR4:
        return "AMD FidelityFX Super Resolution 4 (INT8/DOT4)";
    case FFX_VK_UPSCALER_DLSS:
        return "DLSS spatial prototype";
    case FFX_VK_UPSCALER_XESS:
        return "XeSS spatial prototype";
    case FFX_VK_UPSCALER_SGSR2:
        return "Qualcomm SGSR 2 (2-pass temporal)";
    case FFX_VK_UPSCALER_NIS:
        return "NVIDIA Image Scaling v1.0.3 (spatial)";
    default:
        return "Unknown Upscaler";
    }
}

const char *ffxVkUnifiedSrGetGpuTierName(FfxVkGpuTier tier)
{
    switch (tier) {
    case FFX_VK_GPU_TIER_GENERIC_COMPUTE:
        return "Tier 1: Generic Compute (All GPUs)";
    case FFX_VK_GPU_TIER_INT8_DOT4:
        return "Tier 2: Integer Dot Product / DP4a";
    case FFX_VK_GPU_TIER_TENSOR_WMMA:
        return "Tier 3: AMD Wave Matrix (RDNA3/RDNA4 WMMA/FP8)";
    case FFX_VK_GPU_TIER_TENSOR_CORES:
        return "Tier 3: NVIDIA Tensor Cores (RTX 20/30/40/50)";
    default:
        return "Unknown Tier";
    }
}

bool ffxVkUnifiedSrGetRenderResolution(
    FfxVkQualityPreset quality,
    VkExtent2D outputExtent,
    VkExtent2D *outInputExtent)
{
    if (!outInputExtent || !outputExtent.width || !outputExtent.height)
        return false;

    float scale = 1.5f; /* Default Quality */
    switch (quality) {
    case FFX_VK_QUALITY_PRESET_NATIVE:
        scale = 1.0f;
        break;
    case FFX_VK_QUALITY_PRESET_QUALITY:
        scale = 1.5f;
        break;
    case FFX_VK_QUALITY_PRESET_BALANCED:
        scale = 1.7f;
        break;
    case FFX_VK_QUALITY_PRESET_PERFORMANCE:
        scale = 2.0f;
        break;
    case FFX_VK_QUALITY_PRESET_ULTRA_PERFORMANCE:
        scale = 3.0f;
        break;
    case FFX_VK_QUALITY_PRESET_DRS:
        scale = 1.5f; /* Dynamic resolution scaling baseline (Quality scale) */
        break;
    default:
        return false;
    }

    outInputExtent->width = (uint32_t)ceilf((float)outputExtent.width / scale);
    outInputExtent->height = (uint32_t)ceilf((float)outputExtent.height / scale);

    /* Guarantee even extents for downsampled/upsampled convolutional pipelines */
    if (outInputExtent->width & 1u)
        outInputExtent->width += 1u;
    if (outInputExtent->height & 1u)
        outInputExtent->height += 1u;

    return true;
}

float ffxVkUnifiedSrCalculateDrsScale(
    float currentFrameTimeMs,
    float targetFrameTimeMs,
    float currentScale,
    float minScale,
    float maxScale)
{
    if (targetFrameTimeMs <= 0.0f || currentFrameTimeMs <= 0.0f)
        return currentScale;

    if (minScale > maxScale) {
        float tmp = minScale;
        minScale = maxScale;
        maxScale = tmp;
    }

    /* Target error: positive when running faster than target, negative when overloaded */
    float error = 1.0f - (currentFrameTimeMs / targetFrameTimeMs);

    /* Deadband: +-2% jitter margin */
    if (fabsf(error) < 0.02f) {
        if (currentScale < minScale) return minScale;
        if (currentScale > maxScale) return maxScale;
        return currentScale;
    }

    /* Adaptive adjustment step with damping to prevent oscillation */
    float step = error * 0.10f * currentScale;

    /* Asymmetric damping: downscale faster (1.25x) to recover framerate quickly */
    if (step < 0.0f)
        step *= 1.25f;

    float newScale = currentScale + step;
    if (newScale < minScale)
        newScale = minScale;
    if (newScale > maxScale)
        newScale = maxScale;

    return newScale;
}

bool ffxVkUnifiedSrQueryGpuCapabilities(
    VkPhysicalDevice physicalDevice,
    FfxVkGpuCapabilities *outCaps)
{
    if (!physicalDevice || !outCaps)
        return false;

    memset(outCaps, 0, sizeof(*outCaps));

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physicalDevice, &props);

    outCaps->vendorId = props.vendorID;
    outCaps->deviceId = props.deviceID;
    snprintf(outCaps->deviceName, sizeof(outCaps->deviceName), "%s", props.deviceName);

    switch (props.vendorID) {
    case FFX_VK_VENDOR_AMD:
        snprintf(outCaps->vendorName, sizeof(outCaps->vendorName), "AMD");
        break;
    case FFX_VK_VENDOR_NVIDIA:
        snprintf(outCaps->vendorName, sizeof(outCaps->vendorName), "NVIDIA");
        break;
    case FFX_VK_VENDOR_INTEL:
        snprintf(outCaps->vendorName, sizeof(outCaps->vendorName), "Intel");
        break;
    case FFX_VK_VENDOR_ARM:
        snprintf(outCaps->vendorName, sizeof(outCaps->vendorName), "ARM");
        break;
    case FFX_VK_VENDOR_QUALCOMM:
        snprintf(outCaps->vendorName, sizeof(outCaps->vendorName), "Qualcomm");
        break;
    default:
        snprintf(outCaps->vendorName, sizeof(outCaps->vendorName), "Unknown");
        break;
    }

    /* Probe real Vulkan 1.1/1.2/1.3 features and extensions first, keeping
     * deviceName heuristics only as a fallback when features/extensions aren't exposed. */
    VkPhysicalDeviceFeatures features;
    memset(&features, 0, sizeof(features));
    vkGetPhysicalDeviceFeatures(physicalDevice, &features);

    outCaps->supportsFp16 = false;
    outCaps->supportsFormatlessWrite = features.shaderStorageImageWriteWithoutFormat != VK_FALSE;

    bool hasDot4Ext = false;
    bool hasCoopMatExt = false;
    bool hasDerivativesExt = false;
    bool hasInt8Ext = false;
    bool hasFloat8Ext = false;
    bool hasCoopMat2Ext = false;

    uint32_t extCount = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &extCount, NULL) == VK_SUCCESS && extCount > 0) {
        VkExtensionProperties *exts = (VkExtensionProperties *)calloc(extCount, sizeof(*exts));
        if (exts) {
            if (vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &extCount, exts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < extCount; ++i) {
                    if (strcmp(exts[i].extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
                        hasDot4Ext = true;
                    } else if (strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix") == 0) {
                        hasCoopMatExt = true;
                    } else if (strcmp(exts[i].extensionName, "VK_KHR_compute_shader_derivatives") == 0) {
                        hasDerivativesExt = true;
                    } else if (strcmp(exts[i].extensionName, "VK_KHR_shader_float16_int8") == 0) {
                        hasInt8Ext = true;
                    } else if (strcmp(exts[i].extensionName, "VK_EXT_shader_float8") == 0) {
                        hasFloat8Ext = true;
                    } else if (strcmp(exts[i].extensionName, "VK_NV_cooperative_matrix2") == 0) {
                        hasCoopMat2Ext = true;
                    }
                }
            }
            free(exts);
        }
    }

#if defined(VK_VERSION_1_2)
    if (props.apiVersion >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan11Features vk11 = {0};
        vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceVulkan12Features vk12 = {0};
        vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
#if defined(VK_VERSION_1_3)
        VkPhysicalDeviceVulkan13Features vk13 = {0};
        vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
#endif
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivFeat = {0};
        derivFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
#endif
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeat = {0};
        coopMatFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
#endif
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
        VkPhysicalDeviceShaderFloat8FeaturesEXT float8Feat = {0};
        float8Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
        VkPhysicalDeviceCooperativeMatrix2FeaturesNV coopMat2Feat = {0};
        coopMat2Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
#endif
        VkPhysicalDeviceFeatures2 f2 = {0};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        void **tail = &f2.pNext;
        *tail = &vk11;
        tail = &vk11.pNext;
        *tail = &vk12;
        tail = &vk12.pNext;
#if defined(VK_VERSION_1_3)
        if (props.apiVersion >= VK_API_VERSION_1_3) {
            *tail = &vk13;
            tail = &vk13.pNext;
        }
#endif
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
        if (hasDerivativesExt) {
            *tail = &derivFeat;
            tail = &derivFeat.pNext;
        }
#endif
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
        if (hasCoopMatExt) {
            *tail = &coopMatFeat;
            tail = &coopMatFeat.pNext;
        }
#endif
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
        if (hasFloat8Ext) {
            *tail = &float8Feat;
            tail = &float8Feat.pNext;
        }
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
        if (hasCoopMat2Ext) {
            *tail = &coopMat2Feat;
            tail = &coopMat2Feat.pNext;
        }
#endif
        (void)tail;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &f2);
        outCaps->supportsFp16 = (vk12.shaderFloat16 != VK_FALSE);
        outCaps->supportsInt8 = (vk12.shaderInt8 != VK_FALSE);
        outCaps->supportsBufferDeviceAddress = (vk12.bufferDeviceAddress != VK_FALSE);
        outCaps->supportsVulkanMemoryModel = (vk12.vulkanMemoryModel != VK_FALSE);
        outCaps->supportsVariablePointers =
            (vk11.variablePointers != VK_FALSE) && (vk11.variablePointersStorageBuffer != VK_FALSE);
#if defined(VK_VERSION_1_3)
        if (props.apiVersion >= VK_API_VERSION_1_3 && vk13.shaderIntegerDotProduct != VK_FALSE)
            outCaps->supportsDot4 = true;
#endif
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
        if (hasDerivativesExt && derivFeat.computeDerivativeGroupLinear != VK_FALSE)
            outCaps->supportsComputeDerivatives = true;
#endif
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
        if (hasCoopMatExt && coopMatFeat.cooperativeMatrix != VK_FALSE) {
            if (outCaps->vendorId == FFX_VK_VENDOR_NVIDIA)
                outCaps->supportsTensorCores = true;
            else
                outCaps->supportsWmma = true;
        }
#endif
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
        if (hasFloat8Ext) {
            outCaps->supportsShaderFloat8 = (float8Feat.shaderFloat8 != VK_FALSE);
            outCaps->supportsShaderFloat8CoopMat =
                outCaps->supportsShaderFloat8 && (float8Feat.shaderFloat8CooperativeMatrix != VK_FALSE);
        }
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
        if (hasCoopMat2Ext && coopMat2Feat.cooperativeMatrixConversions != VK_FALSE)
            outCaps->supportsCoopMat2Conversions = true;
#endif
    }
#endif

    if (hasDot4Ext)
        outCaps->supportsDot4 = true;
    if (hasInt8Ext && props.apiVersion < VK_API_VERSION_1_2)
        outCaps->supportsInt8 = true;
#ifndef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
    if (hasCoopMatExt) {
        if (outCaps->vendorId == FFX_VK_VENDOR_NVIDIA)
            outCaps->supportsTensorCores = true;
        else
            outCaps->supportsWmma = true;
    }
#endif
    if (outCaps->vendorId == FFX_VK_VENDOR_INTEL && hasCoopMatExt && outCaps->supportsWmma)
        outCaps->supportsIntelXmx = true;

    /* Vendor/name fallback when hardware extensions aren't queried (e.g. Vulkan 1.1) */
    if (outCaps->vendorId == FFX_VK_VENDOR_NVIDIA) {
        if (strstr(outCaps->deviceName, "RTX") || strstr(outCaps->deviceName, "rtx") ||
            strstr(outCaps->deviceName, "TITAN V") || strstr(outCaps->deviceName, "Quadro RTX")) {
            outCaps->supportsTensorCores = true;
            outCaps->supportsInt8 = true;
            outCaps->supportsDot4 = true;
            outCaps->supportsBufferDeviceAddress = true;
        }
    } else if (outCaps->vendorId == FFX_VK_VENDOR_AMD) {
        if (strstr(outCaps->deviceName, "RX 7") || strstr(outCaps->deviceName, "RX 8") ||
            strstr(outCaps->deviceName, "Navi 3") || strstr(outCaps->deviceName, "Navi 4") ||
            strstr(outCaps->deviceName, "NAVI3") || strstr(outCaps->deviceName, "NAVI4") ||
            strstr(outCaps->deviceName, "gfx11") || strstr(outCaps->deviceName, "gfx12") ||
            strstr(outCaps->deviceName, "Radeon 7") || strstr(outCaps->deviceName, "Radeon 8")) {
            outCaps->supportsWmma = true;
            outCaps->supportsInt8 = true;
            outCaps->supportsDot4 = true;
            outCaps->supportsBufferDeviceAddress = true;
        } else if (strstr(outCaps->deviceName, "RX 6") || strstr(outCaps->deviceName, "Navi 2") ||
                   strstr(outCaps->deviceName, "NAVI2") || strstr(outCaps->deviceName, "gfx103")) {
            outCaps->supportsInt8 = true;
            outCaps->supportsDot4 = true;
            outCaps->supportsBufferDeviceAddress = true;
        }
    } else if (outCaps->vendorId == FFX_VK_VENDOR_INTEL) {
        if (strstr(outCaps->deviceName, "Arc") || strstr(outCaps->deviceName, "arc") ||
            strstr(outCaps->deviceName, "Alchemist") || strstr(outCaps->deviceName, "Battlemage") ||
            strstr(outCaps->deviceName, "Xe")) {
            outCaps->supportsInt8 = true;
            outCaps->supportsDot4 = true;
            outCaps->supportsBufferDeviceAddress = true;
        }
    }

    if (outCaps->supportsTensorCores) {
        outCaps->tier = FFX_VK_GPU_TIER_TENSOR_CORES;
    } else if (outCaps->supportsWmma) {
        outCaps->tier = FFX_VK_GPU_TIER_TENSOR_WMMA;
    } else if (outCaps->supportsDot4 && outCaps->supportsInt8) {
        outCaps->tier = FFX_VK_GPU_TIER_INT8_DOT4;
    } else {
        outCaps->tier = FFX_VK_GPU_TIER_GENERIC_COMPUTE;
    }

    /* Bitmask of supported upscalers: FSR3, SGSR2, and NIS are card-agnostic. */
    outCaps->supportedUpscalersBitmask =
        (1u << FFX_VK_UPSCALER_FSR3) |
        (1u << FFX_VK_UPSCALER_SGSR2) |
        (1u << FFX_VK_UPSCALER_NIS);

    if (outCaps->supportsDot4 || outCaps->tier >= FFX_VK_GPU_TIER_INT8_DOT4) {
        outCaps->supportedUpscalersBitmask |= (1u << FFX_VK_UPSCALER_FSR4);
        outCaps->supportedUpscalersBitmask |= (1u << FFX_VK_UPSCALER_XESS); /* XeSS DP4a path */
    }

    if (outCaps->supportsTensorCores || outCaps->supportsWmma) {
        outCaps->supportedUpscalersBitmask |= (1u << FFX_VK_UPSCALER_DLSS); /* NVNGX or d4r */
    }

    /* Recommended upscaler choice */
    if (outCaps->supportsTensorCores) {
        outCaps->recommendedUpscaler = FFX_VK_UPSCALER_DLSS;
    } else if (outCaps->supportsWmma) {
        outCaps->recommendedUpscaler = FFX_VK_UPSCALER_DLSS; /* d4r on RDNA3/RDNA4 */
    } else if (outCaps->tier == FFX_VK_GPU_TIER_INT8_DOT4) {
        outCaps->recommendedUpscaler = FFX_VK_UPSCALER_FSR4; /* FSR4 INT8 on RDNA2 / Intel Arc */
    } else {
        outCaps->recommendedUpscaler = FFX_VK_UPSCALER_FSR3; /* FSR 3.1 on legacy GPUs */
    }

    return true;
}

FfxVkUpscalerType ffxVkUnifiedSrResolveUpscaler(
    FfxVkUpscalerType preferred,
    const FfxVkGpuCapabilities *caps)
{
    if (!caps)
        return FFX_VK_UPSCALER_FSR3;

    if (preferred == FFX_VK_UPSCALER_AUTO)
        return caps->recommendedUpscaler;

    /* If preferred upscaler is supported on this GPU, honor it */
    if (caps->supportedUpscalersBitmask & (1u << preferred))
        return preferred;

    /* Fallback chain: DLSS -> FSR4 -> XeSS -> FSR3 */
    if (preferred == FFX_VK_UPSCALER_DLSS) {
        if (caps->supportedUpscalersBitmask & (1u << FFX_VK_UPSCALER_FSR4))
            return FFX_VK_UPSCALER_FSR4;
        if (caps->supportedUpscalersBitmask & (1u << FFX_VK_UPSCALER_XESS))
            return FFX_VK_UPSCALER_XESS;
    } else if (preferred == FFX_VK_UPSCALER_FSR4 || preferred == FFX_VK_UPSCALER_XESS) {
        if (caps->supportedUpscalersBitmask & (1u << FFX_VK_UPSCALER_FSR4))
            return FFX_VK_UPSCALER_FSR4;
    }

    return FFX_VK_UPSCALER_FSR3;
}

FfxVkUpscalerType ffxVkUnifiedSrUpscalerFromMasterId(int masterScalerId)
{
    switch (masterScalerId) {
    case FFX_VK_SCALER_FSR3_1_4:
    case FFX_VK_SCALER_FSR3_1_5:
        return FFX_VK_UPSCALER_FSR3;
    case FFX_VK_SCALER_FSR4_NEURAL:
        return FFX_VK_UPSCALER_FSR4;
    case FFX_VK_SCALER_INTEL_XESS:
        return FFX_VK_UPSCALER_XESS;
    case FFX_VK_SCALER_NVIDIA_DLSS:
        return FFX_VK_UPSCALER_DLSS;
    case FFX_VK_SCALER_UNIFIED_AUTO:
        return FFX_VK_UPSCALER_AUTO;
    case FFX_VK_SCALER_QUALCOMM_SGSR2:
        return FFX_VK_UPSCALER_SGSR2;
    case FFX_VK_SCALER_NVIDIA_NIS:
        return FFX_VK_UPSCALER_NIS;
    default:
        return FFX_VK_UPSCALER_COUNT;
    }
}

static FfxVkPortableDeviceInfo ffxVkUnifiedSrResolveDeviceInfo_(
    const FfxVkUnifiedSrContext *ctx,
    const FfxVkUnifiedSrCreateInfo *info)
{
    if (info->deviceInfo.device != VK_NULL_HANDLE &&
        info->deviceInfo.structSize == sizeof(info->deviceInfo)) {
        return info->deviceInfo;
    }
    FfxVkPortableDeviceInfo devInfo;
    memset(&devInfo, 0, sizeof(devInfo));
    devInfo.structSize = sizeof(devInfo);
    devInfo.physicalDevice = info->physicalDevice;
    devInfo.device = info->device;
    devInfo.getDeviceProcAddr = vkGetDeviceProcAddr;
    devInfo.shaderFloat16Enabled = ctx->capabilities.supportsFp16 ? VK_TRUE : VK_FALSE;
    devInfo.shaderStorageImageWriteWithoutFormatEnabled =
        ctx->capabilities.supportsFormatlessWrite ? VK_TRUE : VK_FALSE;
    return devInfo;
}

VkResult ffxVkUnifiedSrCreate(
    FfxVkUnifiedSrContext *ctx,
    const FfxVkUnifiedSrCreateInfo *info)
{
    if (!ctx || !info)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (info->structSize != sizeof(FfxVkUnifiedSrCreateInfo) ||
        info->version != FFX_VK_UNIFIED_SR_VERSION ||
        info->preferredUpscaler < FFX_VK_UPSCALER_AUTO ||
        info->preferredUpscaler >= FFX_VK_UPSCALER_COUNT)
        return VK_ERROR_INITIALIZATION_FAILED;

    memset(ctx, 0, sizeof(*ctx));
    ctx->createInfo = *info;

    /* Query GPU capabilities */
    if (!ffxVkUnifiedSrQueryGpuCapabilities(info->physicalDevice, &ctx->capabilities)) {
        /* Fallback synthetic capabilities if physical device properties query fails */
        ctx->capabilities.tier = FFX_VK_GPU_TIER_GENERIC_COMPUTE;
        ctx->capabilities.supportedUpscalersBitmask =
            (1u << FFX_VK_UPSCALER_FSR3) |
            (1u << FFX_VK_UPSCALER_SGSR2) |
            (1u << FFX_VK_UPSCALER_NIS);
        ctx->capabilities.recommendedUpscaler = FFX_VK_UPSCALER_FSR3;
    }

    if ((info->flags & FFX_VK_UNIFIED_SR_FLAG_STRICT_BACKEND) != 0 &&
        info->preferredUpscaler != FFX_VK_UPSCALER_AUTO) {
        ctx->activeUpscaler = info->preferredUpscaler;
    } else {
        ctx->activeUpscaler = ffxVkUnifiedSrResolveUpscaler(info->preferredUpscaler, &ctx->capabilities);
    }
    ctx->initialized = 1;

    /* Initialize native compute pipelines if a valid Vulkan device was provided */
    if (info->device != VK_NULL_HANDLE) {
        FfxVkPortableResult result = FFX_VK_PORTABLE_OK;
        if (ctx->activeUpscaler == FFX_VK_UPSCALER_XESS) {
            result = ffxVkXessCreatePipeline(info->device, &ctx->xessPipeline);
        } else if (ctx->activeUpscaler == FFX_VK_UPSCALER_DLSS) {
            result = ffxVkDlssCreatePipeline(info->device, &ctx->dlssPipeline);
            if (result == FFX_VK_PORTABLE_OK && info->dlssModelData && info->dlssModelSizeBytes > 0) {
                (void)ffxVkDlssPipelineSetModel(&ctx->dlssPipeline, info->dlssModelData, info->dlssModelSizeBytes);
            }
        } else if (ctx->activeUpscaler == FFX_VK_UPSCALER_SGSR2 &&
                   info->physicalDevice != VK_NULL_HANDLE &&
                   info->maxInputExtent.width > 0 && info->maxInputExtent.height > 0 &&
                   info->maxOutputExtent.width > 0 && info->maxOutputExtent.height > 0) {
            FfxVkSgsr2CreateInfo sInfo = {0};
            sInfo.structSize = sizeof(sInfo);
            sInfo.deviceInfo = ffxVkUnifiedSrResolveDeviceInfo_(ctx, info);
            sInfo.maxRenderSize = (FfxVkPortableExtent2D){info->maxInputExtent.width, info->maxInputExtent.height};
            sInfo.maxDisplaySize = (FfxVkPortableExtent2D){info->maxOutputExtent.width, info->maxOutputExtent.height};
            sInfo.depthInverted = info->depthInverted;
            result = ffxVkSgsr2Create(&sInfo, &ctx->sgsr2Context);
        } else if (ctx->activeUpscaler == FFX_VK_UPSCALER_NIS &&
                   info->physicalDevice != VK_NULL_HANDLE &&
                   info->maxInputExtent.width > 0 && info->maxInputExtent.height > 0 &&
                   info->maxOutputExtent.width > 0 && info->maxOutputExtent.height > 0) {
            FfxVkNisCreateInfo nInfo = {0};
            nInfo.structSize = sizeof(nInfo);
            nInfo.deviceInfo = ffxVkUnifiedSrResolveDeviceInfo_(ctx, info);
            nInfo.maxRenderSize = (FfxVkPortableExtent2D){info->maxInputExtent.width, info->maxInputExtent.height};
            nInfo.maxDisplaySize = (FfxVkPortableExtent2D){info->maxOutputExtent.width, info->maxOutputExtent.height};
            nInfo.hdrLinear = (info->deviceInfo.device != VK_NULL_HANDLE) ? info->hdrLinear : VK_TRUE;
            result = ffxVkNisCreate(&nInfo, &ctx->nisContext);
        } else if ((ctx->activeUpscaler == FFX_VK_UPSCALER_FSR3 ||
                    ctx->activeUpscaler == FFX_VK_UPSCALER_FSR4) &&
                   info->physicalDevice != VK_NULL_HANDLE &&
                   info->maxInputExtent.width > 0 && info->maxInputExtent.height > 0 &&
                   info->maxOutputExtent.width > 0 && info->maxOutputExtent.height > 0) {
            FfxVkPortableDeviceInfo devInfo = ffxVkUnifiedSrResolveDeviceInfo_(ctx, info);
            FfxVkPortableUpscaleCreateInfo upInfo;
            FfxVkPortableUpscaleContext *fsr3Ctx = NULL;

            memset(&upInfo, 0, sizeof(upInfo));
            upInfo.structSize = sizeof(upInfo);
            upInfo.flags = FFX_VK_PORTABLE_CONTEXT_HDR_COLOR_INPUT |
                FFX_VK_PORTABLE_CONTEXT_AUTO_EXPOSURE;
            if (info->depthInverted)
                upInfo.flags |= FFX_VK_PORTABLE_CONTEXT_DEPTH_INVERTED;
            if ((info->flags & FFX_VK_UNIFIED_SR_FLAG_DEBUG_CHECKING) != 0)
                upInfo.flags |= FFX_VK_PORTABLE_CONTEXT_DEBUG_CHECKING;
            upInfo.maxRenderSize.width = info->maxInputExtent.width;
            upInfo.maxRenderSize.height = info->maxInputExtent.height;
            upInfo.maxOutputSize.width = info->maxOutputExtent.width;
            upInfo.maxOutputSize.height = info->maxOutputExtent.height;

            if (ffxVkPortableUpscaleContextCreate(&devInfo, &upInfo, &fsr3Ctx) == FFX_VK_PORTABLE_OK) {
                ctx->backendContext = fsr3Ctx;
            }
        }
        if (result != FFX_VK_PORTABLE_OK) {
            ffxVkUnifiedSrDestroy(ctx);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }

    return VK_SUCCESS;
}

VkResult ffxVkUnifiedSrGetReadiness(
    const FfxVkUnifiedSrContext *ctx, const char **reason)
{
    VkResult result = VK_ERROR_INITIALIZATION_FAILED;
    const char *message = "Unified SR context is not initialized";
    if (ctx && ctx->initialized) {
        switch (ctx->activeUpscaler) {
        case FFX_VK_UPSCALER_FSR3:
            if (ctx->createInfo.device && ctx->backendContext) {
                result = VK_SUCCESS;
                message = "AMD FidelityFX Super Resolution 3.1.4 native Vulkan ready";
            } else {
                message = "Auto unavailable: FSR dispatch integration is not implemented";
                result = VK_ERROR_FEATURE_NOT_PRESENT;
            }
            break;
        case FFX_VK_UPSCALER_FSR4:
            if (ctx->createInfo.device && ctx->backendContext) {
                result = VK_SUCCESS;
                message = "AMD FidelityFX Super Resolution 4 / 3.1.4 native Vulkan ready";
            } else {
                message = "Auto unavailable: FSR dispatch integration is not implemented";
                result = VK_ERROR_FEATURE_NOT_PRESENT;
            }
            break;
        case FFX_VK_UPSCALER_XESS:
            message = "XeSS prototype pipeline is unavailable";
            if (ctx->createInfo.device && ctx->xessPipeline.pipeline) {
                result = VK_SUCCESS;
                message = "XeSS spatial prototype ready (not recovered model inference)";
            }
            break;
        case FFX_VK_UPSCALER_DLSS:
            message = "DLSS prototype pipeline is unavailable";
            if (ctx->createInfo.device && ctx->dlssPipeline.pipeline) {
                result = VK_SUCCESS;
                message = "DLSS spatial prototype ready (not recovered model inference)";
            }
            break;
        case FFX_VK_UPSCALER_SGSR2:
            message = "SGSR 2 context is unavailable";
            if (ctx->createInfo.device && ctx->sgsr2Context) {
                result = VK_SUCCESS;
                message = "Qualcomm SGSR 2 2-pass temporal compute ready";
            }
            break;
        case FFX_VK_UPSCALER_NIS:
            message = "NIS context is unavailable";
            if (ctx->createInfo.device && ctx->nisContext) {
                result = VK_SUCCESS;
                message = "NVIDIA Image Scaling v1.0.3 spatial compute ready";
            }
            break;
        default:
            message = "Unified SR selected backend is invalid";
            result = VK_ERROR_FEATURE_NOT_PRESENT;
            break;
        }
    }
    if (reason)
        *reason = message;
    return result;
}

VkResult ffxVkUnifiedSrDispatch(
    FfxVkUnifiedSrContext *ctx,
    const FfxVkUnifiedSrDispatchInfo *dispatchInfo)
{
    if (!ctx || !ctx->initialized || !dispatchInfo)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (dispatchInfo->structSize != sizeof(FfxVkUnifiedSrDispatchInfo) ||
        dispatchInfo->version != FFX_VK_UNIFIED_SR_VERSION)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (!dispatchInfo->commandBuffer)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (!dispatchInfo->inputExtent.width || !dispatchInfo->inputExtent.height ||
        !dispatchInfo->outputExtent.width || !dispatchInfo->outputExtent.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    VkResult readiness = ffxVkUnifiedSrGetReadiness(ctx, NULL);
    if (readiness != VK_SUCCESS)
        return readiness;

    /* Missing images/views must never turn this into a successful no-op. */
    if (!dispatchInfo->colorIn.image || !dispatchInfo->colorIn.view ||
        !dispatchInfo->colorOut.image || !dispatchInfo->colorOut.view)
        return VK_ERROR_VALIDATION_FAILED_EXT;
    if (ctx->activeUpscaler != FFX_VK_UPSCALER_NIS &&
        (!dispatchInfo->depth.image || !dispatchInfo->depth.view ||
         !dispatchInfo->motionVectors.image || !dispatchInfo->motionVectors.view))
        return VK_ERROR_VALIDATION_FAILED_EXT;

    const FfxVkPortableFloat2 mvScale = {
        dispatchInfo->motionVectorScale.x != 0.0f
            ? dispatchInfo->motionVectorScale.x : (float)dispatchInfo->inputExtent.width,
        dispatchInfo->motionVectorScale.y != 0.0f
            ? dispatchInfo->motionVectorScale.y : (float)dispatchInfo->inputExtent.height
    };
    const float preExposure = dispatchInfo->preExposure > 0.0f ? dispatchInfo->preExposure : 1.0f;
    const float nearZ = dispatchInfo->cameraNear > 0.0f ? dispatchInfo->cameraNear : 0.1f;
    const float farZ = dispatchInfo->cameraFar > nearZ ? dispatchInfo->cameraFar : 1000.0f;
    const float fovY = dispatchInfo->cameraFovVerticalRadians > 0.0f
        ? dispatchInfo->cameraFovVerticalRadians : 1.0f;

    /* Route dispatch according to active upscaler */
    switch (ctx->activeUpscaler) {
    case FFX_VK_UPSCALER_XESS: {
        FfxVkXessCreateInfo xInfo;
        memset(&xInfo, 0, sizeof(xInfo));
        xInfo.structSize = sizeof(xInfo);
        xInfo.contractVersion = FFX_VK_XESS_CONTRACT_VERSION;
        xInfo.path = FFX_VK_XESS_PATH_DP4A;
        xInfo.maxInputExtent = ctx->createInfo.maxInputExtent;
        xInfo.maxOutputExtent = ctx->createInfo.maxOutputExtent;

        FfxVkXessDispatchInfo xDsp;
        memset(&xDsp, 0, sizeof(xDsp));
        xDsp.structSize = sizeof(xDsp);
        xDsp.contractVersion = FFX_VK_XESS_CONTRACT_VERSION;
        xDsp.commandBuffer = dispatchInfo->commandBuffer;
        xDsp.colorIn = dispatchInfo->colorIn;
        xDsp.velocity = dispatchInfo->motionVectors;
        xDsp.depth = dispatchInfo->depth;
        xDsp.colorOut = dispatchInfo->colorOut;
        xDsp.inputExtent = dispatchInfo->inputExtent;
        xDsp.outputExtent = dispatchInfo->outputExtent;
        xDsp.jitterOffsetX = dispatchInfo->jitterOffsetX;
        xDsp.jitterOffsetY = dispatchInfo->jitterOffsetY;
        xDsp.sharpness = dispatchInfo->sharpness;
        xDsp.resetHistory = dispatchInfo->resetHistory;

        if (dispatchInfo->colorIn.image != VK_NULL_HANDLE) {
            uint64_t issues = ffxVkXessValidateDispatchInfo(&xInfo, &xDsp);
            if (issues != FFX_VK_XESS_VALIDATION_NONE)
                return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        if (ctx->xessPipeline.pipeline != VK_NULL_HANDLE && dispatchInfo->colorIn.view != VK_NULL_HANDLE) {
            FfxVkPortableResult pres = ffxVkXessExecuteDispatch(dispatchInfo->commandBuffer, &ctx->xessPipeline, &xDsp);
            if (pres != FFX_VK_PORTABLE_OK)
                return VK_ERROR_UNKNOWN;
        }
        break;
    }
    case FFX_VK_UPSCALER_DLSS: {
        FfxVkDlssPreset preset = FFX_VK_DLSS_PRESET_PERFORMANCE;
        switch (ctx->createInfo.quality) {
        case FFX_VK_QUALITY_PRESET_NATIVE: preset = FFX_VK_DLSS_PRESET_DLAA; break;
        case FFX_VK_QUALITY_PRESET_QUALITY: preset = FFX_VK_DLSS_PRESET_QUALITY; break;
        case FFX_VK_QUALITY_PRESET_BALANCED: preset = FFX_VK_DLSS_PRESET_BALANCED; break;
        case FFX_VK_QUALITY_PRESET_ULTRA_PERFORMANCE: preset = FFX_VK_DLSS_PRESET_ULTRA_PERFORMANCE; break;
        default: preset = FFX_VK_DLSS_PRESET_PERFORMANCE; break;
        }

        FfxVkDlssCreateInfo dInfo;
        memset(&dInfo, 0, sizeof(dInfo));
        dInfo.structSize = sizeof(dInfo);
        dInfo.contractVersion = FFX_VK_DLSS_CONTRACT_VERSION;
        dInfo.model = FFX_VK_DLSS_MODEL_4_SWIN_K;
        dInfo.preset = preset;
        dInfo.flags = FFX_VK_DLSS_FLAG_AUTO_EXPOSURE | FFX_VK_DLSS_FLAG_HDR_INPUT;
        if (dispatchInfo->dlssArchOverride != FFX_VK_DLSS_ARCH_UNKNOWN) {
            dInfo.gpuArch = dispatchInfo->dlssArchOverride;
            if (dInfo.gpuArch == FFX_VK_DLSS_ARCH_RDNA3 || dInfo.gpuArch == FFX_VK_DLSS_ARCH_RDNA4) {
                dInfo.flags |= FFX_VK_DLSS_FLAG_NATIVE_SWIN_ENCODERS;
                if (dInfo.gpuArch == FFX_VK_DLSS_ARCH_RDNA4)
                    dInfo.flags |= FFX_VK_DLSS_FLAG_NATIVE_FP8;
            }
        } else if (ctx->capabilities.tier == FFX_VK_GPU_TIER_TENSOR_CORES) {
            dInfo.gpuArch = FFX_VK_DLSS_ARCH_NVIDIA_TENSOR;
        } else if (ctx->capabilities.tier == FFX_VK_GPU_TIER_TENSOR_WMMA ||
                   ctx->capabilities.vendorId == FFX_VK_VENDOR_AMD) {
            if (ctx->capabilities.supportsWmma && ctx->capabilities.supportsShaderFloat8CoopMat) {
                dInfo.gpuArch = FFX_VK_DLSS_ARCH_RDNA4;
                dInfo.flags |= FFX_VK_DLSS_FLAG_NATIVE_SWIN_ENCODERS | FFX_VK_DLSS_FLAG_NATIVE_FP8;
            } else if (ctx->capabilities.supportsWmma) {
                dInfo.gpuArch = FFX_VK_DLSS_ARCH_RDNA3;
                dInfo.flags |= FFX_VK_DLSS_FLAG_NATIVE_SWIN_ENCODERS;
            } else {
                dInfo.gpuArch = FFX_VK_DLSS_ARCH_GENERIC_VULKAN;
            }
        } else {
            dInfo.gpuArch = FFX_VK_DLSS_ARCH_GENERIC_VULKAN;
        }
        dInfo.maxRenderSize = (FfxVkPortableExtent2D){ ctx->createInfo.maxInputExtent.width, ctx->createInfo.maxInputExtent.height };
        dInfo.displaySize = (FfxVkPortableExtent2D){ ctx->createInfo.maxOutputExtent.width, ctx->createInfo.maxOutputExtent.height };

        FfxVkDlssDispatchInfo dDsp;
        memset(&dDsp, 0, sizeof(dDsp));
        dDsp.structSize = sizeof(dDsp);
        dDsp.contractVersion = FFX_VK_DLSS_CONTRACT_VERSION;
        dDsp.renderSize = (FfxVkPortableExtent2D){ dispatchInfo->inputExtent.width, dispatchInfo->inputExtent.height };
        dDsp.color = dispatchInfo->colorIn;
        dDsp.depth = dispatchInfo->depth;
        dDsp.motionVectors = dispatchInfo->motionVectors;
        dDsp.output = dispatchInfo->colorOut;
        dDsp.jitterOffset = (FfxVkPortableFloat2){ dispatchInfo->jitterOffsetX, dispatchInfo->jitterOffsetY };
        dDsp.motionVectorScale = mvScale;
        dDsp.verticalFov = fovY;
        dDsp.nearZ = nearZ;
        dDsp.farZ = farZ;
        dDsp.preExposure = preExposure;
        dDsp.frameReset = dispatchInfo->resetHistory ? VK_TRUE : VK_FALSE;

        if (dispatchInfo->colorIn.image != VK_NULL_HANDLE) {
            uint64_t issues = 0;
            FfxVkPortableResult res = ffxVkDlssValidateDispatchInfo(&dInfo, &dDsp, &issues);
            if (res != FFX_VK_PORTABLE_OK || issues != 0)
                return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        const FfxVkDlssModel activeModel = dispatchInfo->dlssModelOverride != 0
            ? dispatchInfo->dlssModelOverride
            : ffxVkDlssRecommendedModelForPreset(preset);
        ffxVkDlssPipelineSetActiveModel(&ctx->dlssPipeline, activeModel);

        if (ctx->dlssPipeline.pipeline != VK_NULL_HANDLE && dispatchInfo->colorIn.view != VK_NULL_HANDLE) {
            FfxVkPortableResult pres = ffxVkDlssExecuteDispatch(dispatchInfo->commandBuffer, &ctx->dlssPipeline, &dDsp);
            if (pres != FFX_VK_PORTABLE_OK)
                return VK_ERROR_UNKNOWN;
        }
        break;
    }
    case FFX_VK_UPSCALER_FSR3:
    case FFX_VK_UPSCALER_FSR4: {
        if (!ctx->backendContext)
            return VK_ERROR_FEATURE_NOT_PRESENT;
        FfxVkPortableUpscaleDispatchInfo fDsp;
        memset(&fDsp, 0, sizeof(fDsp));
        fDsp.structSize = sizeof(fDsp);
        fDsp.commandBuffer = dispatchInfo->commandBuffer;
        fDsp.color = dispatchInfo->colorIn;
        fDsp.depth = dispatchInfo->depth;
        fDsp.motionVectors = dispatchInfo->motionVectors;
        fDsp.exposure = dispatchInfo->exposure;
        if (!fDsp.exposure.structSize)
            fDsp.exposure.structSize = sizeof(fDsp.exposure);
        fDsp.reactiveMask = dispatchInfo->reactiveMask;
        if (!fDsp.reactiveMask.structSize)
            fDsp.reactiveMask.structSize = sizeof(fDsp.reactiveMask);
        fDsp.transparencyAndCompositionMask = dispatchInfo->transparencyAndCompositionMask;
        if (!fDsp.transparencyAndCompositionMask.structSize)
            fDsp.transparencyAndCompositionMask.structSize =
                sizeof(fDsp.transparencyAndCompositionMask);
        fDsp.output = dispatchInfo->colorOut;
        fDsp.jitterOffset.x = dispatchInfo->jitterOffsetX;
        fDsp.jitterOffset.y = dispatchInfo->jitterOffsetY;
        fDsp.motionVectorScale = mvScale;
        fDsp.renderSize.width = dispatchInfo->inputExtent.width;
        fDsp.renderSize.height = dispatchInfo->inputExtent.height;
        fDsp.outputSize.width = dispatchInfo->outputExtent.width;
        fDsp.outputSize.height = dispatchInfo->outputExtent.height;
        fDsp.enableSharpening = dispatchInfo->sharpness > 0.0f ? VK_TRUE : VK_FALSE;
        fDsp.sharpness = dispatchInfo->sharpness;
        fDsp.frameTimeMilliseconds = dispatchInfo->frameTimeMs > 0.0f
            ? dispatchInfo->frameTimeMs : 16.667f;
        fDsp.preExposure = preExposure;
        fDsp.reset = dispatchInfo->resetHistory ? VK_TRUE : VK_FALSE;
        fDsp.cameraNear = nearZ;
        fDsp.cameraFar = farZ;
        fDsp.cameraVerticalFovRadians = fovY;
        fDsp.viewSpaceToMeters = dispatchInfo->viewSpaceToMeters > 0.0f
            ? dispatchInfo->viewSpaceToMeters : 1.0f;
        fDsp.frameId = dispatchInfo->frameId;
        FfxVkPortableResult pres = ffxVkPortableUpscaleContextRecordDispatch(
            (FfxVkPortableUpscaleContext *)ctx->backendContext, &fDsp);
        if (pres != FFX_VK_PORTABLE_OK)
            return VK_ERROR_UNKNOWN;
        break;
    }
    case FFX_VK_UPSCALER_SGSR2: {
        FfxVkSgsr2DispatchInfo sDsp;
        memset(&sDsp, 0, sizeof(sDsp));
        sDsp.structSize = sizeof(sDsp);
        sDsp.commandBuffer = dispatchInfo->commandBuffer;
        sDsp.color = dispatchInfo->colorIn;
        sDsp.depth = dispatchInfo->depth;
        sDsp.motionVectors = dispatchInfo->motionVectors;
        sDsp.output = dispatchInfo->colorOut;
        sDsp.renderSize = (FfxVkPortableExtent2D){dispatchInfo->inputExtent.width, dispatchInfo->inputExtent.height};
        sDsp.displaySize = (FfxVkPortableExtent2D){dispatchInfo->outputExtent.width, dispatchInfo->outputExtent.height};
        sDsp.jitterOffset = (FfxVkPortableFloat2){dispatchInfo->jitterOffsetX, dispatchInfo->jitterOffsetY};
        sDsp.motionVectorScale = mvScale;
        sDsp.preExposure = preExposure;
        sDsp.cameraNear = nearZ;
        sDsp.cameraFar = farZ;
        sDsp.cameraFovHorizontalRadians = fovY;
        sDsp.reset = dispatchInfo->resetHistory ? VK_TRUE : VK_FALSE;
        if (ffxVkSgsr2Dispatch(ctx->sgsr2Context, &sDsp) != FFX_VK_PORTABLE_OK)
            return VK_ERROR_UNKNOWN;
        break;
    }
    case FFX_VK_UPSCALER_NIS: {
        FfxVkNisDispatchInfo nDsp;
        memset(&nDsp, 0, sizeof(nDsp));
        nDsp.structSize = sizeof(nDsp);
        nDsp.commandBuffer = dispatchInfo->commandBuffer;
        nDsp.color = dispatchInfo->colorIn;
        nDsp.output = dispatchInfo->colorOut;
        nDsp.renderSize = (FfxVkPortableExtent2D){dispatchInfo->inputExtent.width, dispatchInfo->inputExtent.height};
        nDsp.displaySize = (FfxVkPortableExtent2D){dispatchInfo->outputExtent.width, dispatchInfo->outputExtent.height};
        nDsp.sharpness = dispatchInfo->sharpness;
        nDsp.preExposure = preExposure;
        if (ffxVkNisDispatch(ctx->nisContext, &nDsp) != FFX_VK_PORTABLE_OK)
            return VK_ERROR_UNKNOWN;
        break;
    }
    default:
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    return VK_SUCCESS;
}

void ffxVkUnifiedSrDestroy(FfxVkUnifiedSrContext *ctx)
{
    if (!ctx || !ctx->initialized)
        return;

    if (ctx->createInfo.device != VK_NULL_HANDLE) {
        if (ctx->backendContext != NULL) {
            (void)ffxVkPortableUpscaleContextDestroy(
                (FfxVkPortableUpscaleContext *)ctx->backendContext);
        }
        ffxVkXessDestroyPipeline(ctx->createInfo.device, &ctx->xessPipeline);
        ffxVkDlssDestroyPipeline(ctx->createInfo.device, &ctx->dlssPipeline);
        if (ctx->sgsr2Context != NULL) {
            ffxVkSgsr2Destroy(ctx->sgsr2Context);
            ctx->sgsr2Context = NULL;
        }
        if (ctx->nisContext != NULL) {
            ffxVkNisDestroy(ctx->nisContext);
            ctx->nisContext = NULL;
        }
    }

    ctx->initialized = 0;
    ctx->backendContext = NULL;
}

static void append_missing_entry_(char *dst, size_t dstSize, const char *tag, const char *reason)
{
    if (!dst || !dstSize || !tag || !reason || !reason[0])
        return;
    size_t len = strlen(dst);
    if (len + 4u >= dstSize)
        return;
    snprintf(dst + len, dstSize - len, "%s%s: %s",
        len > 0u ? "; " : "", tag, reason);
}

static void set_choice_bit_(const FfxVkScalerOption *opt, int value, uint32_t *mask)
{
    if (!opt || !mask)
        return;
    for (size_t i = 0; i < opt->choiceCount; ++i) {
        if (opt->choices[i].value == value && i < 32u) {
            *mask |= (1u << (unsigned)i);
            return;
        }
    }
}

bool ffxVkUnifiedSrCheckFsr4VariantSupport(
    const FfxVkGpuCapabilities *caps,
    FfxFsr4ModelVariant variant,
    const FfxVkInstalledAssets *assets,
    const char **outMissingReason)
{
    const char *reason = NULL;
    bool ok = false;

    if (!caps) {
        if (outMissingReason) *outMissingReason = "GPU capabilities unknown";
        return false;
    }

    switch (variant) {
    case FFX_FSR4_VARIANT_412_FP8:
        if (assets && !assets->hasFsr4412Fp8) {
            reason = "missing 412_fp8 model assets";
        } else if (!caps->supportsWmma || !caps->supportsShaderFloat8CoopMat) {
            reason = "needs VK_EXT_shader_float8 + FP8 CoopMat";
        } else if (!caps->supportsCoopMat2Conversions) {
            reason = "needs VK_NV_cooperative_matrix2";
        } else if (!caps->supportsFp16 || !caps->supportsInt8 ||
                   !caps->supportsVariablePointers || !caps->supportsVulkanMemoryModel) {
            reason = "needs FP16, Int8, VariablePointers & VkMemoryModel";
        } else {
            ok = true;
        }
        break;
    case FFX_FSR4_VARIANT_412_RDNA3_INT8:
        if (assets && !assets->hasFsr4412Rdna3) {
            reason = "missing 412_i8 model assets";
        } else if (!caps->supportsInt8) {
            reason = "needs shaderInt8";
        } else if (!caps->supportsDot4) {
            reason = "needs integer dot product";
        } else if (!caps->supportsComputeDerivatives) {
            reason = "needs computeDerivativeGroupLinear";
        } else if (!caps->supportsFp16) {
            reason = "needs shaderFloat16";
        } else {
            ok = true;
        }
        break;
    case FFX_FSR4_VARIANT_412_NAVI2_INT8:
        if (assets && !assets->hasFsr4412Navi2) {
            reason = "missing 412_i8_2 model assets";
        } else if (!caps->supportsDot4) {
            reason = "needs integer dot product";
        } else if (!caps->supportsFp16) {
            reason = "needs shaderFloat16";
        } else {
            ok = true;
        }
        break;
    case FFX_FSR4_VARIANT_412_LITE_INT8:
        if (assets && !assets->hasFsr4412Lite) {
            reason = "missing 412_lite_i8 model assets";
        } else if (!caps->supportsDot4) {
            reason = "needs integer dot product";
        } else if (!caps->supportsComputeDerivatives) {
            reason = "needs computeDerivativeGroupLinear";
        } else if (!caps->supportsFp16) {
            reason = "needs shaderFloat16";
        } else {
            ok = true;
        }
        break;
    case FFX_FSR4_VARIANT_V07_INT8:
        if (assets && !assets->hasFsr4V07) {
            reason = "missing v07_i8 model assets";
        } else if (!caps->supportsInt8) {
            reason = "needs shaderInt8";
        } else if (!caps->supportsDot4) {
            reason = "needs integer dot product";
        } else if (!caps->supportsComputeDerivatives) {
            reason = "needs computeDerivativeGroupLinear";
        } else if (!caps->supportsFp16) {
            reason = "needs shaderFloat16";
        } else {
            ok = true;
        }
        break;
    default:
        reason = "unknown FSR4 variant";
        break;
    }

    if (outMissingReason)
        *outMissingReason = reason;
    return ok;
}

FfxFsr4ModelVariant ffxVkUnifiedSrSelectBestFsr4Variant(
    const FfxVkGpuCapabilities *caps,
    const FfxVkInstalledAssets *assets,
    bool *outFound)
{
    static const FfxFsr4ModelVariant kWmmaOrder[] = {
        FFX_FSR4_VARIANT_412_FP8,
        FFX_FSR4_VARIANT_412_RDNA3_INT8,
        FFX_FSR4_VARIANT_412_NAVI2_INT8,
        FFX_FSR4_VARIANT_412_LITE_INT8,
        FFX_FSR4_VARIANT_V07_INT8,
    };
    static const FfxFsr4ModelVariant kNonWmmaOrder[] = {
        FFX_FSR4_VARIANT_412_NAVI2_INT8,
        FFX_FSR4_VARIANT_412_RDNA3_INT8,
        FFX_FSR4_VARIANT_412_LITE_INT8,
        FFX_FSR4_VARIANT_V07_INT8,
        FFX_FSR4_VARIANT_412_FP8,
    };
    const FfxFsr4ModelVariant *order = (caps && caps->supportsWmma) ? kWmmaOrder : kNonWmmaOrder;
    const size_t count = sizeof(kWmmaOrder) / sizeof(kWmmaOrder[0]);
    for (size_t i = 0; i < count; ++i) {
        if (ffxVkUnifiedSrCheckFsr4VariantSupport(caps, order[i], assets, NULL)) {
            if (outFound) *outFound = true;
            return order[i];
        }
    }
    if (outFound) *outFound = false;
    return FFX_FSR4_VARIANT_412_NAVI2_INT8;
}

void ffxVkUnifiedSrEvaluateFsr4Variants(
    const FfxVkGpuCapabilities *caps,
    const FfxVkInstalledAssets *assets,
    FfxVkChoiceAvailability *outAvail)
{
    static const struct {
        int choiceValue;
        FfxFsr4ModelVariant variant;
        const char *shortName;
    } kMap[] = {
        { 5, FFX_FSR4_VARIANT_412_FP8,        "412_fp8" },
        { 3, FFX_FSR4_VARIANT_412_RDNA3_INT8, "412_i8" },
        { 1, FFX_FSR4_VARIANT_412_NAVI2_INT8, "412_i8_2" },
        { 2, FFX_FSR4_VARIANT_412_LITE_INT8,  "412_lite_i8" },
        { 4, FFX_FSR4_VARIANT_V07_INT8,       "v07_i8" },
    };
    if (!outAvail)
        return;
    memset(outAvail, 0, sizeof(*outAvail));
    const FfxVkScalerOption *opt = ffxVkScalerOption(FFX_VK_SCALER_OPTION_VARIANT);
    bool anyFound = false;
    FfxFsr4ModelVariant best = ffxVkUnifiedSrSelectBestFsr4Variant(caps, assets, &anyFound);

    for (size_t i = 0; i < sizeof(kMap) / sizeof(kMap[0]); ++i) {
        const char *reason = NULL;
        if (ffxVkUnifiedSrCheckFsr4VariantSupport(caps, kMap[i].variant, assets, &reason)) {
            set_choice_bit_(opt, kMap[i].choiceValue, &outAvail->enabledChoiceMask);
            if (kMap[i].variant == best)
                outAvail->recommendedChoiceValue = kMap[i].choiceValue;
        } else {
            append_missing_entry_(outAvail->missingSummary, sizeof(outAvail->missingSummary),
                kMap[i].shortName, reason);
        }
    }
    if (anyFound)
        set_choice_bit_(opt, 0, &outAvail->enabledChoiceMask); /* auto */
}

void ffxVkUnifiedSrEvaluateXessVariants(
    const FfxVkGpuCapabilities *caps,
    const FfxVkInstalledAssets *assets,
    FfxVkChoiceAvailability *outAvail)
{
    if (!outAvail)
        return;
    memset(outAvail, 0, sizeof(*outAvail));
    const FfxVkScalerOption *opt = ffxVkScalerOption(FFX_VK_SCALER_OPTION_XESS_VARIANT);
    const bool xmxOk = caps && caps->vendorId == FFX_VK_VENDOR_INTEL && caps->supportsIntelXmx;
    const bool dp4aHw = caps && (caps->supportsDot4 || caps->tier >= FFX_VK_GPU_TIER_INT8_DOT4);
    const bool dp4aAssets = !assets || assets->hasXessDp4aModel;
    const bool dp4aOk = dp4aHw && dp4aAssets;
    const bool spatialOk = caps && caps->supportsFp16;

    if (xmxOk)
        set_choice_bit_(opt, 1, &outAvail->enabledChoiceMask);
    else
        append_missing_entry_(outAvail->missingSummary, sizeof(outAvail->missingSummary),
            "xmx", "needs Intel Arc XMX");

    if (dp4aOk)
        set_choice_bit_(opt, 2, &outAvail->enabledChoiceMask);
    else
        append_missing_entry_(outAvail->missingSummary, sizeof(outAvail->missingSummary),
            "dp4a", dp4aHw ? "missing xess-quality-1.xessvk" : "needs integer dot product");

    if (spatialOk)
        set_choice_bit_(opt, 3, &outAvail->enabledChoiceMask);
    else
        append_missing_entry_(outAvail->missingSummary, sizeof(outAvail->missingSummary),
            "spatial", "needs shaderFloat16");

    if (xmxOk)
        outAvail->recommendedChoiceValue = 1;
    else if (dp4aOk)
        outAvail->recommendedChoiceValue = 2;
    else if (spatialOk)
        outAvail->recommendedChoiceValue = 3;

    if (outAvail->enabledChoiceMask != 0u)
        set_choice_bit_(opt, 0, &outAvail->enabledChoiceMask); /* auto */
}

void ffxVkUnifiedSrEvaluateDlssBackends(
    const FfxVkGpuCapabilities *caps,
    FfxVkChoiceAvailability *outAvail)
{
    if (!outAvail)
        return;
    memset(outAvail, 0, sizeof(*outAvail));
    const FfxVkScalerOption *opt = ffxVkScalerOption(FFX_VK_SCALER_OPTION_DLSS_BACKEND);
    const bool tensorOk = caps && caps->supportsTensorCores;
    const bool wmmaOk = caps && caps->supportsWmma && caps->vendorId == FFX_VK_VENDOR_AMD;
    const bool genericOk = caps && caps->supportsFp16;

    if (tensorOk)
        set_choice_bit_(opt, 1, &outAvail->enabledChoiceMask);
    else
        append_missing_entry_(outAvail->missingSummary, sizeof(outAvail->missingSummary),
            "tensor", "needs NVIDIA Tensor Cores");

    if (wmmaOk)
        set_choice_bit_(opt, 2, &outAvail->enabledChoiceMask);
    else
        append_missing_entry_(outAvail->missingSummary, sizeof(outAvail->missingSummary),
            "wmma", "needs AMD WMMA (RDNA3/RDNA4)");

    if (genericOk)
        set_choice_bit_(opt, 3, &outAvail->enabledChoiceMask);
    else
        append_missing_entry_(outAvail->missingSummary, sizeof(outAvail->missingSummary),
            "generic", "needs shaderFloat16");

    if (tensorOk)
        outAvail->recommendedChoiceValue = 1;
    else if (wmmaOk)
        outAvail->recommendedChoiceValue = 2;
    else if (genericOk)
        outAvail->recommendedChoiceValue = 3;

    if (outAvail->enabledChoiceMask != 0u)
        set_choice_bit_(opt, 0, &outAvail->enabledChoiceMask); /* auto */
}

void ffxVkUnifiedSrEvaluateDlssNrTiers(
    const FfxVkGpuCapabilities *caps,
    const FfxVkInstalledAssets *assets,
    FfxVkChoiceAvailability *outModeAvail,
    FfxVkChoiceAvailability *outTierAvail)
{
    const bool fp8Ok = caps && caps->supportsWmma && caps->supportsShaderFloat8CoopMat &&
        caps->supportsCoopMat2Conversions && caps->supportsFp16 && caps->supportsInt8;
    const bool fp16Ok = caps && (caps->supportsWmma || caps->supportsTensorCores) &&
        caps->supportsFp16 && caps->supportsInt8;
    const bool wave32Ok = caps && caps->supportsFp16 && caps->supportsInt8;
    const bool anyTier = fp8Ok || fp16Ok || wave32Ok;

    if (outTierAvail) {
        memset(outTierAvail, 0, sizeof(*outTierAvail));
        const FfxVkScalerOption *tOpt = ffxVkNeuralRenderOption(FFX_VK_NR_OPTION_TIER);
        if (fp8Ok)
            set_choice_bit_(tOpt, 3, &outTierAvail->enabledChoiceMask);
        else
            append_missing_entry_(outTierAvail->missingSummary, sizeof(outTierAvail->missingSummary),
                "coopmat_fp8", "needs VK_EXT_shader_float8 + FP8 CoopMat");

        if (fp16Ok)
            set_choice_bit_(tOpt, 2, &outTierAvail->enabledChoiceMask);
        else
            append_missing_entry_(outTierAvail->missingSummary, sizeof(outTierAvail->missingSummary),
                "coopmat_fp16", "needs VK_KHR_cooperative_matrix");

        if (wave32Ok)
            set_choice_bit_(tOpt, 1, &outTierAvail->enabledChoiceMask);
        else
            append_missing_entry_(outTierAvail->missingSummary, sizeof(outTierAvail->missingSummary),
                "wave32_sw", "needs shaderFloat16 + shaderInt8");

        if (fp8Ok)
            outTierAvail->recommendedChoiceValue = 3;
        else if (fp16Ok)
            outTierAvail->recommendedChoiceValue = 2;
        else if (wave32Ok)
            outTierAvail->recommendedChoiceValue = 1;

        if (anyTier)
            set_choice_bit_(tOpt, 0, &outTierAvail->enabledChoiceMask); /* auto */
    }

    if (outModeAvail) {
        memset(outModeAvail, 0, sizeof(*outModeAvail));
        outModeAvail->enabledChoiceMask = (1u << FFX_VK_NR_OFF);
        const bool hasSilver = !assets || assets->hasDlssNrSilverAardwold;
        const bool hasSmall = !assets || assets->hasDlssNrSmallFp8;
        if (anyTier && (hasSilver || (fp8Ok && hasSmall))) {
            outModeAvail->enabledChoiceMask |= (1u << FFX_VK_NR_AUTO);
            outModeAvail->recommendedChoiceValue = FFX_VK_NR_AUTO;
        } else {
            append_missing_entry_(outModeAvail->missingSummary, sizeof(outModeAvail->missingSummary),
                "silver_aardwold", hasSilver ? "needs FP16 + Int8" : "missing CC_SILVER_AARDWOLD.bin");
        }
        if (fp8Ok && hasSmall) {
            outModeAvail->enabledChoiceMask |= (1u << FFX_VK_NR_SMALL_FP8);
        } else {
            append_missing_entry_(outModeAvail->missingSummary, sizeof(outModeAvail->missingSummary),
                "small_fp8", !hasSmall ? "missing CC_SMALL_FP8.bin" : "needs FP8 CoopMat (RDNA4/RTX 50)");
        }
    }
}

