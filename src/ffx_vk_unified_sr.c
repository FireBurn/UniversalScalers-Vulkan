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

    /* Probe real Vulkan 1.2/1.3 features and extensions first, keeping
     * deviceName heuristics only as a fallback when features/extensions aren't exposed. */
    VkPhysicalDeviceFeatures features;
    memset(&features, 0, sizeof(features));
    vkGetPhysicalDeviceFeatures(physicalDevice, &features);

    outCaps->supportsFp16 = false;
    outCaps->supportsFormatlessWrite = features.shaderStorageImageWriteWithoutFormat != VK_FALSE;

#if defined(VK_VERSION_1_2)
    if (props.apiVersion >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan12Features vk12 = {0};
        vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
#if defined(VK_VERSION_1_3)
        VkPhysicalDeviceVulkan13Features vk13 = {0};
        vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (props.apiVersion >= VK_API_VERSION_1_3)
            vk12.pNext = &vk13;
#endif
        VkPhysicalDeviceFeatures2 f2 = {0};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &vk12;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &f2);
        outCaps->supportsFp16 = (vk12.shaderFloat16 != VK_FALSE);
        outCaps->supportsInt8 = (vk12.shaderInt8 != VK_FALSE);
        outCaps->supportsBufferDeviceAddress = (vk12.bufferDeviceAddress != VK_FALSE);
#if defined(VK_VERSION_1_3)
        if (props.apiVersion >= VK_API_VERSION_1_3 && vk13.shaderIntegerDotProduct != VK_FALSE)
            outCaps->supportsDot4 = true;
#endif
    }
#endif

    uint32_t extCount = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &extCount, NULL) == VK_SUCCESS && extCount > 0) {
        VkExtensionProperties *exts = (VkExtensionProperties *)calloc(extCount, sizeof(*exts));
        if (exts) {
            if (vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &extCount, exts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < extCount; ++i) {
                    if (strcmp(exts[i].extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
                        outCaps->supportsDot4 = true;
                    } else if (strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix") == 0) {
                        if (outCaps->vendorId == FFX_VK_VENDOR_NVIDIA)
                            outCaps->supportsTensorCores = true;
                        else
                            outCaps->supportsWmma = true;
                    } else if (strcmp(exts[i].extensionName, "VK_KHR_shader_float16_int8") == 0) {
                        /* Only mark if core 1.2 didn't already confirm absence */
                        if (props.apiVersion < VK_API_VERSION_1_2)
                            outCaps->supportsInt8 = true;
                    }
                }
            }
            free(exts);
        }
    }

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
        if (ctx->capabilities.tier == FFX_VK_GPU_TIER_TENSOR_CORES) {
            dInfo.gpuArch = FFX_VK_DLSS_ARCH_NVIDIA_TENSOR;
        } else if (ctx->capabilities.tier == FFX_VK_GPU_TIER_TENSOR_WMMA ||
                   ctx->capabilities.vendorId == FFX_VK_VENDOR_AMD) {
            dInfo.gpuArch = FFX_VK_DLSS_ARCH_RDNA3;
            dInfo.flags |= FFX_VK_DLSS_FLAG_NATIVE_SWIN_ENCODERS;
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

