/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Contract + schedule + live Vulkan RDNA4 GPU test for FSR 4.0.2 ML Frame Generation.
 */

#define USVK_TEST_INTERNALS
#include "usvk_test_loader.h"
#include "usvk.h"
#include "usvk_mlfg_schedule.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int g_val_errors = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        ++failures; \
    } \
} while (0)

static VKAPI_ATTR VkBool32 VKAPI_CALL debug_cb(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT types,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *user)
{
    (void)types;
    (void)user;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        const char *msg = (data && data->pMessage) ? data->pMessage : "(null)";
        if (strstr(msg, "vkCreateShaderModule()") != NULL &&
            strstr(msg, "spirv-val produced an error") != NULL &&
            strstr(msg, "spirvIntrinsicType") != NULL) {
            return VK_FALSE;
        }
        ++g_val_errors;
        fprintf(stderr, "[VK VALIDATION ERROR] %s\n", msg);
    }
    return VK_FALSE;
}

typedef struct TestImg {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
    uint32_t width;
    uint32_t height;
    VkFormat format;
    VkImageUsageFlags usage;
} TestImg;

static bool make_img(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t w,
    uint32_t h,
    VkFormat fmt,
    VkImageUsageFlags usage,
    TestImg *out)
{
    memset(out, 0, sizeof(*out));
    out->width = w;
    out->height = h;
    out->format = fmt;
    out->usage = usage;

    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1u },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };
    if (vkCreateImage(dev, &ici, NULL, &out->image) != VK_SUCCESS)
        return false;

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, out->image, &req);
    UsVkMemorySelectionInput sel = { req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, VK_FALSE, NULL };
    uint32_t memIdx = usvkSelectMemoryTypeIndex(mp, &sel);
    if (memIdx == UINT32_MAX)
        return false;

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = memIdx
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(dev, out->image, out->memory, 0u) != VK_SUCCESS)
        return false;

    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }
    };
    return vkCreateImageView(dev, &vci, NULL, &out->view) == VK_SUCCESS;
}

static void destroy_img(VkDevice dev, TestImg *img)
{
    if (img->view) vkDestroyImageView(dev, img->view, NULL);
    if (img->image) vkDestroyImage(dev, img->image, NULL);
    if (img->memory) vkFreeMemory(dev, img->memory, NULL);
    memset(img, 0, sizeof(*img));
}

static uint16_t f32_to_f16(float x)
{
    uint32_t f = 0;
    memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = f & 0x7fffffu;
    if (exp <= 0)
        return (uint16_t)sign;
    if (exp >= 31)
        return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0u)
        f = sign;
    else if (exp == 31u)
        f = sign | 0x7f800000u | (mant << 13);
    else
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    float out = 0.0f;
    memcpy(&out, &f, 4);
    return out;
}

static void run_cpu_checks(void)
{
    /* 1. Verify MLFG schedule sizing across 4K and 8K tiers. */
    static const struct {
        uint32_t w;
        uint32_t h;
        bool use8k;
        uint64_t expectedScratch;
    } resCases[] = {
        { 1280u, 720u,  false, USVK_MLFG_SCRATCH_BYTES_4K },
        { 1920u, 1080u, false, USVK_MLFG_SCRATCH_BYTES_4K },
        { 2560u, 1440u, false, USVK_MLFG_SCRATCH_BYTES_4K },
        { 3840u, 2160u, false, USVK_MLFG_SCRATCH_BYTES_4K },
        { 5120u, 2880u, true,  USVK_MLFG_SCRATCH_BYTES_8K },
        { 7680u, 4320u, true,  USVK_MLFG_SCRATCH_BYTES_8K },
    };

    for (size_t c = 0; c < sizeof(resCases) / sizeof(resCases[0]); ++c) {
        UsVkMlfgSchedule sched;
        memset(&sched, 0, sizeof(sched));
        usvkMlfgComputeSchedule(resCases[c].w, resCases[c].h, resCases[c].use8k, &sched);
        CHECK(sched.scratchBufferSize == resCases[c].expectedScratch);
        CHECK(sched.tensorSizes[0][0] > 0u && sched.tensorSizes[0][1] > 0u);
        for (uint32_t t = 0u; t < USVK_MLFG_TENSOR_COUNT; ++t) {
            CHECK(sched.tensorSizes[t][0] > 0u);
            CHECK(sched.tensorSizes[t][1] > 0u);
        }
        for (uint32_t p = 0u; p < USVK_MLFG_PASS_COUNT; ++p) {
            CHECK(sched.passes[p].gy >= 1u);
            CHECK(sched.passes[p].gz >= 1u);
        }
    }

    /* 2. Verify FrameGen capability gating and zero FSR3 fallback under FSR4. */
    UsVkGpuCapabilities caps;
    UsVkInstalledAssets assets;
    memset(&caps, 0, sizeof(caps));
    memset(&assets, 0, sizeof(assets));

    const char *why = NULL;
    CHECK(!usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_FSR4, &why));
    CHECK(why != NULL && why[0] != '\0');
    CHECK(!usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_FSR3, &why));
    caps.supportsFsr3 = true;
    CHECK(usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_FSR3, NULL));
    CHECK(!usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_DLSS, NULL));
    CHECK(!usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_XESS, NULL));

    assets.hasFsr4MlfgAssets = true;
    CHECK(!usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_FSR4, &why));
    CHECK(why != NULL && strstr(why, "RDNA4") != NULL);

    caps.supportsFsr4Fp8 = true;
    caps.supportsFloat8 = true;
    caps.supportsInt64 = true;
    caps.supportsShaderImageInt64Atomics = true;
    caps.supportsSubgroupSizeControl = true;
    caps.supportsComputeFullSubgroups = true;
    caps.minSubgroupSize = 32u;
    caps.maxSubgroupSize = 32u;
    caps.supportsFsr4Mlfg = true;
    assets.hasFsr4MlfgAssets = false;
    CHECK(!usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_FSR4, &why));
    CHECK(why != NULL && strstr(why, "fsr4_mlfg_shaders") != NULL);

    assets.hasFsr4MlfgAssets = true;
    why = "stale";
    CHECK(usvkCheckFrameGenSupport(&caps, &assets, USVK_SCALER_FSR4, &why));
    CHECK(why != NULL && why[0] == '\0');

    /* 3. Verify catalog exposes FG + Min FPS under FSR4. */
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR4, USVK_OPTION_FRAME_GEN));
    CHECK(usvkScalerOptionVisible(USVK_SCALER_FSR4, USVK_OPTION_FRAME_GEN_MIN_FPS));
    CHECK(usvkFrameGenMaxMultiplier(USVK_FRAMEGEN_BACKEND_FSR4_ML) == 6u);

    /* 4. Auto follows the upscaler and falls back to FSR 3; a named choice does not. */
    UsVkFrameGenBackend backend = USVK_FRAMEGEN_BACKEND_COUNT;
    caps.supportsFsr3 = true;
    CHECK(usvkSelectFrameGenBackend(&caps, &assets, USVK_SCALER_FSR4, USVK_FRAMEGEN_CHOICE_AUTO, &backend, NULL));
    CHECK(backend == USVK_FRAMEGEN_BACKEND_FSR4_ML);
    CHECK(usvkSelectFrameGenBackend(&caps, &assets, USVK_SCALER_DLSS, USVK_FRAMEGEN_CHOICE_AUTO, &backend, NULL));
    CHECK(backend == USVK_FRAMEGEN_BACKEND_FSR3);
    CHECK(!usvkSelectFrameGenBackend(&caps, &assets, USVK_SCALER_FSR3, USVK_FRAMEGEN_CHOICE_DLSS, &backend, &why));
    caps.supportsDlssFrameGen = true;
    CHECK(!usvkSelectFrameGenBackend(&caps, &assets, USVK_SCALER_FSR3, USVK_FRAMEGEN_CHOICE_DLSS, &backend, &why));
    CHECK(strstr(why, "dlssg_models") != NULL);
    assets.hasDlssFrameGenAssets = true;
    CHECK(usvkSelectFrameGenBackend(&caps, &assets, USVK_SCALER_DLSS, USVK_FRAMEGEN_CHOICE_AUTO, &backend, NULL));
    CHECK(backend == USVK_FRAMEGEN_BACKEND_DLSS);
    CHECK(usvkFrameGenMaxMultiplier(backend) == 6u);
    caps.supportsXessFrameGen = true;
    CHECK(!usvkSelectFrameGenBackend(&caps, &assets, USVK_SCALER_FSR3, USVK_FRAMEGEN_CHOICE_XESS, &backend, &why));
    CHECK(strstr(why, "xefg_models") != NULL);
    assets.hasXessFrameGenAssets = true;
    CHECK(usvkSelectFrameGenBackend(&caps, &assets, USVK_SCALER_XESS, USVK_FRAMEGEN_CHOICE_AUTO, &backend, NULL));
    CHECK(backend == USVK_FRAMEGEN_BACKEND_XESS);
}

static void fill_bar_frame(
    uint16_t *colorPixels,
    float *depthPixels,
    uint16_t *mvPixels,
    uint32_t w,
    uint32_t h,
    int32_t barCenterX,
    float barHalfWidth,
    float mvDeltaX)
{
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t idx = (size_t)y * w + x;
            const bool inBar = fabsf((float)x - (float)barCenterX) <= barHalfWidth &&
                               y >= h / 4u && y <= (3u * h) / 4u;
            const float val = inBar ? 0.9f : 0.05f;
            colorPixels[idx * 4u + 0u] = f32_to_f16(val);
            colorPixels[idx * 4u + 1u] = f32_to_f16(inBar ? 0.85f : 0.06f);
            colorPixels[idx * 4u + 2u] = f32_to_f16(inBar ? 0.8f : 0.08f);
            colorPixels[idx * 4u + 3u] = f32_to_f16(1.0f);

            depthPixels[idx] = inBar ? 0.25f : 0.90f;

            mvPixels[idx * 2u + 0u] = f32_to_f16(inBar ? mvDeltaX : 0.0f);
            mvPixels[idx * 2u + 1u] = f32_to_f16(0.0f);
        }
    }
}

static UsVkFrameGenImage wrap_img(const TestImg *img, VkImageLayout layout)
{
    UsVkFrameGenImage out = {
        .image = img->image,
        .format = img->format,
        .width = img->width,
        .height = img->height,
        .layout = layout,
        .usage = img->usage
    };
    return out;
}

int main(void)
{
    run_cpu_checks();

    const char *exts[] = { VK_EXT_DEBUG_UTILS_EXTENSION_NAME };
    const char *layers[] = { "VK_LAYER_KHRONOS_validation" };
    uint32_t layerCount = 0u;
    VkLayerProperties availLayers[32];
    uint32_t availCount = 32u;
    bool hasVal = false;
    if (vkEnumerateInstanceLayerProperties(&availCount, availLayers) == VK_SUCCESS) {
        for (uint32_t i = 0u; i < availCount; ++i) {
            if (strcmp(availLayers[i].layerName, layers[0]) == 0)
                hasVal = true;
        }
    }
    if (hasVal)
        layerCount = 1u;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "usvk_mlfg_test",
        .applicationVersion = VK_MAKE_VERSION(2, 0, 0),
        .apiVersion = VK_API_VERSION_1_3
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledLayerCount = layerCount,
        .ppEnabledLayerNames = hasVal ? layers : NULL,
        .enabledExtensionCount = hasVal ? 1u : 0u,
        .ppEnabledExtensionNames = hasVal ? exts : NULL
    };

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS)
        return failures ? 1 : 77;

    VkDebugUtilsMessengerEXT dbg = VK_NULL_HANDLE;
    if (hasVal) {
        PFN_vkCreateDebugUtilsMessengerEXT pfnCreate = (PFN_vkCreateDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
        if (pfnCreate) {
            VkDebugUtilsMessengerCreateInfoEXT dci = {
                .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
                .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
                .pfnUserCallback = debug_cb
            };
            pfnCreate(instance, &dci, NULL, &dbg);
        }
    }

    uint32_t gpuCount = 0u;
    vkEnumeratePhysicalDevices(instance, &gpuCount, NULL);
    if (!gpuCount) {
        if (dbg) {
            PFN_vkDestroyDebugUtilsMessengerEXT pfnDestroy = (PFN_vkDestroyDebugUtilsMessengerEXT)
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
            if (pfnDestroy) pfnDestroy(instance, dbg, NULL);
        }
        vkDestroyInstance(instance, NULL);
        return failures ? 1 : 77;
    }

    VkPhysicalDevice *gpus = (VkPhysicalDevice *)calloc(gpuCount, sizeof(*gpus));
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus);

    /* Prefer RDNA4 MLFG-capable GPU if present, or honor USVK_TEST_GPU_SUBSTR. */
    uint32_t chosenIdx = UINT32_MAX;
    const char *envGpu = getenv("USVK_TEST_GPU_SUBSTR");
    if (envGpu && envGpu[0]) {
        for (uint32_t i = 0u; i < gpuCount; ++i) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(gpus[i], &props);
            if (strstr(props.deviceName, envGpu)) {
                chosenIdx = i;
                break;
            }
        }
    } else {
        for (uint32_t i = 0u; i < gpuCount; ++i) {
            UsVkGpuCapabilities c;
            if (usvkQueryDeviceCapabilitiesVia(testInstanceProcAddr(), instance, gpus[i], &c) && c.supportsFsr4Mlfg) {
                chosenIdx = i;
                break;
            }
        }
        if (chosenIdx == UINT32_MAX)
            chosenIdx = 0u;
    }

    if (chosenIdx >= gpuCount) {
        free(gpus);
        vkDestroyInstance(instance, NULL);
        return failures ? 1 : 77;
    }
    VkPhysicalDevice phys = gpus[chosenIdx];
    free(gpus);

    const char *assetEnv = getenv("USVK_TEST_ASSET_DIR");
    if (!assetEnv || !assetEnv[0])
        assetEnv = USVK_MLFG_TEST_ASSET_DIR;

    UsVkAssetLoader loader;
    UsVkInstalledAssets assets;
    usvkAssetLoaderInitDirectory(&loader, assetEnv);
    usvkProbeInstalledAssets(&loader, &assets);

    UsVkGpuCapabilities hwCaps;
    CHECK(usvkQueryDeviceCapabilitiesVia(testInstanceProcAddr(), instance, phys, &hwCaps));
    const char *mlfgWhy = NULL;
    if (!usvkCheckFrameGenSupport(&hwCaps, &assets, USVK_SCALER_FSR4, &mlfgWhy)) {
        printf("Skipping live FSR4 MLFG GPU test on %s: %s\n",
               hwCaps.deviceName, mlfgWhy ? mlfgWhy : "unavailable");
        if (dbg) {
            PFN_vkDestroyDebugUtilsMessengerEXT pfnDestroy = (PFN_vkDestroyDebugUtilsMessengerEXT)
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
            if (pfnDestroy) pfnDestroy(instance, dbg, NULL);
        }
        vkDestroyInstance(instance, NULL);
        return failures ? 1 : 77;
    }

    uint32_t qCount = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, NULL);
    VkQueueFamilyProperties *qProps = (VkQueueFamilyProperties *)calloc(qCount, sizeof(*qProps));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qProps);
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0u; i < qCount; ++i) {
        if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            family = i;
            break;
        }
    }
    free(qProps);
    if (family == UINT32_MAX) {
        vkDestroyInstance(instance, NULL);
        return failures ? 1 : 77;
    }

    UsVkRequiredDeviceFeatures req;
    CHECK(usvkQueryRequiredDeviceFeaturesVia(testInstanceProcAddr(), instance, phys, &req));
    void **tail = &req.vk11.pNext;
    *tail = &req.vk12; tail = &req.vk12.pNext;
    *tail = &req.vk13; tail = &req.vk13.pNext;
    if (req.hasComputeDerivatives)     { *tail = &req.computeDerivatives;     tail = &req.computeDerivatives.pNext; }
    if (req.hasCooperativeMatrix)      { *tail = &req.cooperativeMatrix;      tail = &req.cooperativeMatrix.pNext; }
    if (req.hasShaderFloat8)           { *tail = &req.shaderFloat8;           tail = &req.shaderFloat8.pNext; }
    if (req.hasCooperativeMatrix2)     { *tail = &req.cooperativeMatrix2;     tail = &req.cooperativeMatrix2.pNext; }
    if (req.hasShaderImageAtomicInt64) { *tail = &req.shaderImageAtomicInt64; tail = &req.shaderImageAtomicInt64.pNext; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family,
        .queueCount = 1u,
        .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &req.vk11,
        .queueCreateInfoCount = 1u,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = req.extensionCount,
        .ppEnabledExtensionNames = req.extensionNames,
        .pEnabledFeatures = &req.core10
    };

    VkDevice dev = VK_NULL_HANDLE;
    CHECK(vkCreateDevice(phys, &dci, NULL, &dev) == VK_SUCCESS);
    CHECK(testUseVulkan(instance, dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, family, 0u, &queue);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family
    };
    CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool) == VK_SUCCESS);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    const uint32_t W = 640u, H = 360u;
    const size_t pxCount = (size_t)W * H;
    TestImg color, depth, mv, output;
    CHECK(make_img(dev, &mp, W, H, VK_FORMAT_R16G16B16A16_SFLOAT,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &color));
    CHECK(make_img(dev, &mp, W, H, VK_FORMAT_R32_SFLOAT,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &depth));
    CHECK(make_img(dev, &mp, W, H, VK_FORMAT_R16G16_SFLOAT,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &mv));
    CHECK(make_img(dev, &mp, W, H, VK_FORMAT_R16G16B16A16_SFLOAT,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &output));

    /* Staging buffer holds color (4x fp16) + depth (fp32) + mv (2x fp16) + readback output (4x fp16). */
    const VkDeviceSize colorBytes = (VkDeviceSize)pxCount * 8u;
    const VkDeviceSize depthBytes = (VkDeviceSize)pxCount * 4u;
    const VkDeviceSize mvBytes    = (VkDeviceSize)pxCount * 4u;
    const VkDeviceSize outBytes   = colorBytes;
    const VkDeviceSize offColor = 0u;
    const VkDeviceSize offDepth = offColor + colorBytes;
    const VkDeviceSize offMv    = offDepth + depthBytes;
    const VkDeviceSize offOut   = offMv + mvBytes;
    const VkDeviceSize totalStage = offOut + outBytes;

    VkBuffer stageBuf = VK_NULL_HANDLE;
    VkDeviceMemory stageMem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = totalStage,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    };
    CHECK(vkCreateBuffer(dev, &bci, NULL, &stageBuf) == VK_SUCCESS);
    VkMemoryRequirements breq;
    vkGetBufferMemoryRequirements(dev, stageBuf, &breq);
    UsVkMemorySelectionInput sSel = {
        breq.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0u, VK_FALSE, NULL
    };
    uint32_t sIdx = usvkSelectMemoryTypeIndex(&mp, &sSel);
    CHECK(sIdx != UINT32_MAX);
    VkMemoryAllocateInfo sai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = breq.size,
        .memoryTypeIndex = sIdx
    };
    CHECK(vkAllocateMemory(dev, &sai, NULL, &stageMem) == VK_SUCCESS);
    CHECK(vkBindBufferMemory(dev, stageBuf, stageMem, 0u) == VK_SUCCESS);

    void *mapped = NULL;
    CHECK(vkMapMemory(dev, stageMem, 0u, totalStage, 0u, &mapped) == VK_SUCCESS);

    UsVkFrameGenCreateInfo fgCi;
    memset(&fgCi, 0, sizeof(fgCi));
    fgCi.instance = instance;
    fgCi.getInstanceProcAddr = testInstanceProcAddr();
    fgCi.getDeviceProcAddr = testDeviceProcAddr(instance);
    fgCi.physicalDevice = phys;
    fgCi.device = dev;
    fgCi.maxRenderWidth = W;
    fgCi.maxRenderHeight = H;
    fgCi.displayWidth = W;
    fgCi.displayHeight = H;
    fgCi.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    fgCi.flags = 0u;
    fgCi.backend = USVK_FRAMEGEN_BACKEND_FSR4_ML;
    fgCi.assetLoader = &loader;

    UsVkFrameGenContext *fgCtx = NULL;
    UsVkResult fgRes = usvkFrameGenCreate(&fgCi, &fgCtx);
    if (fgRes != USVK_OK)
        fprintf(stderr, "usvkFrameGenCreate failed: %s (%d)\n", usvkResultToString(fgRes), (int)fgRes);
    CHECK(fgRes == USVK_OK && fgCtx != NULL);

    if (fgCtx) {
        uint64_t totalMem = 0u, aliasMem = 0u;
        CHECK(usvkFrameGenGetMemoryUsage(fgCtx, &totalMem, &aliasMem) == USVK_OK);
        CHECK(aliasMem == USVK_MLFG_SCRATCH_BYTES_4K);
        printf("FSR4 MLFG context created on %s (mem=%.2f MiB, aliasable=%.2f MiB)\n",
               hwCaps.deviceName,
               (double)totalMem / (1024.0 * 1024.0),
               (double)aliasMem / (1024.0 * 1024.0));

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1u
        };
        CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd) == VK_SUCCESS);

        static const int32_t barCenters[2] = { 160, 224 };
        static const float mvX[2] = { 0.0f, -64.0f };
        uint16_t *frameInputs[2] = { NULL, NULL };
        frameInputs[0] = (uint16_t *)malloc(colorBytes);
        frameInputs[1] = (uint16_t *)malloc(colorBytes);

        for (uint32_t f = 0u; f < 2u; ++f) {
            uint16_t *cPtr = (uint16_t *)((uint8_t *)mapped + offColor);
            float    *dPtr = (float *)   ((uint8_t *)mapped + offDepth);
            uint16_t *mPtr = (uint16_t *)((uint8_t *)mapped + offMv);
            fill_bar_frame(cPtr, dPtr, mPtr, W, H, barCenters[f], 14.0f, mvX[f]);
            memcpy(frameInputs[f], cPtr, colorBytes);

            vkResetCommandBuffer(cmd, 0u);
            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            vkBeginCommandBuffer(cmd, &bi);

            const VkImage imgs[4] = { color.image, depth.image, mv.image, output.image };
            VkImageMemoryBarrier toDst[4];
            memset(toDst, 0, sizeof(toDst));
            for (int i = 0; i < 4; ++i) {
                toDst[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                toDst[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                toDst[i].oldLayout = (f == 0u) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
                toDst[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                toDst[i].image = imgs[i];
                toDst[i].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0u, 0u, NULL, 0u, NULL, 4u, toDst);

            VkBufferImageCopy copyC = { .bufferOffset = offColor, .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, .imageExtent = { W, H, 1u } };
            VkBufferImageCopy copyD = { .bufferOffset = offDepth, .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, .imageExtent = { W, H, 1u } };
            VkBufferImageCopy copyM = { .bufferOffset = offMv,    .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, .imageExtent = { W, H, 1u } };
            vkCmdCopyBufferToImage(cmd, stageBuf, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copyC);
            vkCmdCopyBufferToImage(cmd, stageBuf, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copyD);
            vkCmdCopyBufferToImage(cmd, stageBuf, mv.image,    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copyM);

            VkClearColorValue zeroClear = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } };
            VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            vkCmdClearColorImage(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1u, &rng);

            for (int i = 0; i < 4; ++i) {
                toDst[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                toDst[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                toDst[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                toDst[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0u, 0u, NULL, 0u, NULL, 4u, toDst);

            UsVkFrameGenPrepareDesc prep;
            memset(&prep, 0, sizeof(prep));
            prep.commandBuffer = cmd;
            prep.frameIndex = (uint64_t)(f + 1u);
            prep.color = wrap_img(&color, VK_IMAGE_LAYOUT_GENERAL);
            prep.depth = wrap_img(&depth, VK_IMAGE_LAYOUT_GENERAL);
            prep.motionVectors = wrap_img(&mv, VK_IMAGE_LAYOUT_GENERAL);
            prep.renderWidth = W;
            prep.renderHeight = H;
            prep.motionVectorScaleX = 1.0f;
            prep.motionVectorScaleY = 1.0f;
            prep.frameTimeMilliseconds = 16.667f;
            prep.minLuminance = 0.0f;
            prep.maxLuminance = 1.0f;
            prep.transferFunction = USVK_FRAMEGEN_TRANSFER_SRGB;
            prep.cameraNear = 0.1f;
            prep.cameraFar = 100.0f;
            prep.viewSpaceToMeters = 1.0f;
            prep.cameraVerticalFovRadians = 1.0471975f;
            prep.cameraUp[1] = 1.0f;
            prep.cameraRight[0] = 1.0f;
            prep.cameraForward[2] = 1.0f;
            prep.reset = (f == 0u);
            CHECK(usvkFrameGenPrepare(fgCtx, &prep) == USVK_OK);

            UsVkFrameGenDispatchDesc disp;
            memset(&disp, 0, sizeof(disp));
            disp.commandBuffer = cmd;
            disp.frameIndex = prep.frameIndex;
            disp.color = prep.color;
            disp.output = wrap_img(&output, VK_IMAGE_LAYOUT_GENERAL);
            disp.displayWidth = W;
            disp.displayHeight = H;
            disp.interpolationWidth = W;
            disp.interpolationHeight = H;
            disp.frameTimeMilliseconds = prep.frameTimeMilliseconds;
            disp.cameraNear = prep.cameraNear;
            disp.cameraFar = prep.cameraFar;
            disp.viewSpaceToMeters = prep.viewSpaceToMeters;
            disp.cameraVerticalFovRadians = prep.cameraVerticalFovRadians;
            disp.minLuminance = prep.minLuminance;
            disp.maxLuminance = prep.maxLuminance;
            disp.transferFunction = prep.transferFunction;
            disp.reset = prep.reset;
            CHECK(usvkFrameGenDispatch(fgCtx, &disp) == USVK_OK);

            if (f == 1u) {
                VkImageMemoryBarrier toSrc = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .image = output.image,
                    .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u }
                };
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0u, 0u, NULL, 0u, NULL, 1u, &toSrc);
                VkBufferImageCopy readOut = {
                    .bufferOffset = offOut,
                    .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
                    .imageExtent = { W, H, 1u }
                };
                vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stageBuf, 1u, &readOut);
            }

            vkEndCommandBuffer(cmd);
            VkSubmitInfo si = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1u,
                .pCommandBuffers = &cmd
            };
            CHECK(vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS);
            CHECK(vkQueueWaitIdle(queue) == VK_SUCCESS);
        }

        const uint16_t *outPx = (const uint16_t *)((const uint8_t *)mapped + offOut);
        uint32_t nonFinite = 0u;
        float maxLum = 0.0f;
        double sumL1Diff0 = 0.0, sumL1Diff1 = 0.0;
        double weightSum = 0.0, centroidX = 0.0;

        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) {
                const size_t idx = ((size_t)y * W + x) * 4u;
                const float r = f16_to_f32(outPx[idx + 0u]);
                const float g = f16_to_f32(outPx[idx + 1u]);
                const float b = f16_to_f32(outPx[idx + 2u]);
                if (!isfinite(r) || !isfinite(g) || !isfinite(b)) {
                    ++nonFinite;
                    continue;
                }
                const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                if (lum > maxLum)
                    maxLum = lum;

                const float r0 = f16_to_f32(frameInputs[0][idx + 0u]);
                const float g0 = f16_to_f32(frameInputs[0][idx + 1u]);
                const float b0 = f16_to_f32(frameInputs[0][idx + 2u]);
                const float r1 = f16_to_f32(frameInputs[1][idx + 0u]);
                const float g1 = f16_to_f32(frameInputs[1][idx + 1u]);
                const float b1 = f16_to_f32(frameInputs[1][idx + 2u]);

                sumL1Diff0 += fabs((double)r - r0) + fabs((double)g - g0) + fabs((double)b - b0);
                sumL1Diff1 += fabs((double)r - r1) + fabs((double)g - g1) + fabs((double)b - b1);

                if (y >= H / 4u && y <= (3u * H) / 4u && lum > 0.25f) {
                    const double w = (double)(lum - 0.1f);
                    weightSum += w;
                    centroidX += w * (double)x;
                }
            }
        }

        const double meanDiff0 = sumL1Diff0 / (double)pxCount;
        const double meanDiff1 = sumL1Diff1 / (double)pxCount;
        const double cx = (weightSum > 0.0) ? (centroidX / weightSum) : 0.0;
        printf("MLFG interpolated result: nonFinite=%u maxLum=%.4f diffFromF0=%.5f diffFromF1=%.5f centroidX=%.2f (expected ~192) valErr=%d\n",
               nonFinite, maxLum, meanDiff0, meanDiff1, cx, g_val_errors);

        CHECK(g_val_errors == 0);
        CHECK(nonFinite == 0u);
        CHECK(maxLum > 0.25f);
        CHECK(meanDiff0 > 0.001);
        CHECK(meanDiff1 > 0.001);
        CHECK(cx > (double)barCenters[0] + 5.0 && cx < (double)barCenters[1] - 5.0);

        free(frameInputs[0]);
        free(frameInputs[1]);
        usvkFrameGenDestroy(fgCtx);
    }

    vkUnmapMemory(dev, stageMem);
    vkDestroyBuffer(dev, stageBuf, NULL);
    vkFreeMemory(dev, stageMem, NULL);
    destroy_img(dev, &color);
    destroy_img(dev, &depth);
    destroy_img(dev, &mv);
    destroy_img(dev, &output);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    if (dbg) {
        PFN_vkDestroyDebugUtilsMessengerEXT pfnDestroy = (PFN_vkDestroyDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
        if (pfnDestroy) pfnDestroy(instance, dbg, NULL);
    }
    vkDestroyInstance(instance, NULL);

    return failures ? 1 : 0;
}
