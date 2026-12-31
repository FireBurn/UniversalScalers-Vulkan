// SPDX-License-Identifier: MIT
// Contract and live-GPU smoke test for UniversalScalers-Vulkan Card-Agnostic DLSS 5 NR.

#include "usvk_test_loader.h"
#include "usvk_neural_render.h"
#include "usvk_catalog.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef USVK_DLSS_NR_TEST_MODEL_DIR
#define USVK_DLSS_NR_TEST_MODEL_DIR ""
#endif

namespace {

std::atomic<int> gValidationErrors{0};
std::atomic<int> gExtFp8CoopMatWarnings{0};

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *)
{
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        const char *msg = data && data->pMessage ? data->pMessage : "(null)";
        // RADV GFX1201 only advertises FP8 AType/BType (FLOAT32 accumulator), while the upstream
        // dlssnr FP8 CoopMat shader declares FLOAT8_E4M3_EXT MatrixAccumulator at pipeline creation.
        if (std::strstr(msg, "vkCreateComputePipelines()") != nullptr &&
            std::strstr(msg, "VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT") != nullptr &&
            std::strstr(msg, "use: MatrixAccumulator") != nullptr) {
            gExtFp8CoopMatWarnings.fetch_add(1);
            return VK_FALSE;
        }
        gValidationErrors.fetch_add(1);
        std::fprintf(stderr, "[VK VALIDATION ERROR] %s\n", msg);
    }
    return VK_FALSE;
}

uint16_t floatToHalf(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, 4);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = f & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float halfToFloat(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3ffu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

float linearToSrgb(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

void writePpm(const char *path, uint32_t w, uint32_t h, const std::vector<float> &rgbaLinear) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return;
    f << "P6\n" << w << " " << h << "\n255\n";
    for (uint32_t i = 0; i < w * h; ++i) {
        uint8_t rgb[3] = {
            static_cast<uint8_t>(std::lround(linearToSrgb(rgbaLinear[i * 4 + 0]) * 255.0f)),
            static_cast<uint8_t>(std::lround(linearToSrgb(rgbaLinear[i * 4 + 1]) * 255.0f)),
            static_cast<uint8_t>(std::lround(linearToSrgb(rgbaLinear[i * 4 + 2]) * 255.0f)),
        };
        f.write(reinterpret_cast<const char *>(rgb), 3);
    }
}

bool checkContracts() {
    if (std::string(usvkNrGetTierName(USVK_NR_TIER_WAVE32_SW)).empty()) {
        std::fprintf(stderr, "Tier name empty\n");
        return false;
    }
    UsVkNrCapabilities caps{};
    if (usvkNrQueryCapabilities(VK_NULL_HANDLE, VK_NULL_HANDLE, &caps) == USVK_OK) {
        std::fprintf(stderr, "Expected error on null physical device\n");
        return false;
    }
    UsVkNrContext *ctx = reinterpret_cast<UsVkNrContext *>(0x1);
    char err[128] = {};
    if (usvkNrCreate(nullptr, &ctx, err, sizeof(err)) == USVK_OK || ctx != nullptr) {
        std::fprintf(stderr, "Expected error on null createInfo\n");
        return false;
    }
    if (usvkNrGetActiveTier(nullptr) != USVK_NR_TIER_AUTO) {
        std::fprintf(stderr, "Expected UNAVAILABLE on null context\n");
        return false;
    }
    uint32_t mw = 99u, mh = 99u;
    usvkNrGetModelExtent(nullptr, &mw, &mh);
    if (mw != 0u || mh != 0u || usvkNrGetLastGpuMs(nullptr) != 0.0f) {
        std::fprintf(stderr, "Null getters did not zero-init\n");
        return false;
    }
    usvkNrDestroy(nullptr);
    std::printf("Contract checks passed.\n");
    return true;
}

std::string findModelDir() {
    std::vector<std::string> candidates;
    if (const char *env = std::getenv("USVK_DLSS_NR_TEST_MODEL_DIR")) {
        if (*env) candidates.emplace_back(env);
    }
    if (std::strlen(USVK_DLSS_NR_TEST_MODEL_DIR) > 0) {
        candidates.emplace_back(USVK_DLSS_NR_TEST_MODEL_DIR);
    }
    std::error_code ec;
    for (const auto &c : candidates) {
        const std::filesystem::path p(c);
        if (std::filesystem::is_regular_file(p / "CC_SILVER_AARDWOLD.bin", ec) ||
            std::filesystem::is_regular_file(p / "CC_SMALL_FP8.bin", ec)) {
            return p.string();
        }
    }
    return {};
}

struct TestImage {
    VkImage image{};
    VkDeviceMemory mem{};
    VkImageView view{};
};

bool makeImage(VkDevice dev, const VkPhysicalDeviceMemoryProperties &mp,
               uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, TestImage &out) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(dev, &ci, nullptr, &out.image) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev, out.image, &req);
    UsVkMemorySelectionInput memSel{
        req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, VK_FALSE, nullptr};
    const uint32_t idx = usvkSelectMemoryTypeIndex(&mp, &memSel);
    if (idx == UINT32_MAX) return false;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = idx;
    if (vkAllocateMemory(dev, &ai, nullptr, &out.mem) != VK_SUCCESS) return false;
    if (vkBindImageMemory(dev, out.image, out.mem, 0) != VK_SUCCESS) return false;

    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vkCreateImageView(dev, &vi, nullptr, &out.view) == VK_SUCCESS;
}

} // namespace

int main() {
    if (!checkContracts()) {
        return 1;
    }

    const std::string modelDir = findModelDir();
    if (modelDir.empty()) {
        std::printf("dlss_nr_test: skipping live GPU test (no CC_SILVER_AARDWOLD.bin / CC_SMALL_FP8.bin found)\n");
        return 77;
    }

    // Check validation & debug_utils availability
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> layers(layerCount);
    if (layerCount) vkEnumerateInstanceLayerProperties(&layerCount, layers.data());
    bool hasValidation = false;
    for (const auto &l : layers) {
        if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) hasValidation = true;
    }
    uint32_t iextCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &iextCount, nullptr);
    std::vector<VkExtensionProperties> iexts(iextCount);
    if (iextCount) vkEnumerateInstanceExtensionProperties(nullptr, &iextCount, iexts.data());
    bool hasDebugUtils = false;
    for (const auto &e : iexts) {
        if (std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) hasDebugUtils = true;
    }

    std::vector<const char *> enabledLayers;
    std::vector<const char *> enabledIExts;
    if (hasValidation) enabledLayers.push_back("VK_LAYER_KHRONOS_validation");
    if (hasValidation && hasDebugUtils) enabledIExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "dlss_nr_test";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
    ici.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();
    ici.enabledExtensionCount = static_cast<uint32_t>(enabledIExts.size());
    ici.ppEnabledExtensionNames = enabledIExts.empty() ? nullptr : enabledIExts.data();

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::printf("dlss_nr_test: skipping live GPU test (vkCreateInstance failed)\n");
        return 77;
    }

    VkDebugUtilsMessengerEXT dbg = VK_NULL_HANDLE;
    if (hasValidation && hasDebugUtils) {
        auto createDbg = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        if (createDbg) {
            VkDebugUtilsMessengerCreateInfoEXT dci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            dci.pfnUserCallback = debugCallback;
            createDbg(instance, &dci, nullptr, &dbg);
        }
    }

    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    if (gpuCount) vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());

    VkPhysicalDevice chosenGpu = VK_NULL_HANDLE;
    uint32_t chosenQ = 0;
    UsVkNrCapabilities chosenCaps{};
    VkPhysicalDeviceProperties chosenProps{};

    // Optional: the tier's catalog key and a part of the device name.
    const char *wantTier = std::getenv("USVK_DLSS_NR_TEST_TIER");
    const char *wantDevice = std::getenv("USVK_DLSS_NR_TEST_DEVICE");

    for (VkPhysicalDevice pd : gpus) {
        if (wantDevice) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(pd, &props);
            if (!std::strstr(props.deviceName, wantDevice)) continue;
        }
        UsVkNrCapabilities caps{};
        if (usvkNrQueryCapabilitiesVia(testInstanceProcAddr(), instance, pd, &caps) != USVK_OK) continue;
        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qps.data());
        for (uint32_t q = 0; q < qCount; ++q) {
            if (qps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(pd, &props);
                // Prefer discrete GPU over iGPU when multiple exist
                if (!chosenGpu || (chosenProps.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                                   props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
                    chosenGpu = pd;
                    chosenQ = q;
                    chosenCaps = caps;
                    chosenProps = props;
                }
                break;
            }
        }
    }

    if (!chosenGpu) {
        std::printf("dlss_nr_test: skipping live GPU test (no capable Wave32/CoopMat GPU found)\n");
        if (dbg) {
            auto destroyDbg = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroyDbg) destroyDbg(instance, dbg, nullptr);
        }
        vkDestroyInstance(instance, nullptr);
        return 77;
    }

    std::printf("Testing DLSS 5 NR on '%s' (tier=%s, validation=%s)\n",
                chosenProps.deviceName,
                usvkNrGetTierName(chosenCaps.recommendedTier),
                hasValidation ? "ON" : "OFF");

    // Check optional extensions present on chosenGpu
    uint32_t dextCount = 0;
    vkEnumerateDeviceExtensionProperties(chosenGpu, nullptr, &dextCount, nullptr);
    std::vector<VkExtensionProperties> dexts(dextCount);
    if (dextCount) vkEnumerateDeviceExtensionProperties(chosenGpu, nullptr, &dextCount, dexts.data());
    auto hasDext = [&](const char *name) {
        for (const auto &e : dexts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    std::vector<const char *> devExts;
    devExts.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
    const bool useCoopMat = chosenCaps.supportsCoopMatFp16 || chosenCaps.supportsCoopMatFp8 ||
        chosenCaps.supportsCoopMatRows64;
    if (useCoopMat && hasDext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
        devExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
    if (chosenCaps.supportsCoopMatFp8 && hasDext(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME))
        devExts.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
    const bool hasCoopMat2 = hasDext(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
    if (hasCoopMat2)
        devExts.push_back(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
#endif

    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR qwml{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    q12.pNext = &qwml;
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV qcm2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
    if (hasCoopMat2)
        qwml.pNext = &qcm2;
#endif
    VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    qf.pNext = &q12;
    vkGetPhysicalDeviceFeatures2(chosenGpu, &qf);
    const bool useBda = (q12.bufferDeviceAddress == VK_TRUE);

    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wml{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    wml.workgroupMemoryExplicitLayout = qwml.workgroupMemoryExplicitLayout;
    wml.workgroupMemoryExplicitLayout8BitAccess = qwml.workgroupMemoryExplicitLayout8BitAccess;
    wml.workgroupMemoryExplicitLayout16BitAccess = qwml.workgroupMemoryExplicitLayout16BitAccess;
    wml.workgroupMemoryExplicitLayoutScalarBlockLayout = qwml.workgroupMemoryExplicitLayoutScalarBlockLayout;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    coop.cooperativeMatrix = useCoopMat ? VK_TRUE : VK_FALSE;

#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
    VkPhysicalDeviceShaderFloat8FeaturesEXT fp8{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
    fp8.shaderFloat8 = chosenCaps.supportsCoopMatFp8 ? VK_TRUE : VK_FALSE;
    fp8.shaderFloat8CooperativeMatrix = chosenCaps.supportsCoopMatFp8 ? VK_TRUE : VK_FALSE;
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
    cm2.cooperativeMatrixConversions = (hasCoopMat2 && qcm2.cooperativeMatrixConversions) ? VK_TRUE : VK_FALSE;
#endif

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.shaderFloat16 = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.shaderSubgroupExtendedTypes = VK_TRUE;
    f12.vulkanMemoryModel = VK_TRUE;
    f12.vulkanMemoryModelDeviceScope = q12.vulkanMemoryModelDeviceScope;
    f12.bufferDeviceAddress = useBda ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.subgroupSizeControl = VK_TRUE;
    f13.synchronization2 = VK_TRUE;

    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.features.shaderInt16 = VK_TRUE;
    f2.features.shaderStorageImageWriteWithoutFormat = qf.features.shaderStorageImageWriteWithoutFormat;
    f2.pNext = &wml;
    wml.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    if (useCoopMat) {
        f13.pNext = &coop;
        void **coopTail = &coop.pNext;
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
        if (chosenCaps.supportsCoopMatFp8) {
            *coopTail = &fp8;
            coopTail = &fp8.pNext;
        }
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
        if (hasCoopMat2) {
            *coopTail = &cm2;
            coopTail = &cm2.pNext;
        }
#endif
        (void)coopTail;
    }

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = chosenQ;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPrio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
    dci.ppEnabledExtensionNames = devExts.data();

    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(chosenGpu, &dci, nullptr, &device) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateDevice failed\n");
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, chosenQ, 0, &queue);

    // Optional: WIDTHxHEIGHT, frames per case, model scale, shader directory and a file for the raw result.
    uint32_t W = 256u, H = 144u;
    if (const char *size = std::getenv("USVK_DLSS_NR_TEST_SIZE"))
        std::sscanf(size, "%ux%u", &W, &H);
    const char *framesText = std::getenv("USVK_DLSS_NR_TEST_FRAMES");
    const int frames = std::max(framesText ? std::atoi(framesText) : 2, 2);
    const char *scaleText = std::getenv("USVK_DLSS_NR_TEST_SCALE");
    const char *dumpPath = std::getenv("USVK_DLSS_NR_TEST_DUMP");

    UsVkNrCreateInfo nrCi{};
    nrCi.instance = instance;
    nrCi.getInstanceProcAddr = testInstanceProcAddr();
    nrCi.getDeviceProcAddr = testDeviceProcAddr(instance);
    nrCi.physicalDevice = chosenGpu;
    nrCi.device = device;
    nrCi.queue = queue;
    nrCi.queueFamilyIndex = chosenQ;
    nrCi.displayWidth = W;
    nrCi.displayHeight = H;
    nrCi.modelScale = scaleText ? float(std::atof(scaleText)) : 0.5f;
    nrCi.modelDir = modelDir.c_str();
    nrCi.shaderDir = std::getenv("USVK_DLSS_NR_TEST_SHADER_DIR"); // null: the build's own
    const char *wantModel = std::getenv("USVK_DLSS_NR_TEST_MODEL"); // auto or small_fp8
    nrCi.model = usvkNrGetModeByKey(wantModel ? wantModel : "auto");
    nrCi.preferredTier = wantTier
        ? static_cast<UsVkNrTier>(usvkNrOptionKeyToValue(USVK_NR_OPTION_TIER, wantTier))
        : USVK_NR_TIER_AUTO;
    nrCi.enableTemporal = true;
    nrCi.enableBufferDeviceAddress = useBda;

    UsVkNrContext *nrCtx = nullptr;
    char errBuf[512] = {};
    UsVkResult cr = usvkNrCreate(&nrCi, &nrCtx, errBuf, sizeof(errBuf));
    if (cr != USVK_OK || !nrCtx) {
        std::fprintf(stderr, "usvkNrCreate failed (%d): %s\n", cr, errBuf);
        vkDestroyDevice(device, nullptr);
        if (dbg) {
            auto destroyDbg = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroyDbg) destroyDbg(instance, dbg, nullptr);
        }
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    uint32_t mw = 0, mh = 0;
    usvkNrGetModelExtent(nrCtx, &mw, &mh);
    std::printf("DLSS 5 NR initialized: activeTier=%s modelExtent=%ux%u\n",
                usvkNrGetTierName(usvkNrGetActiveTier(nrCtx)), mw, mh);

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(chosenGpu, &mp);

    // Create staging buffer for upload + readback
    const VkDeviceSize stageBytes = static_cast<VkDeviceSize>(W) * H * 8u;
    VkBuffer stageBuf{};
    VkDeviceMemory stageMem{};
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = stageBytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(device, &bci, nullptr, &stageBuf);
        VkMemoryRequirements breq{};
        vkGetBufferMemoryRequirements(device, stageBuf, &breq);
        UsVkMemorySelectionInput sSel{
            breq.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0u, VK_FALSE, nullptr};
        uint32_t sIdx = usvkSelectMemoryTypeIndex(&mp, &sSel);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = breq.size;
        mai.memoryTypeIndex = sIdx;
        vkAllocateMemory(device, &mai, nullptr, &stageMem);
        vkBindBufferMemory(device, stageBuf, stageMem, 0);
    }

    std::vector<float> srcLinear(W * H * 4u);
    {
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const float u = static_cast<float>(x) / static_cast<float>(W - 1u);
                const float v = static_cast<float>(y) / static_cast<float>(H - 1u);
                const bool chk = (((x / 16u) + (y / 16u)) & 1u) != 0u;
                float r = 0.08f + 0.45f * u + (chk ? 0.12f : 0.0f);
                float g = 0.10f + 0.35f * v + (chk ? 0.10f : 0.0f);
                float b = 0.14f + 0.30f * (1.0f - u);
                if (std::hypot(float(x) - 128.0f, float(y) - 72.0f) < 34.0f) {
                    r = 0.72f; g = 0.42f; b = 0.22f;
                }
                const size_t idx = (y * W + x) * 4u;
                srcLinear[idx + 0] = r; srcLinear[idx + 1] = g; srcLinear[idx + 2] = b; srcLinear[idx + 3] = 1.0f;
            }
        }
    }
    writePpm("/tmp/dlss_nr_test_in.ppm", W, H, srcLinear);

    VkCommandPool cmdPool{};
    VkCommandBuffer cmd{};
    {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = chosenQ;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(device, &cpci, nullptr, &cmdPool);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &cbai, &cmd);
    }

    struct Case {
        const char *name;
        uint32_t allocW, allocH;
        float white;
    };
    // The frame filling its allocation, the frame in the top-left of a larger
    // one, and an HDR frame whose white is not 1.0. The network sees the same
    // picture each time, so the results must match.
    const Case cases[3] = {
        {"full", W, H, 1.0f},
        {"subrect", W * 3u / 2u, H * 3u / 2u, 1.0f},
        {"hdr", W, H, 10.0f},
    };
    bool ok = true;
    std::vector<float> reference;
    for (const Case &tc : cases) {
        TestImage imgIn{}, imgOut{};
        const VkFormat fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!makeImage(device, mp, tc.allocW, tc.allocH, fmt, usage, imgIn) ||
            !makeImage(device, mp, tc.allocW, tc.allocH, fmt, usage, imgOut)) {
            std::fprintf(stderr, "Failed to allocate test images\n");
            return 1;
        }
        std::vector<float> src(srcLinear);
        for (uint32_t i = 0; i < W * H * 4u; ++i)
            if (i % 4u != 3u) src[i] *= tc.white;
        void *mapped = nullptr;
        vkMapMemory(device, stageMem, 0, stageBytes, 0, &mapped);
        for (uint32_t i = 0; i < W * H * 4u; ++i)
            static_cast<uint16_t *>(mapped)[i] = floatToHalf(src[i]);
        vkUnmapMemory(device, stageMem);

        // Run 2 frames (frame 0 reset=true, frame 1 reset=false)
        for (int frameIdx = 0; frameIdx < frames; ++frameIdx) {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);

            if (frameIdx == 0) {
                VkImageMemoryBarrier initBarriers[2]{};
                for (int k = 0; k < 2; ++k) {
                    initBarriers[k].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    initBarriers[k].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    initBarriers[k].newLayout = (k == 0) ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
                    initBarriers[k].srcAccessMask = 0;
                    initBarriers[k].dstAccessMask = (k == 0) ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_MEMORY_WRITE_BIT;
                    initBarriers[k].image = (k == 0) ? imgIn.image : imgOut.image;
                    initBarriers[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                }
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, initBarriers);

                VkBufferImageCopy reg{};
                reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                reg.imageExtent = {W, H, 1};
                // Outside the frame: a value that shows if it is ever sampled.
                const VkClearColorValue outside{{0.0f, 8.0f, 0.0f, 1.0f}};
                const VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cmd, imgIn.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &outside, 1, &whole);
                VkMemoryBarrier clearDone{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                clearDone.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                clearDone.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &clearDone, 0, nullptr, 0, nullptr);
                vkCmdCopyBufferToImage(cmd, stageBuf, imgIn.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

                VkImageMemoryBarrier toGen{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                toGen.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                toGen.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                toGen.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                toGen.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                toGen.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                toGen.image = imgIn.image;
                toGen.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &toGen);
            }

            UsVkNrDispatchDesc dd{};
            dd.commandBuffer = cmd;
            dd.colorInput = imgIn.image;
            dd.colorInputView = imgIn.view;
            dd.colorOutput = imgOut.image;
            dd.colorOutputView = imgOut.view;
                    dd.inputLayout = VK_IMAGE_LAYOUT_GENERAL;
            dd.outputLayout = VK_IMAGE_LAYOUT_GENERAL;
            dd.inputIsLinear = true;
            dd.intensity = 1.0f;
            dd.style = USVK_NR_STYLE_NATURAL;
            dd.reset = (frameIdx == 0);
            dd.useTemporal = true;
            dd.whiteLevel = tc.white;

            UsVkResult dr = usvkNrDispatch(nrCtx, &dd);
            if (dr != USVK_OK) {
                std::fprintf(stderr, "usvkNrDispatch frame %d failed: %d\n", frameIdx, dr);
                return 1;
            }

            if (frameIdx == frames - 1) {
                VkImageMemoryBarrier toSrc{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                toSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                toSrc.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                toSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                toSrc.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                toSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                toSrc.image = imgOut.image;
                toSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &toSrc);

                VkBufferImageCopy reg{};
                reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                reg.imageExtent = {W, H, 1};
                vkCmdCopyImageToBuffer(cmd, imgOut.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stageBuf, 1, &reg);

                VkBufferMemoryBarrier hostBar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                hostBar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                hostBar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                hostBar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                hostBar.buffer = stageBuf;
                hostBar.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1, &hostBar, 0, nullptr);
            }

            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            const VkResult submitted = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            const VkResult finished = vkQueueWaitIdle(queue);
            if (submitted != VK_SUCCESS || finished != VK_SUCCESS) {
                std::fprintf(stderr, "frame %d: vkQueueSubmit %d, vkQueueWaitIdle %d\n", frameIdx, submitted, finished);
                return 1;
            }
        }

        // Verify output pixels
        std::vector<float> outLinear(W * H * 4u);
        {
            void *mapped = nullptr;
            vkMapMemory(device, stageMem, 0, stageBytes, 0, &mapped);
            const auto *src16 = static_cast<const uint16_t *>(mapped);
            for (uint32_t i = 0; i < W * H * 4u; ++i) {
                outLinear[i] = halfToFloat(src16[i]);
            }
            vkUnmapMemory(device, stageMem);
        }
        for (uint32_t i = 0; i < W * H * 4u; ++i)
            if (i % 4u != 3u) outLinear[i] /= tc.white;
        if (reference.empty()) {
            if (dumpPath) {
                writePpm((std::string(dumpPath) + ".ppm").c_str(), W, H, outLinear);
                std::ofstream(dumpPath, std::ios::binary).write(
                    reinterpret_cast<const char *>(outLinear.data()), std::streamsize(outLinear.size() * sizeof(float)));
            }
            reference = outLinear;
        }

        double refError = 0.0, refSum = 0.0;
        for (uint32_t i = 0; i < W * H * 4u; ++i)
            if (i % 4u != 3u) {
                const double error = double(outLinear[i]) - double(reference[i]);
                refError = std::max(refError, std::fabs(error));
                refSum += error * error;
            }

        uint32_t nonFinite = 0;
        double sumSqDiff = 0.0;
        double minVal = 1e9, maxVal = -1e9;
        for (uint32_t i = 0; i < W * H; ++i) {
            for (uint32_t c = 0; c < 3; ++c) {
                const float a = srcLinear[i * 4 + c];
                const float b = outLinear[i * 4 + c];
                if (!std::isfinite(b)) {
                    ++nonFinite;
                } else {
                    const double d = double(b) - double(a);
                    sumSqDiff += d * d;
                    minVal = std::min<double>(minVal, b);
                    maxVal = std::max<double>(maxVal, b);
                }
            }
        }
        const double rmsDiff = std::sqrt(sumSqDiff / double(W * H * 3u));
        const int extWarnings = gExtFp8CoopMatWarnings.load();
        // The network magnifies the rounding of the HDR input, a few pixels much more than the rest.
        const double refRms = std::sqrt(refSum / (double(reference.size()) * 0.75));
        if (extWarnings > 0) {
            std::printf("DLSS 5 NR GPU result (%s): refError=%.5f refRms=%.5f nonFinite=%u min=%.4f max=%.4f rmsDiff=%.5f gpuMs=%.2f valErrors=%d extCoopMatWarn=%d\n",
                        tc.name, refError, refRms, nonFinite, minVal, maxVal, rmsDiff, usvkNrGetLastGpuMs(nrCtx), gValidationErrors.load(), extWarnings);
        } else {
            std::printf("DLSS 5 NR GPU result (%s): refError=%.5f refRms=%.5f nonFinite=%u min=%.4f max=%.4f rmsDiff=%.5f gpuMs=%.2f valErrors=%d\n",
                        tc.name, refError, refRms, nonFinite, minVal, maxVal, rmsDiff, usvkNrGetLastGpuMs(nrCtx), gValidationErrors.load());
        }
        ok = ok && nonFinite == 0u && rmsDiff >= 0.002 && maxVal > minVal && refError < 0.04 && refRms < 0.005;
        for (TestImage *im : {&imgIn, &imgOut}) {
            vkDestroyImageView(device, im->view, nullptr);
            vkDestroyImage(device, im->image, nullptr);
            vkFreeMemory(device, im->mem, nullptr);
        }
    }

    usvkNrDestroy(nrCtx);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyBuffer(device, stageBuf, nullptr);
    vkFreeMemory(device, stageMem, nullptr);
    vkDestroyDevice(device, nullptr);
    if (dbg) {
        auto destroyDbg = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroyDbg) destroyDbg(instance, dbg, nullptr);
    }
    vkDestroyInstance(instance, nullptr);

    if (gValidationErrors.load() > 0 || !ok) {
        std::fprintf(stderr, "DLSS 5 NR GPU verification FAILED!\n");
        return 1;
    }
    std::printf("DLSS 5 NR live GPU verification PASSED!\n");
    return 0;
}
