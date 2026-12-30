// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// The library calls the Vulkan functions that it is given, each context its own.
#define USVK_VK_NO_NAMES
#include "internal/usvk_vk.h"
#include "usvk.h"

#include <cstdio>
#include <cstring>
#include <future>
#include <map>
#include <string>

#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            return 1; \
        } \
    } while (0)

namespace {

// Two drivers that hand out different functions. Every create succeeds with a made-up handle.
template <int driver> struct Driver {
    static inline std::map<std::string, int> looked;
    static inline std::string absent;
    static inline int destroyed, named;

    static VkResult VKAPI_CALL succeed() { return VK_SUCCESS; }
    static void VKAPI_CALL properties(VkPhysicalDevice, VkPhysicalDeviceProperties *out)
    {
        ++named;
        std::memset(out, 0, sizeof(*out));
        out->vendorID = 0x1000u + driver;
        out->apiVersion = VK_API_VERSION_1_3;
        std::snprintf(out->deviceName, sizeof(out->deviceName), "driver %d", driver);
    }
    static void VKAPI_CALL queues(VkPhysicalDevice, uint32_t *count, VkQueueFamilyProperties *) { *count = 0; }
    static VkResult VKAPI_CALL extensions(VkPhysicalDevice, const char *, uint32_t *count, VkExtensionProperties *)
    {
        *count = 0;
        return VK_SUCCESS;
    }
    static VkResult VKAPI_CALL create(VkDevice, const void *, const VkAllocationCallbacks *, uint64_t *out)
    {
        *out = 0x100u;
        return VK_SUCCESS;
    }
    static VkResult VKAPI_CALL pipelines(VkDevice, VkPipelineCache, uint32_t count, const void *, const VkAllocationCallbacks *, uint64_t *out)
    {
        for (uint32_t i = 0; i < count; ++i)
            out[i] = 0x200u;
        return VK_SUCCESS;
    }
    static void VKAPI_CALL destroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks *) { ++destroyed; }

    static PFN_vkVoidFunction function(const char *name)
    {
        ++looked[name];
        const std::string n = name;
        if (n == absent)
            return nullptr;
        if (n == "vkGetDeviceProcAddr")
            return reinterpret_cast<PFN_vkVoidFunction>(&device);
        if (n == "vkGetPhysicalDeviceProperties")
            return reinterpret_cast<PFN_vkVoidFunction>(&properties);
        if (n == "vkGetPhysicalDeviceQueueFamilyProperties")
            return reinterpret_cast<PFN_vkVoidFunction>(&queues);
        if (n == "vkEnumerateDeviceExtensionProperties")
            return reinterpret_cast<PFN_vkVoidFunction>(&extensions);
        if (n == "vkCreateComputePipelines")
            return reinterpret_cast<PFN_vkVoidFunction>(&pipelines);
        if (n == "vkDestroyPipeline")
            return reinterpret_cast<PFN_vkVoidFunction>(&destroyPipeline);
        if (n.rfind("vkCreate", 0) == 0)
            return reinterpret_cast<PFN_vkVoidFunction>(&create);
        return reinterpret_cast<PFN_vkVoidFunction>(&succeed);
    }
    static PFN_vkVoidFunction VKAPI_CALL instance(VkInstance, const char *name) { return function(name); }
    static PFN_vkVoidFunction VKAPI_CALL device(VkDevice, const char *name) { return function(name); }
};

const auto anInstance = reinterpret_cast<VkInstance>(uintptr_t{0x10});
const auto aPhysicalDevice = reinterpret_cast<VkPhysicalDevice>(uintptr_t{0x20});
const auto aDevice = reinterpret_cast<VkDevice>(uintptr_t{0x30});

UsVkResult createUpscaler(PFN_vkGetInstanceProcAddr getInstance, PFN_vkGetDeviceProcAddr getDevice, char *why, UsVkUpscalerContext **out)
{
    static UsVkGpuCapabilities capabilities;
    UsVkUpscalerCreateInfo info{};
    info.instance = anInstance;
    info.physicalDevice = aPhysicalDevice;
    info.device = aDevice;
    info.graphicsQueue = reinterpret_cast<VkQueue>(uintptr_t{0x40});
    info.getInstanceProcAddr = getInstance;
    info.getDeviceProcAddr = getDevice;
    info.scaler = USVK_SCALER_SGSR1; // it makes no images
    info.quality = USVK_QUALITY_QUALITY;
    info.maxRenderExtent = {256u, 144u};
    info.maxOutputExtent = {384u, 216u};
    info.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    info.frameSlots = 3u;
    info.capabilities = &capabilities;
    info.errorText = why;
    info.errorTextSize = 128u;
    return usvkUpscalerCreate(&info, out);
}

} // namespace

int main()
{
    using A = Driver<1>;
    using B = Driver<2>;

    // Capabilities come from the driver whose functions are given.
    UsVkGpuCapabilities caps{};
    CHECK(usvkQueryDeviceCapabilitiesVia(A::instance, anInstance, aPhysicalDevice, &caps));
    CHECK(caps.vendorId == 0x1001u && !std::strcmp(caps.deviceName, "driver 1"));
    CHECK(usvkQueryDeviceCapabilitiesVia(B::instance, anInstance, aPhysicalDevice, &caps));
    CHECK(caps.vendorId == 0x1002u && A::named == 1 && B::named == 1);
    CHECK(!usvkQueryDeviceCapabilitiesVia(A::instance, VK_NULL_HANDLE, aPhysicalDevice, &caps));

    // A function that only an extension's name finds.
    UsVkFunctions functions;
    A::absent = "vkGetPhysicalDeviceFeatures2";
    CHECK(usvkVkLoad(&functions, A::instance, anInstance, A::device, aDevice));
    CHECK(A::looked["vkGetPhysicalDeviceFeatures2KHR"] == 1);
    A::absent.clear();
    CHECK(functions.vkCmdDispatch && functions.vkDestroyPipeline == reinterpret_cast<PFN_vkDestroyPipeline>(&A::destroyPipeline));

    // Helper threads use the functions of the thread that starts them.
    {
        const usvk::UseFunctions use(functions);
        CHECK(usvk::async([](int) { return usvkVk->vkDestroyPipeline; }, 0).get() == functions.vkDestroyPipeline);
    }
    CHECK(usvkVk->vkDestroyPipeline != functions.vkDestroyPipeline);

    // Two contexts at once: each keeps the functions it was made with, looked up once.
    char why[128] = "";
    UsVkUpscalerContext *a = nullptr, *b = nullptr;
    A::looked.clear();
    CHECK(createUpscaler(A::instance, A::device, why, &a) == USVK_OK && a);
    CHECK(createUpscaler(B::instance, nullptr, why, &b) == USVK_OK && b); // the device's come from the instance
    CHECK(A::looked["vkCmdDispatch"] == 1 && A::looked["vkCreateComputePipelines"] == 1);
    usvkUpscalerDestroy(a);
    CHECK(A::destroyed > 0 && B::destroyed == 0);
    const int destroyed = A::destroyed;
    usvkUpscalerDestroy(b);
    CHECK(B::destroyed > 0 && A::destroyed == destroyed);

#ifdef USVK_NO_LOADER
    // Nothing to fall back on.
    CHECK(!usvkQueryDeviceCapabilities(aPhysicalDevice, &caps));
    UsVkUpscalerContext *none = nullptr;
    CHECK(createUpscaler(nullptr, nullptr, why, &none) == USVK_ERROR_INVALID_ARGUMENT && !none && std::strstr(why, "getInstanceProcAddr"));
    CHECK(createUpscaler(nullptr, A::device, why, &none) == USVK_ERROR_INVALID_ARGUMENT && !none);
#endif
    return 0;
}
