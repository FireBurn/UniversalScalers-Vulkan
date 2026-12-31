// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Presents to a surface without a window. Skipped without a device that can.
#include "usvk_test_loader.h"
#include "usvk_framegen.h"

#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            return 1; \
        } \
    } while (0)

namespace {

int errors, locks, overlays;
uint32_t overlaid;

VkBool32 VKAPI_CALL report(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void *)
{
    ++errors;
    std::fprintf(stderr, "%s\n", data->pMessage);
    return VK_FALSE;
}

bool hasExtension(const std::vector<VkExtensionProperties> &all, const char *name)
{
    for (const auto &e : all)
        if (!std::strcmp(e.extensionName, name))
            return true;
    return false;
}

} // namespace

int main()
{
    const PFN_vkGetInstanceProcAddr given = testInstanceProcAddr();
#ifdef USVK_NO_LOADER
    const PFN_vkGetInstanceProcAddr get = given;
#else
    const PFN_vkGetInstanceProcAddr get = vkGetInstanceProcAddr;
#endif
    VkInstance instance = VK_NULL_HANDLE;
#define GLOBAL(name) const auto name##_ = reinterpret_cast<PFN_##name>(get(VK_NULL_HANDLE, #name))
#define LOCAL(name) const auto name##_ = reinterpret_cast<PFN_##name>(get(instance, #name))
    GLOBAL(vkEnumerateInstanceExtensionProperties);
    GLOBAL(vkEnumerateInstanceLayerProperties);
    GLOBAL(vkCreateInstance);
    uint32_t count = 0u;
    vkEnumerateInstanceExtensionProperties_(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateInstanceExtensionProperties_(nullptr, &count, extensions.data());
    if (!hasExtension(extensions, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME))
        return 77;
    std::vector<const char *> enabled{VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
    vkEnumerateInstanceLayerProperties_(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties_(&count, layers.data());
    const char *const validation = "VK_LAYER_KHRONOS_validation";
    bool validated = false;
    for (const auto &layer : layers)
        validated = validated || !std::strcmp(layer.layerName, validation);
    validated = validated && hasExtension(extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (validated)
        enabled.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &app;
    instanceInfo.enabledLayerCount = validated ? 1u : 0u;
    instanceInfo.ppEnabledLayerNames = &validation;
    instanceInfo.enabledExtensionCount = uint32_t(enabled.size());
    instanceInfo.ppEnabledExtensionNames = enabled.data();
    if (vkCreateInstance_(&instanceInfo, nullptr, &instance) != VK_SUCCESS)
        return 77;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    LOCAL(vkCreateDebugUtilsMessengerEXT);
    LOCAL(vkDestroyDebugUtilsMessengerEXT);
    if (validated && vkCreateDebugUtilsMessengerEXT_) {
        VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        info.pfnUserCallback = report;
        vkCreateDebugUtilsMessengerEXT_(instance, &info, nullptr, &messenger);
    }
    LOCAL(vkCreateHeadlessSurfaceEXT);
    LOCAL(vkDestroySurfaceKHR);
    LOCAL(vkEnumeratePhysicalDevices);
    LOCAL(vkEnumerateDeviceExtensionProperties);
    LOCAL(vkGetPhysicalDeviceQueueFamilyProperties);
    LOCAL(vkGetPhysicalDeviceSurfaceSupportKHR);
    LOCAL(vkGetPhysicalDeviceSurfaceFormatsKHR);
    LOCAL(vkGetPhysicalDeviceMemoryProperties);
    LOCAL(vkCreateDevice);
    LOCAL(vkDestroyInstance);
    VkHeadlessSurfaceCreateInfoEXT surfaceInfo{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
    VkSurfaceKHR surface;
    CHECK(vkCreateHeadlessSurfaceEXT_(instance, &surfaceInfo, nullptr, &surface) == VK_SUCCESS);
    vkEnumeratePhysicalDevices_(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> gpus(count);
    vkEnumeratePhysicalDevices_(instance, &count, gpus.data());
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    for (const VkPhysicalDevice candidate : gpus) {
        vkEnumerateDeviceExtensionProperties_(candidate, nullptr, &count, nullptr);
        extensions.resize(count);
        vkEnumerateDeviceExtensionProperties_(candidate, nullptr, &count, extensions.data());
        vkGetPhysicalDeviceQueueFamilyProperties_(candidate, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties_(candidate, &count, families.data());
        VkBool32 can = VK_FALSE;
        if (hasExtension(extensions, VK_KHR_SWAPCHAIN_EXTENSION_NAME) && count &&
            (families[0].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            vkGetPhysicalDeviceSurfaceSupportKHR_(candidate, 0u, surface, &can) == VK_SUCCESS && can) {
            gpu = candidate;
            break;
        }
    }
    if (!gpu)
        return 77;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueCount = 1u;
    queueInfo.pQueuePriorities = &priority;
    const char *const swapchainExtension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.queueCreateInfoCount = 1u;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = 1u;
    deviceInfo.ppEnabledExtensionNames = &swapchainExtension;
    VkDevice device;
    CHECK(vkCreateDevice_(gpu, &deviceInfo, nullptr, &device) == VK_SUCCESS);
    LOCAL(vkGetDeviceQueue);
    LOCAL(vkCreateSwapchainKHR);
    LOCAL(vkDestroySwapchainKHR);
    LOCAL(vkCreateImage);
    LOCAL(vkDestroyImage);
    LOCAL(vkGetImageMemoryRequirements);
    LOCAL(vkAllocateMemory);
    LOCAL(vkFreeMemory);
    LOCAL(vkBindImageMemory);
    LOCAL(vkCreateCommandPool);
    LOCAL(vkDestroyCommandPool);
    LOCAL(vkAllocateCommandBuffers);
    LOCAL(vkBeginCommandBuffer);
    LOCAL(vkEndCommandBuffer);
    LOCAL(vkCmdPipelineBarrier);
    LOCAL(vkQueueSubmit);
    LOCAL(vkCreateSemaphore);
    LOCAL(vkDestroySemaphore);
    LOCAL(vkCreateFence);
    LOCAL(vkDestroyFence);
    LOCAL(vkWaitForFences);
    LOCAL(vkResetFences);
    LOCAL(vkDestroyDevice);
    VkQueue queue;
    vkGetDeviceQueue_(device, 0u, 0u, &queue);

    vkGetPhysicalDeviceSurfaceFormatsKHR_(gpu, surface, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR_(gpu, surface, &count, formats.data());
    CHECK(count);
    VkSwapchainCreateInfoKHR swapchainInfo{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swapchainInfo.surface = surface;
    swapchainInfo.minImageCount = 4u;
    swapchainInfo.imageFormat = formats[0].format;
    swapchainInfo.imageColorSpace = formats[0].colorSpace;
    swapchainInfo.imageExtent = {320u, 180u};
    swapchainInfo.imageArrayLayers = 1u;
    swapchainInfo.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    swapchainInfo.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    swapchainInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    swapchainInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    swapchainInfo.clipped = VK_TRUE;
    VkSwapchainKHR swapchain;
    CHECK(vkCreateSwapchainKHR_(device, &swapchainInfo, nullptr, &swapchain) == VK_SUCCESS);

    // One to copy, and one of another size and format to scale.
    VkImage images[2];
    VkDeviceMemory memory[2];
    const VkFormat imageFormats[2] = {formats[0].format, VK_FORMAT_R16G16B16A16_SFLOAT};
    const VkExtent3D sizes[2] = {{320u, 180u, 1u}, {200u, 100u, 1u}};
    VkPhysicalDeviceMemoryProperties types;
    vkGetPhysicalDeviceMemoryProperties_(gpu, &types);
    for (int i = 0; i < 2; ++i) {
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = imageFormats[i];
        info.extent = sizes[i];
        info.mipLevels = info.arrayLayers = 1u;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        CHECK(vkCreateImage_(device, &info, nullptr, &images[i]) == VK_SUCCESS);
        VkMemoryRequirements needs;
        vkGetImageMemoryRequirements_(device, images[i], &needs);
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, 0u};
        while (!(needs.memoryTypeBits >> allocate.memoryTypeIndex & 1u))
            ++allocate.memoryTypeIndex;
        CHECK(vkAllocateMemory_(device, &allocate, nullptr, &memory[i]) == VK_SUCCESS);
        CHECK(vkBindImageMemory_(device, images[i], memory[i], 0u) == VK_SUCCESS);
    }
    const VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool_(device, &poolInfo, nullptr, &pool) == VK_SUCCESS);
    const VkCommandBufferAllocateInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
        VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
    VkCommandBuffer cmd;
    CHECK(vkAllocateCommandBuffers_(device, &cmdInfo, &cmd) == VK_SUCCESS);
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer_(cmd, &begin) == VK_SUCCESS);
    for (int i = 0; i < 2; ++i) {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        barrier.newLayout = i ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        barrier.image = images[i];
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 0u, nullptr,
            0u, nullptr, 1u, &barrier);
    }
    CHECK(vkEndCommandBuffer_(cmd) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1u;
    submit.pCommandBuffers = &cmd;
    CHECK(vkQueueSubmit_(queue, 1u, &submit, VK_NULL_HANDLE) == VK_SUCCESS);

    UsVkFrameGenPresenter *presenter = nullptr;
    char why[96] = "";
    UsVkFrameGenPresenterCreateInfo info{};
    info.errorText = why;
    info.errorTextSize = sizeof(why);
    CHECK(usvkFrameGenPresenterCreate(nullptr, &presenter) != USVK_OK);
    CHECK(usvkFrameGenPresenterCreate(&info, &presenter) != USVK_OK && !presenter && why[0]);
    info.physicalDevice = gpu;
    info.device = device;
    info.instance = instance;
    info.getInstanceProcAddr = given;
    info.getDeviceProcAddr = testDeviceProcAddr(instance);
    info.queue = queue;
    info.swapchain = swapchain;
    info.format = formats[0].format;
    info.width = 320u;
    info.height = 180u;
    info.lockQueue = [](void *) { ++locks; };
    info.unlockQueue = [](void *) { --locks; };
    if (usvkFrameGenPresenterCreate(&info, &presenter) != USVK_OK) {
        std::fprintf(stderr, "%s\n", why);
        return 1;
    }

    const VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSemaphore ready;
    VkFence fence;
    CHECK(vkCreateSemaphore_(device, &semaphoreInfo, nullptr, &ready) == VK_SUCCESS);
    CHECK(vkCreateFence_(device, &fenceInfo, nullptr, &fence) == VK_SUCCESS);
    for (int round = 0; round < 12; ++round) {
        VkSubmitInfo signal{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        signal.signalSemaphoreCount = 1u;
        signal.pSignalSemaphores = &ready;
        CHECK(vkQueueSubmit_(queue, 1u, &signal, VK_NULL_HANDLE) == VK_SUCCESS);
        const double now = usvkFrameGenGetTime();
        UsVkFrameGenPresentFrame frames[3]{};
        for (int f = 0; f < 3; ++f) {
            const int i = f & 1;
            frames[f].image = {images[i], imageFormats[i], sizes[i].width, sizes[i].height,
                i ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
            frames[f].presentTime = now + 0.004 * f;
        }
        UsVkFrameGenPresentDesc desc{};
        desc.frames = frames;
        desc.frameCount = round == 5 ? 0u : 3u; // the semaphore and the fence are used all the same
        desc.waitSemaphoreCount = 1u;
        desc.waitSemaphores = &ready;
        if (round & 1)
            desc.recordOverlay = [](void *user, VkCommandBuffer, VkImage image, uint32_t, uint32_t frame) {
                overlays += user && image;
                overlaid |= 1u << frame;
            };
        desc.userData = &overlays;
        desc.fence = fence;
        float held = -1.0f;
        const VkResult result = usvkFrameGenPresenterPresent(presenter, &desc, &held);
        CHECK(result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR);
        CHECK(held >= 0.0f && !locks);
        CHECK(!desc.frameCount || usvkFrameGenGetTime() >= now + 0.008);
        CHECK(vkWaitForFences_(device, 1u, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
        CHECK(vkResetFences_(device, 1u, &fence) == VK_SUCCESS);
    }
    CHECK(overlays == 5 * 3 && overlaid == 7u);
    CHECK(usvkFrameGenPresenterPresent(nullptr, nullptr, nullptr) < 0);
    usvkFrameGenPresenterDestroy(presenter);
    usvkFrameGenPresenterDestroy(nullptr);

    vkDestroyFence_(device, fence, nullptr);
    vkDestroySemaphore_(device, ready, nullptr);
    vkDestroyCommandPool_(device, pool, nullptr);
    for (int i = 0; i < 2; ++i) {
        vkDestroyImage_(device, images[i], nullptr);
        vkFreeMemory_(device, memory[i], nullptr);
    }
    vkDestroySwapchainKHR_(device, swapchain, nullptr);
    vkDestroyDevice_(device, nullptr);
    vkDestroySurfaceKHR_(instance, surface, nullptr);
    if (messenger)
        vkDestroyDebugUtilsMessengerEXT_(instance, messenger, nullptr);
    vkDestroyInstance_(instance, nullptr);
    std::printf("%s\n", validated ? "validated" : "not validated");
    CHECK(!errors);
    return 0;
}
