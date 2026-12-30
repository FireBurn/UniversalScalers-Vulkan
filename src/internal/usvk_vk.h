/* Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Vulkan as the caller has it. Every source that calls Vulkan includes this, and vkCmdDispatch and the rest then go
 * through the table of the context in use. Without functions from the caller, the table has the system loader's. With
 * USVK_NO_LOADER there is no such table, and nothing refers to the loader. */
#ifndef USVK_VK_H
#define USVK_VK_H

#include <vulkan/vulkan.h>

#include <stdbool.h>

#ifdef _MSC_VER
#define USVK_THREAD_LOCAL __declspec(thread)
#else
#define USVK_THREAD_LOCAL __thread
#endif

typedef struct UsVkFunctions {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
    PFN_vkCreateInstance vkCreateInstance;
#define USVK_VK_INSTANCE(name) PFN_##name name;
#define USVK_VK_DEVICE(name) PFN_##name name;
#include "usvk_vk_functions.inc"
#undef USVK_VK_INSTANCE
#undef USVK_VK_DEVICE
} UsVkFunctions;

#ifdef __cplusplus
extern "C" {
#endif

/* The table that this thread uses now. Never NULL. The public functions set it: see usvk_vk.cpp. */
extern USVK_THREAD_LOCAL const UsVkFunctions *usvkVk;

/* A device of VK_NULL_HANDLE leaves out the device's functions. False if a function is missing. */
bool usvkVkLoad(UsVkFunctions *out, PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
    PFN_vkGetDeviceProcAddr getDeviceProcAddr, VkDevice device);

#ifndef USVK_NO_LOADER
extern const UsVkFunctions usvkLoaderFunctions;
#endif

#ifdef __cplusplus
}

#include <functional>
#include <future>
#include <utility>

namespace usvk {

class UseFunctions {
public:
    explicit UseFunctions(const UsVkFunctions &functions) : before(usvkVk) { usvkVk = &functions; }
    ~UseFunctions() { usvkVk = before; }
    UseFunctions(const UseFunctions &) = delete;
    UseFunctions &operator=(const UseFunctions &) = delete;

private:
    const UsVkFunctions *before;
};

/* std::async, with the functions that this thread uses. */
template <class Function, class... Arguments>
auto async(Function function, Arguments... arguments)
{
    return std::async(std::launch::async, [functions = *usvkVk, function](auto... values) {
        const UseFunctions use(functions);
        return std::invoke(function, values...);
    }, std::move(arguments)...);
}

} // namespace usvk
#endif

#ifndef USVK_VK_NO_NAMES
#define vkGetInstanceProcAddr usvkVk->vkGetInstanceProcAddr
#define vkCreateInstance usvkVk->vkCreateInstance
#define vkCreateDevice usvkVk->vkCreateDevice
#define vkDestroyInstance usvkVk->vkDestroyInstance
#define vkEnumerateDeviceExtensionProperties usvkVk->vkEnumerateDeviceExtensionProperties
#define vkEnumeratePhysicalDevices usvkVk->vkEnumeratePhysicalDevices
#define vkGetDeviceProcAddr usvkVk->vkGetDeviceProcAddr
#define vkGetPhysicalDeviceFeatures usvkVk->vkGetPhysicalDeviceFeatures
#define vkGetPhysicalDeviceFeatures2 usvkVk->vkGetPhysicalDeviceFeatures2
#define vkGetPhysicalDeviceFormatProperties usvkVk->vkGetPhysicalDeviceFormatProperties
#define vkGetPhysicalDeviceFormatProperties2 usvkVk->vkGetPhysicalDeviceFormatProperties2
#define vkGetPhysicalDeviceMemoryProperties usvkVk->vkGetPhysicalDeviceMemoryProperties
#define vkGetPhysicalDeviceProperties usvkVk->vkGetPhysicalDeviceProperties
#define vkGetPhysicalDeviceProperties2 usvkVk->vkGetPhysicalDeviceProperties2
#define vkGetPhysicalDeviceQueueFamilyProperties usvkVk->vkGetPhysicalDeviceQueueFamilyProperties
#define vkAllocateCommandBuffers usvkVk->vkAllocateCommandBuffers
#define vkAllocateDescriptorSets usvkVk->vkAllocateDescriptorSets
#define vkAllocateMemory usvkVk->vkAllocateMemory
#define vkBeginCommandBuffer usvkVk->vkBeginCommandBuffer
#define vkBindBufferMemory usvkVk->vkBindBufferMemory
#define vkBindImageMemory usvkVk->vkBindImageMemory
#define vkCmdBindDescriptorSets usvkVk->vkCmdBindDescriptorSets
#define vkCmdBindPipeline usvkVk->vkCmdBindPipeline
#define vkCmdBlitImage usvkVk->vkCmdBlitImage
#define vkCmdClearColorImage usvkVk->vkCmdClearColorImage
#define vkCmdCopyBuffer usvkVk->vkCmdCopyBuffer
#define vkCmdCopyBufferToImage usvkVk->vkCmdCopyBufferToImage
#define vkCmdCopyImage usvkVk->vkCmdCopyImage
#define vkCmdCopyImageToBuffer usvkVk->vkCmdCopyImageToBuffer
#define vkCmdDispatch usvkVk->vkCmdDispatch
#define vkCmdFillBuffer usvkVk->vkCmdFillBuffer
#define vkCmdPipelineBarrier usvkVk->vkCmdPipelineBarrier
#define vkCmdPushConstants usvkVk->vkCmdPushConstants
#define vkCmdResetQueryPool usvkVk->vkCmdResetQueryPool
#define vkCmdUpdateBuffer usvkVk->vkCmdUpdateBuffer
#define vkCmdWriteTimestamp usvkVk->vkCmdWriteTimestamp
#define vkCreateBuffer usvkVk->vkCreateBuffer
#define vkCreateCommandPool usvkVk->vkCreateCommandPool
#define vkCreateComputePipelines usvkVk->vkCreateComputePipelines
#define vkCreateDescriptorPool usvkVk->vkCreateDescriptorPool
#define vkCreateDescriptorSetLayout usvkVk->vkCreateDescriptorSetLayout
#define vkCreateFence usvkVk->vkCreateFence
#define vkCreateImage usvkVk->vkCreateImage
#define vkCreateImageView usvkVk->vkCreateImageView
#define vkCreatePipelineCache usvkVk->vkCreatePipelineCache
#define vkCreatePipelineLayout usvkVk->vkCreatePipelineLayout
#define vkCreateQueryPool usvkVk->vkCreateQueryPool
#define vkCreateSampler usvkVk->vkCreateSampler
#define vkCreateShaderModule usvkVk->vkCreateShaderModule
#define vkDestroyBuffer usvkVk->vkDestroyBuffer
#define vkDestroyCommandPool usvkVk->vkDestroyCommandPool
#define vkDestroyDescriptorPool usvkVk->vkDestroyDescriptorPool
#define vkDestroyDescriptorSetLayout usvkVk->vkDestroyDescriptorSetLayout
#define vkDestroyDevice usvkVk->vkDestroyDevice
#define vkDestroyFence usvkVk->vkDestroyFence
#define vkDestroyImage usvkVk->vkDestroyImage
#define vkDestroyImageView usvkVk->vkDestroyImageView
#define vkDestroyPipeline usvkVk->vkDestroyPipeline
#define vkDestroyPipelineCache usvkVk->vkDestroyPipelineCache
#define vkDestroyPipelineLayout usvkVk->vkDestroyPipelineLayout
#define vkDestroyQueryPool usvkVk->vkDestroyQueryPool
#define vkDestroySampler usvkVk->vkDestroySampler
#define vkDestroyShaderModule usvkVk->vkDestroyShaderModule
#define vkDeviceWaitIdle usvkVk->vkDeviceWaitIdle
#define vkEndCommandBuffer usvkVk->vkEndCommandBuffer
#define vkFlushMappedMemoryRanges usvkVk->vkFlushMappedMemoryRanges
#define vkFreeMemory usvkVk->vkFreeMemory
#define vkGetBufferDeviceAddress usvkVk->vkGetBufferDeviceAddress
#define vkGetBufferMemoryRequirements usvkVk->vkGetBufferMemoryRequirements
#define vkGetDeviceQueue usvkVk->vkGetDeviceQueue
#define vkGetImageMemoryRequirements usvkVk->vkGetImageMemoryRequirements
#define vkGetPipelineCacheData usvkVk->vkGetPipelineCacheData
#define vkGetQueryPoolResults usvkVk->vkGetQueryPoolResults
#define vkInvalidateMappedMemoryRanges usvkVk->vkInvalidateMappedMemoryRanges
#define vkMapMemory usvkVk->vkMapMemory
#define vkQueueSubmit usvkVk->vkQueueSubmit
#define vkResetCommandBuffer usvkVk->vkResetCommandBuffer
#define vkResetDescriptorPool usvkVk->vkResetDescriptorPool
#define vkResetFences usvkVk->vkResetFences
#define vkUnmapMemory usvkVk->vkUnmapMemory
#define vkUpdateDescriptorSets usvkVk->vkUpdateDescriptorSets
#define vkWaitForFences usvkVk->vkWaitForFences
#endif

#endif
