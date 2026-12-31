/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Shows the frames of a frame generator on the caller's swapchain.
 */

#include "internal/usvk_vk.h"
#include "usvk_framegen.h"

#include <chrono>
#include <cstdio>
#include <new>
#include <thread>
#include <vector>

namespace {

// Not in the table of functions, which every device must have in full: a device without a swapchain has none of these.
#define USVK_PRESENTER_FUNCTIONS(X) \
    X(vkAcquireNextImageKHR) X(vkQueuePresentKHR) X(vkGetSwapchainImagesKHR) X(vkCreateSemaphore) X(vkDestroySemaphore) \
    X(vkQueueWaitIdle)

struct PresenterFunctions {
#define X(name) PFN_##name name;
    USVK_PRESENTER_FUNCTIONS(X)
#undef X
};

constexpr uint32_t kSlots = 2u * USVK_FRAMEGEN_MAX_SLOTS;

VkFormat withoutSrgb(VkFormat format)
{
    return format == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM
        : format == VK_FORMAT_B8G8R8A8_SRGB ? VK_FORMAT_B8G8R8A8_UNORM : format;
}

void waitUntil(double time)
{
    for (;;) {
        const double left = time - usvkFrameGenGetTime();
        if (!(left > 0.0))
            return;
#ifdef _WIN32
        // A sleep there can take a tick of the clock too long.
        if (left < 0.002) {
            std::this_thread::yield();
            continue;
        }
        std::this_thread::sleep_for(std::chrono::duration<double>(left - 0.002));
#else
        std::this_thread::sleep_for(std::chrono::duration<double>(left));
#endif
    }
}

} // namespace

struct UsVkFrameGenPresenter {
    UsVkFunctions functions = *usvkVk;
    PresenterFunctions wsi{};
    UsVkFrameGenPresenterCreateInfo info{};
    std::vector<VkImage> images;
    std::vector<VkSemaphore> rendered; // one per image: it is free again when the image has been acquired
    VkCommandPool pool = VK_NULL_HANDLE;
    struct Slot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkSemaphore acquired = VK_NULL_HANDLE;
        VkFence done = VK_NULL_HANDLE;
    } slots[kSlots];
    uint32_t next = 0u;

    void lock() const { if (info.lockQueue) info.lockQueue(info.userData); }
    void unlock() const { if (info.unlockQueue) info.unlockQueue(info.userData); }
};

extern "C" const UsVkFunctions *usvkFrameGenPresenterGetFunctions(const UsVkFrameGenPresenter *presenter)
{
    return presenter ? &presenter->functions : nullptr;
}

extern "C" double usvkFrameGenGetTime(void)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

extern "C" UsVkResult usvkFrameGenPresenterCreate(const UsVkFrameGenPresenterCreateInfo *info, UsVkFrameGenPresenter **outPresenter)
{
    if (outPresenter)
        *outPresenter = nullptr;
    if (!info)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (info->errorText && info->errorTextSize)
        info->errorText[0] = '\0';
    UsVkFrameGenPresenter *p = nullptr;
    const auto fail = [&](UsVkResult result, const char *reason) {
        if (info->errorText && info->errorTextSize)
            std::snprintf(info->errorText, info->errorTextSize, "%s", reason);
        usvkFrameGenPresenterDestroy(p);
        return result;
    };
    if (!outPresenter || !info->physicalDevice || !info->device || !info->queue || !info->swapchain ||
        info->format == VK_FORMAT_UNDEFINED || !info->width || !info->height)
        return fail(USVK_ERROR_INVALID_ARGUMENT, "a device, a queue, a swapchain, its format and its size are needed");
    p = new (std::nothrow) UsVkFrameGenPresenter;
    if (!p)
        return fail(USVK_ERROR_OUT_OF_MEMORY, "out of memory");
    p->info = *info;
    p->info.errorText = nullptr;
    bool complete = true;
#define X(name) \
    p->wsi.name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(info->device, #name)); \
    complete = complete && p->wsi.name;
    USVK_PRESENTER_FUNCTIONS(X)
#undef X
    if (!complete)
        return fail(USVK_ERROR_UNSUPPORTED, "the device was created without VK_KHR_swapchain");

    const char *const noObjects = "could not create its Vulkan objects";
    uint32_t count = 0u;
    if (p->wsi.vkGetSwapchainImagesKHR(info->device, info->swapchain, &count, nullptr) != VK_SUCCESS || !count)
        return fail(USVK_ERROR_VULKAN, "could not get the images of the swapchain");
    p->images.resize(count);
    if (p->wsi.vkGetSwapchainImagesKHR(info->device, info->swapchain, &count, p->images.data()) != VK_SUCCESS)
        return fail(USVK_ERROR_VULKAN, "could not get the images of the swapchain");
    const VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    p->rendered.resize(count, VK_NULL_HANDLE);
    for (VkSemaphore &s : p->rendered)
        if (p->wsi.vkCreateSemaphore(info->device, &semaphore, nullptr, &s) != VK_SUCCESS)
            return fail(USVK_ERROR_VULKAN, noObjects);
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool.queueFamilyIndex = info->queueFamilyIndex;
    if (vkCreateCommandPool(info->device, &pool, nullptr, &p->pool) != VK_SUCCESS)
        return fail(USVK_ERROR_VULKAN, noObjects);
    VkCommandBufferAllocateInfo buffer{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, p->pool,
        VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
    const VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
    for (auto &slot : p->slots)
        if (vkAllocateCommandBuffers(info->device, &buffer, &slot.cmd) != VK_SUCCESS ||
            p->wsi.vkCreateSemaphore(info->device, &semaphore, nullptr, &slot.acquired) != VK_SUCCESS ||
            vkCreateFence(info->device, &fence, nullptr, &slot.done) != VK_SUCCESS)
            return fail(USVK_ERROR_VULKAN, noObjects);
    *outPresenter = p;
    return USVK_OK;
}

namespace {

void barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags before,
    VkAccessFlags written, VkPipelineStageFlags after, VkAccessFlags used)
{
    VkImageMemoryBarrier info{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    info.srcAccessMask = written;
    info.dstAccessMask = used;
    info.oldLayout = from;
    info.newLayout = to;
    info.srcQueueFamilyIndex = info.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    info.image = image;
    info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    vkCmdPipelineBarrier(cmd, before, after, 0u, 0u, nullptr, 0u, nullptr, 1u, &info);
}

void copyFrame(const UsVkFrameGenPresenter *p, VkCommandBuffer cmd, const UsVkFrameGenImage &from, VkImage to)
{
    const VkImageSubresourceLayers layers{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    const uint32_t width = p->info.width, height = p->info.height;
    if (from.width == width && from.height == height && withoutSrgb(from.format) == withoutSrgb(p->info.format)) {
        const VkImageCopy region{layers, {}, layers, {}, {width, height, 1u}};
        vkCmdCopyImage(cmd, from.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1u, &region);
        return;
    }
    const VkImageBlit region{layers, {{}, {int32_t(from.width), int32_t(from.height), 1}},
        layers, {{}, {int32_t(width), int32_t(height), 1}}};
    vkCmdBlitImage(cmd, from.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1u, &region, VK_FILTER_LINEAR);
}

VkResult record(const UsVkFrameGenPresenter *p, VkCommandBuffer cmd, const UsVkFrameGenPresentDesc *desc, uint32_t frame,
    uint32_t index)
{
    const UsVkFrameGenImage &from = desc->frames[frame].image;
    const VkImageLayout layout = from.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : from.layout;
    const VkImage to = p->images[index];
    constexpr VkPipelineStageFlags all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
    constexpr VkAccessFlags any = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    const VkResult result = vkBeginCommandBuffer(cmd, &begin);
    if (result != VK_SUCCESS)
        return result;
    barrier(cmd, from.image, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, all, VK_ACCESS_MEMORY_WRITE_BIT, transfer,
        VK_ACCESS_TRANSFER_READ_BIT);
    barrier(cmd, to, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, transfer, 0u, transfer,
        VK_ACCESS_TRANSFER_WRITE_BIT);
    copyFrame(p, cmd, from, to);
    barrier(cmd, from.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout, transfer, 0u, all, any);
    VkImageLayout now = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    if (desc->recordOverlay) {
        barrier(cmd, to, now, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, all, any);
        now = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        desc->recordOverlay(desc->userData, cmd, to, index, frame);
    }
    barrier(cmd, to, now, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, all, VK_ACCESS_MEMORY_WRITE_BIT, all, 0u);
    return vkEndCommandBuffer(cmd);
}

VkResult showFrame(UsVkFrameGenPresenter *p, const UsVkFrameGenPresentDesc *desc, uint32_t frame, bool *waited, double *held)
{
    const VkDevice device = p->info.device;
    auto &slot = p->slots[p->next];
    VkResult result = vkWaitForFences(device, 1u, &slot.done, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS)
        return result;
    uint32_t index = 0u;
    double before = usvkFrameGenGetTime();
    const VkResult acquired = p->wsi.vkAcquireNextImageKHR(device, p->info.swapchain, UINT64_MAX, slot.acquired,
        VK_NULL_HANDLE, &index);
    *held += usvkFrameGenGetTime() - before;
    if (acquired != VK_SUCCESS && acquired != VK_SUBOPTIMAL_KHR)
        return acquired;
    result = record(p, slot.cmd, desc, frame, index);
    if (result != VK_SUCCESS)
        return result;

    std::vector<VkSemaphore> semaphores{slot.acquired};
    std::vector<VkPipelineStageFlags> stages{VK_PIPELINE_STAGE_TRANSFER_BIT};
    if (!*waited) {
        semaphores.insert(semaphores.end(), desc->waitSemaphores, desc->waitSemaphores + desc->waitSemaphoreCount);
        stages.resize(semaphores.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = uint32_t(semaphores.size());
    submit.pWaitSemaphores = semaphores.data();
    submit.pWaitDstStageMask = stages.data();
    submit.commandBufferCount = 1u;
    submit.pCommandBuffers = &slot.cmd;
    submit.signalSemaphoreCount = 1u;
    submit.pSignalSemaphores = &p->rendered[index];
    vkResetFences(device, 1u, &slot.done);
    p->lock();
    result = vkQueueSubmit(p->info.queue, 1u, &submit, slot.done);
    p->unlock();
    if (result != VK_SUCCESS)
        return result;
    *waited = true;
    p->next = (p->next + 1u) % kSlots;

    waitUntil(desc->frames[frame].presentTime);
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1u;
    present.pWaitSemaphores = &p->rendered[index];
    present.swapchainCount = 1u;
    present.pSwapchains = &p->info.swapchain;
    present.pImageIndices = &index;
    before = usvkFrameGenGetTime();
    p->lock();
    result = p->wsi.vkQueuePresentKHR(p->info.queue, &present);
    p->unlock();
    *held += usvkFrameGenGetTime() - before;
    return result == VK_SUCCESS ? acquired : result;
}

} // namespace

extern "C" VkResult usvkFrameGenPresenterPresent(UsVkFrameGenPresenter *p, const UsVkFrameGenPresentDesc *desc,
    float *outHeldMilliseconds)
{
    if (outHeldMilliseconds)
        *outHeldMilliseconds = 0.0f;
    if (!p || !desc || (desc->frameCount && !desc->frames) || (desc->waitSemaphoreCount && !desc->waitSemaphores))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkResult result = VK_SUCCESS;
    bool waited = !desc->waitSemaphoreCount;
    double held = 0.0;
    for (uint32_t frame = 0u; frame < desc->frameCount && result >= 0; ++frame) {
        const VkResult shown = showFrame(p, desc, frame, &waited, &held);
        if (shown != VK_SUCCESS)
            result = shown;
    }
    if (!waited || desc->fence) {
        const std::vector<VkPipelineStageFlags> stages(desc->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.waitSemaphoreCount = waited ? 0u : desc->waitSemaphoreCount;
        submit.pWaitSemaphores = desc->waitSemaphores;
        submit.pWaitDstStageMask = stages.data();
        p->lock();
        const VkResult submitted = vkQueueSubmit(p->info.queue, 1u, &submit, desc->fence);
        p->unlock();
        if (submitted != VK_SUCCESS)
            result = submitted;
    }
    if (outHeldMilliseconds)
        *outHeldMilliseconds = float(held * 1e3);
    return result;
}

extern "C" void usvkFrameGenPresenterDestroy(UsVkFrameGenPresenter *p)
{
    if (!p)
        return;
    const VkDevice device = p->info.device;
    if (p->wsi.vkQueueWaitIdle) {
        p->lock();
        p->wsi.vkQueueWaitIdle(p->info.queue);
        p->unlock();
    }
    for (const VkSemaphore semaphore : p->rendered)
        p->wsi.vkDestroySemaphore(device, semaphore, nullptr);
    for (const auto &slot : p->slots) {
        if (slot.acquired)
            p->wsi.vkDestroySemaphore(device, slot.acquired, nullptr);
        vkDestroyFence(device, slot.done, nullptr);
    }
    vkDestroyCommandPool(device, p->pool, nullptr);
    delete p;
}
