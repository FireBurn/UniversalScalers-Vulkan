/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 */

#include "usvk_framegen.h"

#include <limits.h>
#include <math.h>
#include <string.h>

VkPresentModeKHR usvkFrameGenSelectPresentModeEx(
    bool frameGenerationEnabled,
    bool vsyncEnabled,
    UsVkFrameGenSyncPolicy syncPolicy,
    const VkPresentModeKHR *availableModes,
    uint32_t availableModeCount)
{
    if (vsyncEnabled)
        return VK_PRESENT_MODE_FIFO_KHR;

    if (frameGenerationEnabled) {
        if (syncPolicy == USVK_FRAMEGEN_SYNC_RELAXED_FIFO) {
            for (uint32_t i = 0; i < availableModeCount; ++i)
                if (availableModes && availableModes[i] == VK_PRESENT_MODE_FIFO_RELAXED_KHR)
                    return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        }
        return VK_PRESENT_MODE_FIFO_KHR;
    }

    for (uint32_t i = 0; i < availableModeCount; ++i)
        if (availableModes && availableModes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR)
            return VK_PRESENT_MODE_IMMEDIATE_KHR;
    return VK_PRESENT_MODE_MAILBOX_KHR;
}

VkPresentModeKHR usvkFrameGenSelectPresentMode(
    bool frameGenerationEnabled,
    bool vsyncEnabled,
    const VkPresentModeKHR *availableModes,
    uint32_t availableModeCount)
{
    return usvkFrameGenSelectPresentModeEx(
        frameGenerationEnabled, vsyncEnabled,
        USVK_FRAMEGEN_SYNC_STRICT_FIFO,
        availableModes, availableModeCount);
}

uint32_t usvkFrameGenRequiredImageCount(uint32_t minImageCount, bool frameGenerationEnabled)
{
    if (!frameGenerationEnabled)
        return minImageCount > 2u ? minImageCount : 2u;
    if (minImageCount > UINT32_MAX - 2u)
        return 0u;
    return minImageCount + 2u;
}

uint32_t usvkFrameGenRequestedImageCount(
    uint32_t minImageCount, uint32_t maxImageCount, bool frameGenerationEnabled)
{
    uint32_t requested = usvkFrameGenRequiredImageCount(minImageCount, frameGenerationEnabled);
    if (!requested)
        return 0u;
    if (maxImageCount && requested > maxImageCount)
        requested = maxImageCount;
    return requested < minImageCount ? minImageCount : requested;
}

bool usvkFrameGenValidateAcquiredPair(
    uint32_t generatedImageIndex, uint32_t realImageIndex, uint32_t swapchainImageCount)
{
    return swapchainImageCount > 1u &&
           generatedImageIndex < swapchainImageCount &&
           realImageIndex < swapchainImageCount &&
           generatedImageIndex != realImageIndex;
}

static bool acquire_succeeded(VkResult result)
{
    return result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
}

VkResult usvkFrameGenAcquirePair(
    UsVkFrameGenAcquireImageFn acquireImage,
    void *userData,
    VkSemaphore generatedAvailableSemaphore,
    VkSemaphore realAvailableSemaphore,
    uint32_t swapchainImageCount,
    UsVkFrameGenAcquiredPair *outPair)
{
    if (!outPair)
        return VK_ERROR_INITIALIZATION_FAILED;

    *outPair = (UsVkFrameGenAcquiredPair) {
        .generatedAvailableSemaphore = generatedAvailableSemaphore,
        .realAvailableSemaphore = realAvailableSemaphore,
        .generatedAcquireResult = VK_ERROR_INITIALIZATION_FAILED,
        .realAcquireResult = VK_ERROR_INITIALIZATION_FAILED,
    };
    if (!acquireImage || swapchainImageCount < 2u)
        return VK_ERROR_INITIALIZATION_FAILED;

    outPair->generatedAcquireResult = acquireImage(userData,
        generatedAvailableSemaphore, &outPair->generatedImageIndex);
    if (!acquire_succeeded(outPair->generatedAcquireResult))
        return outPair->generatedAcquireResult;
    outPair->generatedImageAcquired = true;

    outPair->realAcquireResult = acquireImage(userData,
        realAvailableSemaphore, &outPair->realImageIndex);
    if (!acquire_succeeded(outPair->realAcquireResult))
        return outPair->realAcquireResult;
    outPair->realImageAcquired = true;
    outPair->paired = usvkFrameGenValidateAcquiredPair(
        outPair->generatedImageIndex, outPair->realImageIndex, swapchainImageCount);
    if (!outPair->paired)
        return VK_ERROR_INITIALIZATION_FAILED;

    return (outPair->generatedAcquireResult == VK_SUBOPTIMAL_KHR ||
            outPair->realAcquireResult == VK_SUBOPTIMAL_KHR)
        ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;
}

const char *usvkFrameGenGetBackendName(UsVkFrameGenBackend backend)
{
    switch (backend) {
    case USVK_FRAMEGEN_BACKEND_FSR3:    return "FSR 3.1.6";
    case USVK_FRAMEGEN_BACKEND_FSR4_ML: return "FSR 4.0.2 ML";
    case USVK_FRAMEGEN_BACKEND_DLSS:    return "DLSS";
    case USVK_FRAMEGEN_BACKEND_XESS:    return "XeSS";
    default:                            return "unknown";
    }
}

uint32_t usvkFrameGenMaxMultiplier(UsVkFrameGenBackend backend)
{
    (void)backend; /* every method we have can generate at any point between two frames */
    return USVK_FRAMEGEN_MAX_SLOTS;
}

VkResult usvkFrameGenAcquireImages(
    UsVkFrameGenAcquireImageFn acquireImage,
    void *userData,
    const VkSemaphore *availableSemaphores,
    uint32_t count,
    uint32_t swapchainImageCount,
    uint32_t *outImageIndices,
    uint32_t *outAcquired)
{
    if (!outAcquired)
        return VK_ERROR_INITIALIZATION_FAILED;
    *outAcquired = 0u;
    if (!acquireImage || !availableSemaphores || !outImageIndices ||
        count == 0u || count > USVK_FRAMEGEN_MAX_SLOTS)
        return VK_ERROR_INITIALIZATION_FAILED;

    VkResult result = VK_SUCCESS;
    for (uint32_t i = 0u; i < count; ++i) {
        const VkResult acquired = acquireImage(userData, availableSemaphores[i], &outImageIndices[i]);
        if (!acquire_succeeded(acquired))
            return acquired;
        ++*outAcquired;
        if (outImageIndices[i] >= swapchainImageCount)
            return VK_ERROR_INITIALIZATION_FAILED;
        for (uint32_t j = 0u; j < i; ++j)
            if (outImageIndices[j] == outImageIndices[i])
                return VK_ERROR_INITIALIZATION_FAILED;
        if (acquired == VK_SUBOPTIMAL_KHR)
            result = VK_SUBOPTIMAL_KHR;
    }
    return result;
}

bool usvkFrameGenBuildPresentPlan(
    const UsVkFrameGenAcquiredPair *acquiredPair,
    bool interpolationDispatched,
    bool reset,
    UsVkFrameGenPresentPlan *outPlan)
{
    if (!outPlan)
        return false;
    *outPlan = (UsVkFrameGenPresentPlan) { 0 };
    if (!acquiredPair || !acquiredPair->generatedImageAcquired)
        return false;

    outPlan->slots[0] = (UsVkFrameGenPresentSlot) {
        .imageIndex = acquiredPair->generatedImageIndex,
        .imageAvailableSemaphore = acquiredPair->generatedAvailableSemaphore,
        .useInterpolatedScene = acquiredPair->paired &&
            usvkFrameGenShouldPresentGenerated(interpolationDispatched, reset),
    };
    outPlan->slotCount = 1u;

    if (!acquiredPair->paired)
        return !acquiredPair->realImageAcquired;
    if (!acquiredPair->realImageAcquired ||
        acquiredPair->generatedImageIndex == acquiredPair->realImageIndex)
        return false;

    outPlan->slots[1] = (UsVkFrameGenPresentSlot) {
        .imageIndex = acquiredPair->realImageIndex,
        .imageAvailableSemaphore = acquiredPair->realAvailableSemaphore,
        .useInterpolatedScene = false,
    };
    outPlan->slotCount = 2u;
    return true;
}

bool usvkFrameGenShouldPresentGenerated(bool interpolationDispatched, bool reset)
{
    return interpolationDispatched && !reset;
}

bool usvkFrameGenTransitionNeedsQuiescence(bool wasActive, bool isActive)
{
    return wasActive != isActive;
}

size_t usvkFrameGenRenderFinishedSemaphoreIndex(
    uint32_t imageIndex, uint32_t gpuIndex, uint32_t deviceCount)
{
    if (!deviceCount || gpuIndex >= deviceCount)
        return SIZE_MAX;
    if ((size_t)imageIndex > (SIZE_MAX - (size_t)gpuIndex) / (size_t)deviceCount)
        return SIZE_MAX;
    return (size_t)imageIndex * (size_t)deviceCount + (size_t)gpuIndex;
}

uint32_t usvkFrameGenRequiredImageCountMulti(
    uint32_t minImageCount, uint32_t multiplier, bool frameGenerationEnabled)
{
    if (!frameGenerationEnabled || multiplier <= 1u)
        return minImageCount > 2u ? minImageCount : 2u;
    if (multiplier > USVK_FRAMEGEN_MAX_SLOTS)
        multiplier = USVK_FRAMEGEN_MAX_SLOTS;
    if (minImageCount > UINT32_MAX - multiplier)
        return 0u;
    return minImageCount + multiplier;
}

uint32_t usvkFrameGenRequestedImageCountMulti(
    uint32_t minImageCount, uint32_t maxImageCount,
    uint32_t multiplier, bool frameGenerationEnabled)
{
    uint32_t requested = usvkFrameGenRequiredImageCountMulti(
        minImageCount, multiplier, frameGenerationEnabled);
    if (!requested)
        return 0u;
    if (maxImageCount && requested > maxImageCount)
        requested = maxImageCount;
    return requested < minImageCount ? minImageCount : requested;
}

bool usvkFrameGenBuildMultiPresentPlan(
    uint32_t multiplier,
    const uint32_t *acquiredImageIndices,
    const VkSemaphore *acquiredSemaphores,
    uint32_t acquiredCount,
    bool interpolationDispatched,
    bool reset,
    UsVkFrameGenMultiPresentPlan *outPlan)
{
    if (!outPlan)
        return false;
    *outPlan = (UsVkFrameGenMultiPresentPlan) { 0 };

    if (multiplier < 2u || multiplier > USVK_FRAMEGEN_MAX_SLOTS)
        return false;
    if (!acquiredImageIndices || !acquiredSemaphores || acquiredCount == 0u)
        return false;

    if (acquiredCount < multiplier) {
        outPlan->slots[0] = (UsVkFrameGenPresentSlot) {
            .imageIndex = acquiredImageIndices[0],
            .imageAvailableSemaphore = acquiredSemaphores[0],
            .useInterpolatedScene = false,
        };
        outPlan->interpolationPhases[0] = 1.0f;
        outPlan->slotCount = 1u;
        outPlan->multiplier = 1u;
        return true;
    }

    for (uint32_t i = 0u; i < multiplier; ++i) {
        for (uint32_t j = i + 1u; j < multiplier; ++j) {
            if (acquiredImageIndices[i] == acquiredImageIndices[j])
                return false;
        }
    }

    const bool shouldInterpolate =
        usvkFrameGenShouldPresentGenerated(interpolationDispatched, reset);
    for (uint32_t i = 0u; i < multiplier - 1u; ++i) {
        outPlan->slots[i] = (UsVkFrameGenPresentSlot) {
            .imageIndex = acquiredImageIndices[i],
            .imageAvailableSemaphore = acquiredSemaphores[i],
            .useInterpolatedScene = shouldInterpolate,
        };
        outPlan->interpolationPhases[i] = (float)(i + 1u) / (float)multiplier;
    }

    outPlan->slots[multiplier - 1u] = (UsVkFrameGenPresentSlot) {
        .imageIndex = acquiredImageIndices[multiplier - 1u],
        .imageAvailableSemaphore = acquiredSemaphores[multiplier - 1u],
        .useInterpolatedScene = false,
    };
    outPlan->interpolationPhases[multiplier - 1u] = 1.0f;
    outPlan->slotCount = multiplier;
    outPlan->multiplier = multiplier;
    return true;
}

static double smooth(double old, double now)
{
    return old + 0.2 * (now - old);
}

/* Frames to show per rendered frame, without a target. The limits lie apart so that it does not go back and forth. */
static uint32_t choose_count(const UsVkFrameGenPacer *p, float displayHz, uint32_t most)
{
    if (!(displayHz > 0.0f))
        return most;
    const double fits = displayHz * p->ownTime;
    uint32_t count = 1u;
    while (count < most && fits >= count + 1u - (count + 1u <= p->shown ? 0.10 : 0.03))
        ++count;
    return count;
}

static void show(UsVkFrameGenPacing *out, double time, double phase, bool generated)
{
    UsVkFrameGenPacedFrame *const frame = &out->frames[out->frameCount++];
    frame->presentTime = time;
    frame->phase = generated ? (float)fmin(fmax(phase, 0.01), 0.99) : 1.0f;
    frame->generated = generated;
    out->generatedCount += generated ? 1u : 0u;
}

/* Shows the game at an even beat, so rendered frames only when they are on it. */
static void top_up(UsVkFrameGenPacer *p, double before, double step, uint32_t most, UsVkFrameGenPacing *out)
{
    const double now = p->contentTime, interval = now - before;
    if (step * most < interval)
        step = interval / most;
    const double near = 0.05 * step;
    if (p->nextShown <= before || p->nextShown > now + step)
        p->nextShown = before + step;
    while (p->nextShown <= now + near && out->frameCount < most) {
        /* Shown an interval late, which is what the first moments after the last rendered frame need. */
        show(out, p->nextShown + interval, (p->nextShown - before) / interval, p->nextShown < now - near);
        p->nextShown += step;
    }
    if (!out->frameCount) {
        show(out, now + interval, 1.0, false);
        p->nextShown = now + step;
    }
    /* A beat that nearly meets the rendered frames drifts onto them, where nothing has to be generated. */
    const double ahead = p->nextShown - now, offset = ahead - step * round(ahead / step);
    if (fabs(offset) < 0.2 * step)
        p->nextShown -= 0.1 * offset;
}

bool usvkFrameGenPace(UsVkFrameGenPacer *p, const UsVkFrameGenPacingInfo *info, UsVkFrameGenPacing *outPacing)
{
    if (!p || !info || !outPacing)
        return false;
    UsVkFrameGenPacing out;
    memset(&out, 0, sizeof(out));

    const double since = info->frameTimeMilliseconds > 0.0f ? info->frameTimeMilliseconds * 1e-3 : info->now - p->lastTime;
    if (!p->frameCount || info->reset || !(since > 0.0) || !(since < 0.25)) {
        memset(p, 0, sizeof(*p));
        p->frameCount = p->shown = p->shownBefore = 1u;
        p->doubtTime = 15.0;
        p->lastTime = p->contentTime = info->now;
        show(&out, info->now, 1.0, false);
        *outPacing = out;
        return true;
    }
    p->lastTime = info->now;
    const double held = info->heldMilliseconds > 0.0f ? fmin(info->heldMilliseconds * 1e-3, since) : 0.0;
    const bool second = p->frameCount == 1u;
    p->frameTime = second ? since : smooth(p->frameTime, since);
    p->heldTime = second ? held : smooth(p->heldTime, held);
    if (p->frameCount < UINT32_MAX)
        p->frameCount++;

    /* Generating takes GPU time from the game. Taken for a slower game, that would call for generating yet more. */
    const double busy = fmax(p->frameTime - p->heldTime, 1e-5);
    if (p->settling) {
        if (!--p->settling && p->shown > 1u)
            p->costTime = fmax(p->shownBefore > 1u
                ? (busy - p->stepTime) / ((double)p->shown - p->shownBefore) * (p->shown - 1u)
                : busy - p->ownTime, 0.0);
    } else {
        /* The game may have slowed down by itself while that was measured. Less and less cost is assumed, until one more
         * frame is tried, which measures it again. */
        p->costTime -= p->costTime * fmin(p->frameTime / p->doubtTime, 1.0);
    }
    if (!p->settling)
        p->ownTime = fmax(busy - p->costTime, 1e-5);

    /* An even clock from uneven arrivals. */
    const double before = p->contentTime, late = info->now - (before + p->frameTime);
    p->contentTime = fabs(late) > 0.5 * p->frameTime ? info->now : before + p->frameTime + 0.1 * late;
    const double interval = fmax(p->contentTime - before, 1e-5);

    const bool active = p->shown > 1u;
    const uint32_t most = info->multiplier && info->multiplier < USVK_FRAMEGEN_MAX_SLOTS
        ? info->multiplier : USVK_FRAMEGEN_MAX_SLOTS;
    const double fps = 1.0 / p->ownTime;
    double target = info->targetFps > 0.0f ? info->targetFps : 0.0;
    if (target > 0.0 && info->displayHz > 0.0f)
        target = fmin(target, info->displayHz);
    if (!p->settling) {
        /* The first frames say too little about the game. */
        const bool wanted = p->frameCount > 4u && (target > 0.0 || info->multiplier > 1u) &&
            (!(info->minFps > 0.0f) || fps >= info->minFps * (active ? 1.0 : 1.05)) &&
            (!(target > 0.0) || fps < target * (active ? 0.98 : 0.94));
        const uint32_t shown = !wanted ? 1u : target > 0.0 ? 2u : choose_count(p, info->displayHz, most);
        if (shown != p->shown) {
            if (shown < p->shown && p->shownBefore > 1u && p->shownBefore < p->shown)
                p->doubtTime = fmin(p->doubtTime * 2.0, 600.0);
            p->shownBefore = p->shown;
            p->stepTime = busy;
            p->settling = 24u;
            p->nextShown = 0.0;
            if (shown == 1u)
                p->costTime = 0.0;
        }
        p->shown = shown;
    }

    if (p->shown == 1u)
        show(&out, info->now, 1.0, false);
    else if (target > 0.0)
        top_up(p, before, 1.0 / target, most, &out);
    else
        for (uint32_t i = 1u; i <= p->shown; ++i)
            show(&out, p->contentTime + interval * (i - 1u) / p->shown, (double)i / p->shown, i < p->shown);
    *outPacing = out;
    return true;
}
