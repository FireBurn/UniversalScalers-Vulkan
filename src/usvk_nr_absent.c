/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Stands in for DLSS 5 in builds without it.
 */
#include "usvk_neural_render.h"
#include "internal/usvk_vk.h"

#include <stdio.h>
#include <string.h>

const UsVkFunctions *usvkNrGetFunctions(const UsVkNrContext *context)
{
    (void)context;
    return NULL;
}

const char *usvkNrGetTierName(UsVkNrTier tier)
{
    (void)tier;
    return "Unavailable";
}

UsVkResult usvkNrQueryCapabilities(VkInstance instance, VkPhysicalDevice physicalDevice, UsVkNrCapabilities *outCapabilities)
{
    (void)instance;
    (void)physicalDevice;
    if (outCapabilities)
        memset(outCapabilities, 0, sizeof(*outCapabilities));
    return USVK_ERROR_UNSUPPORTED;
}

UsVkResult usvkNrCreate(const UsVkNrCreateInfo *info, UsVkNrContext **outContext, char *outError, uint32_t outErrorSize)
{
    (void)info;
    if (outContext)
        *outContext = NULL;
    if (outError && outErrorSize)
        snprintf(outError, outErrorSize, "this build has no DLSS 5");
    return USVK_ERROR_UNSUPPORTED;
}

UsVkResult usvkNrDispatch(UsVkNrContext *context, const UsVkNrDispatchDesc *desc)
{
    (void)context;
    (void)desc;
    return USVK_ERROR_UNSUPPORTED;
}

UsVkNrTier usvkNrGetActiveTier(const UsVkNrContext *context)
{
    (void)context;
    return USVK_NR_TIER_AUTO;
}

void usvkNrGetModelExtent(const UsVkNrContext *context, uint32_t *outWidth, uint32_t *outHeight)
{
    (void)context;
    if (outWidth)
        *outWidth = 0;
    if (outHeight)
        *outHeight = 0;
}

float usvkNrGetLastGpuMs(const UsVkNrContext *context)
{
    (void)context;
    return 0.0f;
}

void usvkNrDestroy(UsVkNrContext *context)
{
    (void)context;
}
