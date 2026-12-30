/* Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * The system loader's functions, for callers that bring none. Left out with USVK_NO_LOADER. */
#define USVK_VK_NO_NAMES
#include "internal/usvk_vk.h"

const UsVkFunctions usvkLoaderFunctions = {
    .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
    .vkCreateInstance = vkCreateInstance,
#define USVK_VK_INSTANCE(name) .name = name,
#define USVK_VK_DEVICE(name) .name = name,
#include "internal/usvk_vk_functions.inc"
};
