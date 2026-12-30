/* Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * The Vulkan functions that the tests give the library. With USVK_NO_LOADER they are those of a loader opened here;
 * otherwise there are none, and the library uses the loader it is linked with. */
#ifndef USVK_TEST_LOADER_H
#define USVK_TEST_LOADER_H

#include <vulkan/vulkan.h>

#ifdef USVK_NO_LOADER
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

static inline PFN_vkGetInstanceProcAddr testInstanceProcAddr(void)
{
#ifdef _WIN32
    PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(LoadLibraryA("vulkan-1.dll"), "vkGetInstanceProcAddr");
#else
    void *library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    PFN_vkGetInstanceProcAddr get = library ? (PFN_vkGetInstanceProcAddr)dlsym(library, "vkGetInstanceProcAddr") : NULL;
#endif
    if (!get) {
        fprintf(stderr, "no Vulkan loader\n");
        exit(1);
    }
    return get;
}

static inline PFN_vkGetDeviceProcAddr testDeviceProcAddr(VkInstance instance)
{
    return (PFN_vkGetDeviceProcAddr)testInstanceProcAddr()(instance, "vkGetDeviceProcAddr");
}
#else
static inline PFN_vkGetInstanceProcAddr testInstanceProcAddr(void) { return NULL; }
static inline PFN_vkGetDeviceProcAddr testDeviceProcAddr(VkInstance instance)
{
    (void)instance;
    return NULL;
}
#endif

/* For tests that call what is behind the public functions. */
#ifdef USVK_TEST_INTERNALS
#define USVK_VK_NO_NAMES
#include "internal/usvk_vk.h"

static inline int testUseVulkan(VkInstance instance, VkDevice device)
{
    static UsVkFunctions functions;
    usvkVk = &functions;
    return usvkVkLoad(&functions, testInstanceProcAddr(), instance, testDeviceProcAddr(instance), device);
}
#endif

#endif
