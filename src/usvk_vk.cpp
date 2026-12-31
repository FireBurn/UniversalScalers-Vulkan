// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#define USVK_VK_NO_NAMES
#include "internal/usvk_vk.h"
#include "internal/usvk_vk_entry.hpp"

#include <cstdio>
#include <string>

namespace {

#ifdef USVK_NO_LOADER
constexpr UsVkFunctions defaults{};
#else
const UsVkFunctions &defaults = usvkLoaderFunctions;
#endif

// Vulkan 1.0 and 1.1 devices have some of these only under the name of the extension they come from.
template <class Get, class Handle>
PFN_vkVoidFunction find(Get get, Handle handle, const char *name)
{
    const PFN_vkVoidFunction function = get(handle, name);
    return function ? function : get(handle, (std::string(name) + "KHR").c_str());
}

} // namespace

#ifdef USVK_NO_LOADER
USVK_THREAD_LOCAL const UsVkFunctions *usvkVk = &defaults;
#else
USVK_THREAD_LOCAL const UsVkFunctions *usvkVk = &usvkLoaderFunctions;
#endif

bool usvkVkLoad(UsVkFunctions *out, PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
    PFN_vkGetDeviceProcAddr getDeviceProcAddr, VkDevice device)
{
    UsVkFunctions &f = *out;
    f = defaults;
    if (getInstanceProcAddr) {
        if (!instance)
            return false;
        f.vkGetInstanceProcAddr = getInstanceProcAddr;
        f.vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(getInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
#define USVK_VK_INSTANCE(name) f.name = reinterpret_cast<PFN_##name>(find(getInstanceProcAddr, instance, #name));
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_INSTANCE
        if (!getDeviceProcAddr)
            getDeviceProcAddr = f.vkGetDeviceProcAddr;
    }
    if (getDeviceProcAddr && device) {
        f.vkGetDeviceProcAddr = getDeviceProcAddr;
#define USVK_VK_DEVICE(name) f.name = reinterpret_cast<PFN_##name>(find(getDeviceProcAddr, device, #name));
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_DEVICE
    }

    bool complete = true;
#define USVK_VK_INSTANCE(name) complete = complete && f.name;
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_INSTANCE
    if (device) {
        // Only DLSS 5 uses this one, on devices that have it.
        if (!f.vkGetBufferDeviceAddress)
            f.vkGetBufferDeviceAddress = [](VkDevice, const VkBufferDeviceAddressInfo *) -> VkDeviceAddress { return 0; };
#define USVK_VK_DEVICE(name) complete = complete && f.name;
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_DEVICE
    }
    return complete;
}

// The public functions that reach Vulkan, each with the functions of its caller or its context.
namespace usvk::entry {
namespace {

constexpr char missing[] = "Vulkan functions are missing: set instance, getInstanceProcAddr and getDeviceProcAddr";

template <class Function, class... Arguments>
auto with(const UsVkFunctions *functions, Function function, Arguments... arguments)
{
    const UsVkFunctions copy = functions ? *functions : *usvkVk; // the context may be destroyed
    const UseFunctions use(copy);
    return function(arguments...);
}

// Without its functions, a complete request fails here. An incomplete one goes on to be refused for what it lacks.
template <class Info>
bool load(UsVkFunctions &functions, const Info *info)
{
    if (!info || !info->device || !info->physicalDevice) {
        functions = defaults;
        return true;
    }
    return usvkVkLoad(&functions, info->getInstanceProcAddr, info->instance, info->getDeviceProcAddr, info->device);
}

} // namespace

bool queryDeviceCapabilities(VkPhysicalDevice physicalDevice, UsVkGpuCapabilities *outCaps)
{
    return usvkQueryDeviceCapabilitiesVia(nullptr, VK_NULL_HANDLE, physicalDevice, outCaps);
}

bool queryRequiredDeviceFeatures(VkPhysicalDevice physicalDevice, UsVkRequiredDeviceFeatures *outFeatures)
{
    return usvkQueryRequiredDeviceFeaturesVia(nullptr, VK_NULL_HANDLE, physicalDevice, outFeatures);
}

UsVkResult nrQueryCapabilities(VkInstance instance, VkPhysicalDevice physicalDevice, UsVkNrCapabilities *outCapabilities)
{
    return usvkNrQueryCapabilitiesVia(nullptr, instance, physicalDevice, outCapabilities);
}

UsVkResult upscalerCreate(const UsVkUpscalerCreateInfo *info, UsVkUpscalerContext **outContext)
{
    UsVkFunctions functions;
    if (load(functions, info))
        return with(&functions, usvkUpscalerCreate, info, outContext);
    if (outContext)
        *outContext = nullptr;
    if (info->errorText && info->errorTextSize)
        std::snprintf(info->errorText, info->errorTextSize, "%s", missing);
    return USVK_ERROR_INVALID_ARGUMENT;
}

UsVkResult upscalerDispatch(UsVkUpscalerContext *context, const UsVkUpscalerDispatchDesc *desc)
{
    return with(usvkUpscalerGetFunctions(context), usvkUpscalerDispatch, context, desc);
}

UsVkResult upscalerRetireFrame(UsVkUpscalerContext *context, uint64_t completedFrameIndex)
{
    return with(usvkUpscalerGetFunctions(context), usvkUpscalerRetireFrame, context, completedFrameIndex);
}

UsVkResult upscalerGetMemoryUsage(const UsVkUpscalerContext *context, uint64_t *outDeviceBytes, uint64_t *outHostBytes)
{
    return with(usvkUpscalerGetFunctions(context), usvkUpscalerGetMemoryUsage, context, outDeviceBytes, outHostBytes);
}

void upscalerDestroy(UsVkUpscalerContext *context)
{
    with(usvkUpscalerGetFunctions(context), usvkUpscalerDestroy, context);
}

UsVkResult fsr4Create(const UsVkFsr4CreateInfo *info, UsVkFsr4Context **outContext)
{
    UsVkFunctions functions;
    if (load(functions, info))
        return with(&functions, usvkFsr4Create, info, outContext);
    if (outContext)
        *outContext = nullptr;
    return USVK_ERROR_INVALID_ARGUMENT;
}

UsVkResult fsr4Dispatch(UsVkFsr4Context *context, const UsVkFsr4DispatchDesc *desc)
{
    return with(usvkFsr4GetFunctions(context), usvkFsr4Dispatch, context, desc);
}

UsVkResult fsr4RetireFrame(UsVkFsr4Context *context, uint64_t completedFrameIndex)
{
    return with(usvkFsr4GetFunctions(context), usvkFsr4RetireFrame, context, completedFrameIndex);
}

UsVkResult fsr4GetMemoryUsage(const UsVkFsr4Context *context, uint64_t *outDeviceBytes, uint64_t *outHostBytes)
{
    return with(usvkFsr4GetFunctions(context), usvkFsr4GetMemoryUsage, context, outDeviceBytes, outHostBytes);
}

void fsr4Destroy(UsVkFsr4Context *context)
{
    with(usvkFsr4GetFunctions(context), usvkFsr4Destroy, context);
}

UsVkResult frameGenCreate(const UsVkFrameGenCreateInfo *info, UsVkFrameGenContext **outContext)
{
    UsVkFunctions functions;
    if (load(functions, info))
        return with(&functions, usvkFrameGenCreate, info, outContext);
    if (outContext)
        *outContext = nullptr;
    if (info->errorText && info->errorTextSize)
        std::snprintf(info->errorText, info->errorTextSize, "%s", missing);
    return USVK_ERROR_INVALID_ARGUMENT;
}

UsVkResult frameGenPrepare(UsVkFrameGenContext *context, const UsVkFrameGenPrepareDesc *desc)
{
    return with(usvkFrameGenGetFunctions(context), usvkFrameGenPrepare, context, desc);
}

UsVkResult frameGenDispatch(UsVkFrameGenContext *context, const UsVkFrameGenDispatchDesc *desc)
{
    return with(usvkFrameGenGetFunctions(context), usvkFrameGenDispatch, context, desc);
}

UsVkResult frameGenRetireFrame(UsVkFrameGenContext *context, uint64_t completedFrameIndex)
{
    return with(usvkFrameGenGetFunctions(context), usvkFrameGenRetireFrame, context, completedFrameIndex);
}

UsVkResult frameGenGetMemoryUsage(const UsVkFrameGenContext *context, uint64_t *outTotalBytes, uint64_t *outAliasableBytes)
{
    return with(usvkFrameGenGetFunctions(context), usvkFrameGenGetMemoryUsage, context, outTotalBytes, outAliasableBytes);
}

void frameGenDestroy(UsVkFrameGenContext *context)
{
    with(usvkFrameGenGetFunctions(context), usvkFrameGenDestroy, context);
}

UsVkResult frameGenPresenterCreate(const UsVkFrameGenPresenterCreateInfo *info, UsVkFrameGenPresenter **outPresenter)
{
    UsVkFunctions functions;
    if (load(functions, info))
        return with(&functions, usvkFrameGenPresenterCreate, info, outPresenter);
    if (outPresenter)
        *outPresenter = nullptr;
    if (info->errorText && info->errorTextSize)
        std::snprintf(info->errorText, info->errorTextSize, "%s", missing);
    return USVK_ERROR_INVALID_ARGUMENT;
}

VkResult frameGenPresenterPresent(UsVkFrameGenPresenter *presenter, const UsVkFrameGenPresentDesc *desc, float *outHeldMilliseconds)
{
    return with(usvkFrameGenPresenterGetFunctions(presenter), usvkFrameGenPresenterPresent, presenter, desc, outHeldMilliseconds);
}

void frameGenPresenterDestroy(UsVkFrameGenPresenter *presenter)
{
    with(usvkFrameGenPresenterGetFunctions(presenter), usvkFrameGenPresenterDestroy, presenter);
}

UsVkResult nrCreate(const UsVkNrCreateInfo *info, UsVkNrContext **outContext, char *outError, uint32_t outErrorSize)
{
    UsVkFunctions functions;
    if (load(functions, info))
        return with(&functions, usvkNrCreate, info, outContext, outError, outErrorSize);
    if (outContext)
        *outContext = nullptr;
    if (outError && outErrorSize)
        std::snprintf(outError, outErrorSize, "%s", missing);
    return USVK_ERROR_INVALID_ARGUMENT;
}

UsVkResult nrDispatch(UsVkNrContext *context, const UsVkNrDispatchDesc *desc)
{
    return with(usvkNrGetFunctions(context), usvkNrDispatch, context, desc);
}

float nrGetLastGpuMs(const UsVkNrContext *context)
{
    return with(usvkNrGetFunctions(context), usvkNrGetLastGpuMs, context);
}

void nrDestroy(UsVkNrContext *context)
{
    with(usvkNrGetFunctions(context), usvkNrDestroy, context);
}

} // namespace usvk::entry

using usvk::entry::missing;
using usvk::entry::with;

bool usvkQueryDeviceCapabilitiesVia(PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
    VkPhysicalDevice physicalDevice, UsVkGpuCapabilities *outCaps)
{
    UsVkFunctions functions;
    return usvkVkLoad(&functions, getInstanceProcAddr, instance, nullptr, VK_NULL_HANDLE) &&
        with(&functions, usvkQueryDeviceCapabilities, physicalDevice, outCaps);
}

bool usvkQueryRequiredDeviceFeaturesVia(PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
    VkPhysicalDevice physicalDevice, UsVkRequiredDeviceFeatures *outFeatures)
{
    UsVkFunctions functions;
    return usvkVkLoad(&functions, getInstanceProcAddr, instance, nullptr, VK_NULL_HANDLE) &&
        with(&functions, usvkQueryRequiredDeviceFeatures, physicalDevice, outFeatures);
}

UsVkResult usvkNrQueryCapabilitiesVia(PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
    VkPhysicalDevice physicalDevice, UsVkNrCapabilities *outCapabilities)
{
    UsVkFunctions functions;
    if (!usvkVkLoad(&functions, getInstanceProcAddr, instance, nullptr, VK_NULL_HANDLE)) {
        if (outCapabilities) {
            *outCapabilities = {};
            std::snprintf(outCapabilities->reason, sizeof(outCapabilities->reason), "%s", missing);
        }
        return USVK_ERROR_INVALID_ARGUMENT;
    }
    return with(&functions, usvkNrQueryCapabilities, instance, physicalDevice, outCapabilities);
}
