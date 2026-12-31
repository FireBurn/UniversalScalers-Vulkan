// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// What stands before the public functions that reach Vulkan: it puts the caller's functions in place. See usvk_vk.cpp.
#pragma once

#include "usvk.h"
#include "usvk_vk.h"

extern "C" {
// The functions of a context, or NULL for no context.
const UsVkFunctions *usvkUpscalerGetFunctions(const UsVkUpscalerContext *context);
const UsVkFunctions *usvkFsr4GetFunctions(const UsVkFsr4Context *context);
const UsVkFunctions *usvkFrameGenGetFunctions(const UsVkFrameGenContext *context);
const UsVkFunctions *usvkFrameGenPresenterGetFunctions(const UsVkFrameGenPresenter *presenter);
const UsVkFunctions *usvkNrGetFunctions(const UsVkNrContext *context);
}

namespace usvk::entry {
bool queryDeviceCapabilities(VkPhysicalDevice physicalDevice, UsVkGpuCapabilities *outCaps);
bool queryRequiredDeviceFeatures(VkPhysicalDevice physicalDevice, UsVkRequiredDeviceFeatures *outFeatures);
UsVkResult nrQueryCapabilities(VkInstance instance, VkPhysicalDevice physicalDevice, UsVkNrCapabilities *outCapabilities);
UsVkResult upscalerCreate(const UsVkUpscalerCreateInfo *info, UsVkUpscalerContext **outContext);
UsVkResult upscalerDispatch(UsVkUpscalerContext *context, const UsVkUpscalerDispatchDesc *desc);
UsVkResult upscalerRetireFrame(UsVkUpscalerContext *context, uint64_t completedFrameIndex);
UsVkResult upscalerGetMemoryUsage(const UsVkUpscalerContext *context, uint64_t *outDeviceBytes, uint64_t *outHostBytes);
void upscalerDestroy(UsVkUpscalerContext *context);
UsVkResult fsr4Create(const UsVkFsr4CreateInfo *info, UsVkFsr4Context **outContext);
UsVkResult fsr4Dispatch(UsVkFsr4Context *context, const UsVkFsr4DispatchDesc *desc);
UsVkResult fsr4RetireFrame(UsVkFsr4Context *context, uint64_t completedFrameIndex);
UsVkResult fsr4GetMemoryUsage(const UsVkFsr4Context *context, uint64_t *outDeviceBytes, uint64_t *outHostBytes);
void fsr4Destroy(UsVkFsr4Context *context);
UsVkResult frameGenCreate(const UsVkFrameGenCreateInfo *info, UsVkFrameGenContext **outContext);
UsVkResult frameGenPrepare(UsVkFrameGenContext *context, const UsVkFrameGenPrepareDesc *desc);
UsVkResult frameGenDispatch(UsVkFrameGenContext *context, const UsVkFrameGenDispatchDesc *desc);
UsVkResult frameGenRetireFrame(UsVkFrameGenContext *context, uint64_t completedFrameIndex);
UsVkResult frameGenGetMemoryUsage(const UsVkFrameGenContext *context, uint64_t *outTotalBytes, uint64_t *outAliasableBytes);
void frameGenDestroy(UsVkFrameGenContext *context);
UsVkResult frameGenPresenterCreate(const UsVkFrameGenPresenterCreateInfo *info, UsVkFrameGenPresenter **outPresenter);
VkResult frameGenPresenterPresent(UsVkFrameGenPresenter *presenter, const UsVkFrameGenPresentDesc *desc, float *outHeldMilliseconds);
void frameGenPresenterDestroy(UsVkFrameGenPresenter *presenter);
UsVkResult nrCreate(const UsVkNrCreateInfo *info, UsVkNrContext **outContext, char *outError, uint32_t outErrorSize);
UsVkResult nrDispatch(UsVkNrContext *context, const UsVkNrDispatchDesc *desc);
float nrGetLastGpuMs(const UsVkNrContext *context);
void nrDestroy(UsVkNrContext *context);
} // namespace usvk::entry
