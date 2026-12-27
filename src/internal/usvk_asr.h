/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Arm Accuracy Super Resolution, Quality preset, as compute passes.
 */

#ifndef USVK_ASR_H
#define USVK_ASR_H

#include "usvk_upscaler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkAsrContext UsVkAsrContext;

UsVkResult usvkAsrCreate(const UsVkUpscalerCreateInfo *info, UsVkAsrContext **outContext);
UsVkResult usvkAsrDispatch(UsVkAsrContext *context, const UsVkUpscalerDispatchDesc *desc);
uint64_t usvkAsrGetDeviceBytes(const UsVkAsrContext *context);
void usvkAsrDestroy(UsVkAsrContext *context);

#ifdef __cplusplus
}
#endif

#endif /* USVK_ASR_H */
