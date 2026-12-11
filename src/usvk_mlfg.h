/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * AMD FSR 4.0.2 ML Frame Generation (RDNA4 FP8) internal Vulkan provider.
 */

#ifndef USVK_MLFG_H
#define USVK_MLFG_H

#include "usvk_framegen.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkMlfgContext UsVkMlfgContext;

UsVkResult usvkMlfgCreate(
    const UsVkFrameGenCreateInfo *info,
    UsVkMlfgContext **outContext);

UsVkResult usvkMlfgPrepare(
    UsVkMlfgContext *context,
    const UsVkFrameGenPrepareDesc *desc);

UsVkResult usvkMlfgDispatch(
    UsVkMlfgContext *context,
    const UsVkFrameGenDispatchDesc *desc);

UsVkResult usvkMlfgGetMemoryUsage(
    const UsVkMlfgContext *context,
    uint64_t *outTotalBytes,
    uint64_t *outAliasableBytes);

void usvkMlfgDestroy(UsVkMlfgContext *context);

#ifdef __cplusplus
}
#endif

#endif /* USVK_MLFG_H */
