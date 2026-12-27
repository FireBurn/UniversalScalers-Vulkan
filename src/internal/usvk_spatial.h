/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Single-frame scalers: AMD FSR 1 and Qualcomm SGSR 1.
 */

#ifndef USVK_SPATIAL_H
#define USVK_SPATIAL_H

#include "usvk_upscaler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkSpatialContext UsVkSpatialContext;

/* info->scaler picks USVK_SCALER_FSR1 or USVK_SCALER_SGSR1. */
UsVkResult usvkSpatialCreate(const UsVkUpscalerCreateInfo *info, UsVkSpatialContext **outContext);
UsVkResult usvkSpatialDispatch(UsVkSpatialContext *context, const UsVkUpscalerDispatchDesc *desc);
uint64_t usvkSpatialGetDeviceBytes(const UsVkSpatialContext *context);
void usvkSpatialDestroy(UsVkSpatialContext *context);

#ifdef __cplusplus
}
#endif

#endif /* USVK_SPATIAL_H */
