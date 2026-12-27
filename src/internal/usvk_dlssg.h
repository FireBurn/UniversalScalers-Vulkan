/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * NVIDIA DLSS Frame Generation, Lite model, run natively through Vulkan. The
 * weights and the image shaders are converted locally from the user's own
 * nvngx_dlssg.dll and loaded from dlssg_models/lite; none are part of this library.
 */

#ifndef USVK_DLSSG_H
#define USVK_DLSSG_H

#include "usvk_framegen.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkDlssgContext UsVkDlssgContext;

#define USVK_DLSSG_ASSET_DIR "dlssg_models/lite/"

UsVkResult usvkDlssgCreate(const UsVkFrameGenCreateInfo *info, UsVkDlssgContext **outContext);
UsVkResult usvkDlssgPrepare(UsVkDlssgContext *context, const UsVkFrameGenPrepareDesc *desc);
UsVkResult usvkDlssgDispatch(UsVkDlssgContext *context, const UsVkFrameGenDispatchDesc *desc);
uint64_t usvkDlssgGetDeviceBytes(const UsVkDlssgContext *context);
void usvkDlssgDestroy(UsVkDlssgContext *context);

/* Frame setup, exposed for the unit test. */
typedef struct UsVkDlssgLayout {
    UsVkExtent2D motion;     /* half the display size, rounded up */
    UsVkExtent2D colour;     /* what the network's colour inputs are reduced to */
    UsVkExtent2D tensor;     /* padded network grid */
    uint32_t colourDivisor;  /* 2 up to 1440p and 4 above */
    uint32_t padding[4];     /* left, right, top, bottom */
    uint32_t levels;         /* bits needed for the longer side of the motion grid */
} UsVkDlssgLayout;

bool usvkDlssgGetLayout(uint32_t displayWidth, uint32_t displayHeight, UsVkDlssgLayout *outLayout);

#define USVK_DLSSG_WEIGHT_BYTES 1920768u

#ifdef __cplusplus
}
#endif

#endif /* USVK_DLSSG_H */
