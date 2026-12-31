/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * NVIDIA DLSS 4.5 models L and M run natively through Vulkan. Weights and
 * shaders are converted locally from the user's own nvngx_dlss.dll and loaded
 * from dlss4_models/l and dlss4_models/m; none of them are part of this library.
 */

#ifndef USVK_DLSS45_H
#define USVK_DLSS45_H

#include "usvk_upscaler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkDlss45Context UsVkDlss45Context;

typedef enum UsVkDlss45Model {
    USVK_DLSS45_M,
    USVK_DLSS45_L
} UsVkDlss45Model;

UsVkResult usvkDlss45Create(
    const UsVkUpscalerCreateInfo *info,
    const UsVkGpuCapabilities *caps,
    UsVkDlss45Model model,
    UsVkDlss45Context **outContext,
    char *outReason,
    size_t reasonSize);

UsVkResult usvkDlss45Dispatch(UsVkDlss45Context *context, const UsVkUpscalerDispatchDesc *desc);

uint64_t usvkDlss45GetDeviceBytes(const UsVkDlss45Context *context);

void usvkDlss45Destroy(UsVkDlss45Context *context);

/* Frame setup, exposed for the unit test. */
enum { USVK_DLSS45_LAYERS = 12 };

typedef struct UsVkDlss45Layer {
    uint32_t width;
    uint32_t height;
    uint32_t shiftX;
    uint32_t shiftY;
    uint32_t groupsX;
    uint32_t groupsY;
} UsVkDlss45Layer;

/* Input layer, enc1, enc2, six middle layers, dec2, dec1 and output layer. */
void usvkDlss45GetLayers(
    UsVkExtent2D render,
    uint32_t frame,
    UsVkDlss45Layer outLayers[USVK_DLSS45_LAYERS]);

/* The models reconstruct at 1.5 times the output and filter down. */
UsVkExtent2D usvkDlss45GetReconstructionExtent(UsVkExtent2D output);

/* The first layer's weights start with the noise the features are rounded with. */
#define USVK_DLSS45_DITHER_BYTES 4096u

/* Size of one layer's weights as NGX stores them; the file pads each to 256 bytes. */
uint32_t usvkDlss45GetStoredBytes(UsVkDlss45Model model, uint32_t layer);

/* Specialization constants of shaders/dlss4/layer45.comp. */
void usvkDlss45GetLayerConstants(UsVkDlss45Model model, uint32_t layer, uint32_t outConstants[5]);

/* `packed` needs twice the stored size; returns the bytes used. `matrixRows` is that of layer45_matrix.comp, or 0 for layer45.comp. */
size_t usvkDlss45PackWeights(
    UsVkDlss45Model model,
    uint32_t matrixRows,
    const void *weights,
    void *packed,
    uint32_t outOffsets[USVK_DLSS45_LAYERS]);

#ifdef __cplusplus
}
#endif

#endif /* USVK_DLSS45_H */
