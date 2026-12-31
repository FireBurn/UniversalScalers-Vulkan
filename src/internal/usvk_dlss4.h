/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * NVIDIA DLSS 4 model K run natively through Vulkan. The weights and the input
 * and output shaders are converted locally from the user's own nvngx_dlss.dll
 * and loaded from dlss4_models/k; none of them are part of this library.
 */

#ifndef USVK_DLSS4_H
#define USVK_DLSS4_H

#include "usvk_upscaler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkDlss4Context UsVkDlss4Context;

#define USVK_DLSS4_ASSET_DIR "dlss4_models/k/"

UsVkResult usvkDlss4Create(
    const UsVkUpscalerCreateInfo *info,
    const UsVkGpuCapabilities *caps,
    UsVkDlss4Context **outContext,
    char *outReason,
    size_t reasonSize);

UsVkResult usvkDlss4Dispatch(UsVkDlss4Context *context, const UsVkUpscalerDispatchDesc *desc);

uint64_t usvkDlss4GetDeviceBytes(const UsVkDlss4Context *context);

void usvkDlss4Destroy(UsVkDlss4Context *context);

/* Frame setup, exposed for the unit test. */
enum { USVK_DLSS4_LAYERS = 11 };

typedef struct UsVkDlss4Layer {
    uint32_t width;
    uint32_t height;
    uint32_t shiftX;
    uint32_t shiftY;
    uint32_t groupsX;
    uint32_t groupsY;
} UsVkDlss4Layer;

void usvkDlss4GetLayers(
    UsVkExtent2D output,
    uint32_t frame,
    UsVkDlss4Layer outLayers[USVK_DLSS4_LAYERS]);

/* Weights as NGX lays them out, and rearranged for the library's own layer shader. */
#define USVK_DLSS4_WEIGHT_BYTES 3545824u
extern const uint32_t usvkDlss4WeightOffsets[USVK_DLSS4_LAYERS];

/* Specialisation constants 0 to 5 of shaders/dlss4/layer.comp and layer_matrix.comp. */
void usvkDlss4GetLayerConstants(uint32_t layer, uint32_t outConstants[6]);

/* For layer_matrix.comp with matrices of `matrixRows`, or layer.comp with 0. `packed` needs USVK_DLSS4_WEIGHT_BYTES of space; returns the bytes used. */
size_t usvkDlss4PackWeights(uint32_t matrixRows, const void *weights, void *packed, uint32_t outOffsets[USVK_DLSS4_LAYERS]);

uint32_t usvkDlss4GetReconstructionTable(UsVkExtent2D render, UsVkExtent2D output);

#ifdef __cplusplus
}
#endif

#endif /* USVK_DLSS4_H */
