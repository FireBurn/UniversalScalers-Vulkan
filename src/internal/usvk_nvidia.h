/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Changes downloaded shaders that NVIDIA's compiler gets wrong. What they calculate stays the same.
 */

#ifndef USVK_NVIDIA_H
#define USVK_NVIDIA_H

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FSR 4's packed INT8 shaders read arrays back as addresses when loops end at a number that comes from the workgroup. */
#define USVK_NVIDIA_FIX_LOOPS 1u
/* DLSS 4.5 gets 0 for the sum of the weights of every second row. */
#define USVK_NVIDIA_FIX_SUMS 2u
/* Only for finding faults: it is slow. */
#define USVK_NVIDIA_NO_OPTIMIZATION 4u

/* Set by usvk_upscale_quality to try fixes on any card. USVK_NVIDIA_BY_CARD otherwise. */
#define USVK_NVIDIA_BY_CARD ~0u
extern uint32_t usvkNvidiaFixes;

uint32_t usvkNvidiaGetFixes(uint32_t vendorId);

/* Returns a changed copy for free(), or NULL when there is nothing to change. */
uint32_t *usvkNvidiaFixShader(const uint32_t *words, size_t count, uint32_t fixes, size_t *outCount);

#ifdef __cplusplus
}
#endif

#endif /* USVK_NVIDIA_H */
