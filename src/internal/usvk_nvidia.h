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

/* FSR 4's packed INT8 shaders seem to run some loops only once. Give the loops a fixed end. */
#define USVK_NVIDIA_FIX_LOOPS 1u
/* DLSS 4.5 loses the second copy of a number that is put into both halves of a word. */
#define USVK_NVIDIA_FIX_COPIES 2u
/* Not known to help. They are here to find out which one does. */
#define USVK_NVIDIA_TRY_INDICES 4u   /* FSR 4: x * 4 / 4 becomes x */
#define USVK_NVIDIA_TRY_UNROLL 8u    /* FSR 4: ask for every loop to be unrolled */
#define USVK_NVIDIA_TRY_NO_UNROLL 16u /* FSR 4: ask for none to be */
#define USVK_NVIDIA_TRY_PRODUCTS 32u /* DLSS 4.5: also multiply both copies */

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
