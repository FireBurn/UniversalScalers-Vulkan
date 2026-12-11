/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * AMD FSR 4.0.2 ML Frame Generation (mlfi_4k / mlfi_8k) tensor sizing
 * and 191-pass compute dispatch schedule.
 */

#ifndef USVK_MLFG_SCHEDULE_H
#define USVK_MLFG_SCHEDULE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define USVK_MLFG_TENSOR_COUNT 92u
#define USVK_MLFG_PASS_COUNT   191u

#define USVK_MLFG_SCRATCH_BYTES_4K 0x37B1240ull  /* 58,397,248 bytes */
#define USVK_MLFG_SCRATCH_BYTES_8K 0xDE202C0ull  /* 232,915,648 bytes */
#define USVK_MLFG_INIT_BYTES       0x0A29D80ull  /* 10,657,152 bytes */

typedef struct UsVkMlfgPassDispatch {
    uint32_t gx;
    uint32_t gy;
    uint32_t gz;
    uint32_t sync_barrier;
} UsVkMlfgPassDispatch;

typedef struct UsVkMlfgSchedule {
    uint32_t tensorSizes[USVK_MLFG_TENSOR_COUNT][4];
    UsVkMlfgPassDispatch passes[USVK_MLFG_PASS_COUNT];
    uint64_t scratchBufferSize;
} UsVkMlfgSchedule;

void usvkMlfgComputeSchedule(
    uint32_t displayWidth,
    uint32_t displayHeight,
    bool use8k,
    UsVkMlfgSchedule *outSchedule);

#ifdef __cplusplus
}
#endif

#endif /* USVK_MLFG_SCHEDULE_H */
