/* Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT */
#ifndef USVK_FRAMEGEN_ERROR_H
#define USVK_FRAMEGEN_ERROR_H

#include "usvk_framegen.h"

#include <stdio.h>

/* Keeps the first reason, which is the most precise. Without errorText it goes to stderr. */
static inline void usvkFrameGenSetError(const UsVkFrameGenCreateInfo *info, const char *reason)
{
    if (!info->errorText || !info->errorTextSize)
        fprintf(stderr, "%s frame generation: %s\n", usvkFrameGenGetBackendName(info->backend), reason);
    else if (!info->errorText[0])
        snprintf(info->errorText, info->errorTextSize, "%s", reason);
}

#endif
