/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * The files that FSR 4, XeSS, DLSS and DLSS 5 need cannot be shipped with this library. This downloads the vendors' own,
 * converts them in the background with the usvk-setup program, and keeps them where every game using it finds them.
 * It must be used from one thread.
 */

#ifndef USVK_SETUP_H
#define USVK_SETUP_H

#include "usvk_capabilities.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkAssets UsVkAssets;

/* Paths here are in the encoding that fopen takes. */

typedef struct UsVkAssetsInfo {
    /* Short name of the game, for the list of who uses what. */
    const char *application;
    /* Optional: files the game has itself, used for sets that are not in the shared folder. */
    const UsVkAssetLoader *ownFiles;
    /* Optional: folder of the usvk-setup program. By default, that of the game's program. */
    const char *setupDir;
    /* Optional: folder where an older version of the game kept converted files. They are moved, not made again. */
    const char *adoptDir;
    uint32_t reserved[16];
} UsVkAssetsInfo;

typedef enum UsVkFetchState {
    USVK_FETCH_IDLE = 0,
    USVK_FETCH_RUNNING = 1,
    /* These two are reported once. In both, look again at what is installed: some of it may be new. */
    USVK_FETCH_DONE = 2,
    USVK_FETCH_FAILED = 3
} UsVkFetchState;

UsVkResult usvkAssetsOpen(const UsVkAssetsInfo *info, UsVkAssets **outAssets);
/* Also stops a running fetch. The loader must no longer be in use. */
void usvkAssetsClose(UsVkAssets *assets);

/* For every assetLoader member and usvkProbeInstalledAssets. Valid until usvkAssetsClose. */
const UsVkAssetLoader *usvkAssetsGetLoader(const UsVkAssets *assets);
/* The shared folder of a set, such as "dlss_models" for UsVkNrCreateInfo::modelDir. NULL if it is not there. */
const char *usvkAssetsGetFolder(const UsVkAssets *assets, const char *name);

/* Whether anything is missing that can be downloaded and that this GPU can use. NULL: any GPU. */
bool usvkAssetsNeedFetch(const UsVkAssets *assets, const UsVkGpuCapabilities *caps);
/* Starts getting that: up to 410 MB, from GitHub. Ask the player or tell them. */
UsVkResult usvkAssetsFetch(UsVkAssets *assets, const UsVkGpuCapabilities *caps);
/* Never waits. Call it until it returns no line; `outLine` gets progress for the player, one line at a time. */
UsVkFetchState usvkAssetsPoll(UsVkAssets *assets, char *outLine, uint32_t lineSize);

#ifdef __cplusplus
}
#endif

#endif /* USVK_SETUP_H */
