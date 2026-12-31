/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * The files that FSR 4, XeSS, DLSS and DLSS 5 need cannot be shipped with this library. This downloads the vendors' own,
 * converts them on a thread of its own, and keeps them where every game using it finds them.
 * After usvkAssetsOpen, any function here and the loader may be used from any thread, at the same time.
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
    /* Optional: folder with dlssnr_shaders, for DLSS 5. By default, that of the game's program. */
    const char *setupDir;
    /* Optional: folder where an older version of the game kept converted files. They are moved, not made again. */
    const char *adoptDir;
    /* Optional: the shared folder. By default, USVK_DATA_DIR or the usual one for a user's data, which other games use
     * too. On Android, where apps cannot share, that is no_backup/universal-scalers in the app's own data. */
    const char *dataDir;
    uint32_t reserved[14];
} UsVkAssetsInfo;

/* What one vendor's file holds. Several are given as bits: 1u << USVK_ASSET_SET_DLSS. */
typedef enum UsVkAssetSet {
    USVK_ASSET_SET_FSR4 = 0,
    USVK_ASSET_SET_FSR4_FRAMEGEN = 1,
    USVK_ASSET_SET_XESS = 2,
    USVK_ASSET_SET_XESS_FRAMEGEN = 3,
    USVK_ASSET_SET_DLSS = 4,
    USVK_ASSET_SET_DLSS_FRAMEGEN = 5,
    USVK_ASSET_SET_DLSS5 = 6,
    USVK_ASSET_SET_COUNT = 7
} UsVkAssetSet;

typedef struct UsVkAssetSetInfo {
    const char *key;        /* as the program usvk-setup calls it */
    const char *label;
    const char *host;       /* where it comes from, as the start of an address */
    const char *licenceUrl; /* NULL if the vendor does not offer the file itself: `host` has a copy, checked to be the vendor's */
    uint64_t downloadSize;  /* in bytes */
    uint32_t reserved[8];
} UsVkAssetSetInfo;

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

bool usvkAssetSetGetInfo(UsVkAssetSet set, UsVkAssetSetInfo *outInfo);
/* The sets a scaler or frame generator uses, as bits. 0: it needs no download. */
uint32_t usvkScalerGetAssetSets(UsVkScalerId scaler);
uint32_t usvkFrameGenGetAssetSets(UsVkFrameGenBackend backend);

/* The sets, as bits, that are missing, can be downloaded and that this GPU can use. NULL: any GPU.
 * For a menu: if this has a bit of usvkScalerGetAssetSets, offer that download instead of saying "unavailable". */
uint32_t usvkAssetsGetMissing(const UsVkAssets *assets, const UsVkGpuCapabilities *caps);
/* Starts getting those of `sets` that are missing, from GitHub. If a fetch is running, they come after it.
 * USVK_ERROR_UNSUPPORTED if the library was built without USVK_BUILD_SETUP; nothing counts as missing then. */
UsVkResult usvkAssetsFetchSets(UsVkAssets *assets, const UsVkGpuCapabilities *caps, uint32_t sets);

/* The same for every set. That is up to 410 MB: ask the player or tell them. */
bool usvkAssetsNeedFetch(const UsVkAssets *assets, const UsVkGpuCapabilities *caps);
UsVkResult usvkAssetsFetch(UsVkAssets *assets, const UsVkGpuCapabilities *caps);
/* Never waits. Call it until it returns no line; `outLine` gets progress for the player, one line at a time. */
UsVkFetchState usvkAssetsPoll(UsVkAssets *assets, char *outLine, uint32_t lineSize);

#ifdef __cplusplus
}
#endif

#endif /* USVK_SETUP_H */
