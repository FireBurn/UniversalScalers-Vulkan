/* SPDX-License-Identifier: MIT */
#ifndef USVK_LOADER_FOLDER_H
#define USVK_LOADER_FOLDER_H

#include "usvk_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The folder on disk where a loader has a set such as "dlss_models", for code that needs paths and not bytes. */
bool usvkLoaderGetFolder(const UsVkAssetLoader *loader, const char *name, char *outPath, size_t pathSize);

#ifdef __cplusplus
}
#endif

#endif
