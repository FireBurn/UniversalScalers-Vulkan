// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#include "internal/usvk_loader_folder.h"
#include "usvk_setup.h"
#include "internal/usvk_replacement.hpp"
#include "usvk_store.hpp"

#ifndef USVK_NO_SETUP
#include "setup/setup.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace store = usvk::store;
namespace fs = std::filesystem;

struct UsVkAssets {
    std::string application;
    bool hasOwn = false;
    UsVkAssetLoader own = {}, loader = {};
    fs::path root, setupDir, adoptDir;
    // Taken in this order if both are. A set's folder never changes once it is there.
    std::mutex fetchLock;
    mutable std::mutex setsLock;
    struct {
        store::Lock lock;
        fs::path folder;
        std::string name; // as fopen takes it; empty if that is impossible
    } sets[store::setCount];

    std::thread worker; // while a fetch has not been reported as ended
    std::atomic<bool> stop{false};
    bool finished = false, failed = false;
    uint32_t wanted = 0; // sets, as bits
    std::deque<std::string> lines;
};

namespace {

// Something every converted copy of a set has.
constexpr const char *probes[] = {
    "fsr4_shaders/fsr4_model_412_i8_2_quality_1080_pre.spv",
    "fsr4_mlfg_shaders/mlfi_4k_pass190.spv",
    "xess/xess-quality-1.xessvk",
    "xefg_models/weights.bin",
    "dlss4_models/k/weights.bin",
    "dlssg_models/lite/weights.bin",
    "dlss_models/CC_SILVER_AARDWOLD.bin",
};
static_assert(sizeof(probes) / sizeof(probes[0]) == store::setCount && store::setCount == USVK_ASSET_SET_COUNT);

// The path of a file of a set in the shared folder. Empty if it is not from one that is there.
fs::path sharedPath(const UsVkAssets &assets, const char *relative)
{
    const char *slash = std::strchr(relative, '/');
    if (!slash)
        return {};
    const std::lock_guard<std::mutex> hold(assets.setsLock);
    for (size_t i = 0; i < store::setCount; ++i)
        if (!assets.sets[i].folder.empty() && !std::strncmp(relative, store::sets[i].folder, size_t(slash - relative)) &&
            !store::sets[i].folder[slash - relative])
            return assets.sets[i].folder / (slash + 1);
    return {};
}

std::FILE *openFile(const fs::path &path)
{
#ifdef _WIN32
    return _wfopen(path.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

bool readBinary(void *user, const char *relative, uint8_t **bytes, size_t *size)
{
    const UsVkAssets &assets = *static_cast<const UsVkAssets *>(user);
    const fs::path path = sharedPath(assets, relative);
    if (path.empty()) {
        uint8_t *found = nullptr;
        // Copied, so that there is one way to free.
        if (!assets.hasOwn || !usvkAssetLoaderReadBinary(&assets.own, relative, &found, size))
            return false;
        *bytes = static_cast<uint8_t *>(std::malloc(*size ? *size : 1));
        if (*bytes)
            std::memcpy(*bytes, found, *size);
        usvkAssetLoaderFreeBinary(&assets.own, found);
        return *bytes != nullptr;
    }
    std::FILE *file = openFile(path);
    if (!file)
        return false;
    std::error_code error;
    const uintmax_t length = fs::file_size(path, error);
    uint8_t *data = error || !length || length > SIZE_MAX ? nullptr : static_cast<uint8_t *>(std::malloc(size_t(length)));
    if (data && std::fread(data, 1, size_t(length), file) != length) {
        std::free(data);
        data = nullptr;
    }
    std::fclose(file);
    if (!data)
        return false;
    *bytes = data;
    *size = size_t(length);
    return true;
}

void freeBinary(void *, uint8_t *bytes) { std::free(bytes); }

bool fileExists(void *user, const char *relative)
{
    const UsVkAssets &assets = *static_cast<const UsVkAssets *>(user);
    const fs::path path = sharedPath(assets, relative);
    if (path.empty())
        return assets.hasOwn && usvkAssetLoaderFileExists(&assets.own, relative);
    std::error_code error;
    return fs::is_regular_file(path, error);
}

// Only one thread calls this at a time. It reads folders without holding the lock, which a game's frame may wait for.
void takeIntoUse(UsVkAssets &assets)
{
    for (size_t i = 0; i < store::setCount; ++i) {
        if (!assets.sets[i].folder.empty())
            continue;
        store::Lock lock;
        fs::path folder = store::use(assets.root, store::sets[i], assets.application, lock);
        std::string name;
        try {
            name = folder.string();
        } catch (const std::exception &) {
        }
        const std::lock_guard<std::mutex> hold(assets.setsLock);
        assets.sets[i].lock = std::move(lock);
        assets.sets[i].folder = std::move(folder);
        assets.sets[i].name = std::move(name);
    }
}

bool isMissing(const UsVkAssets &assets, size_t i, const UsVkGpuCapabilities *caps)
{
    const bool usable[] = {!caps || caps->supportsFsr4Navi2 || caps->supportsFsr4Lite || caps->supportsFsr4Rdna3 || caps->supportsFsr4Fp8,
                           !caps || caps->supportsFsr4Mlfg, !caps || caps->supportsXessDp4a, !caps || caps->supportsXessFrameGen,
                           !caps || caps->supportsDlss4, !caps || caps->supportsDlssFrameGen,
                           !caps || caps->supportsDlssNrWave32};
    static_assert(sizeof(usable) == store::setCount);
    std::error_code error;
    {
        const std::lock_guard<std::mutex> hold(assets.setsLock);
        if (!assets.sets[i].folder.empty())
            return false;
    }
    return usable[i] &&
           (!fileExists(const_cast<UsVkAssets *>(&assets), probes[i]) ||
            (!assets.adoptDir.empty() && fs::is_directory(assets.adoptDir / store::sets[i].folder, error)));
}

#ifdef USVK_NO_SETUP
constexpr bool canFetch = false;
#else
constexpr bool canFetch = true;

void work(UsVkAssets *assets)
try {
    const usvk::setup::WorkerThread worker(&assets->stop);
    usvk::setup::Job job;
    job.root = assets->root;
    job.adopt = assets->adoptDir;
    job.say = [&](const std::string &line) {
        const std::lock_guard<std::mutex> hold(assets->fetchLock);
        assets->lines.push_back(line);
    };
    bool failed = false;
    try {
        usvk::setup::clean(job); // makes room first
        for (;;) {
            size_t next = 0;
            {
                const std::lock_guard<std::mutex> hold(assets->fetchLock);
                while (next < store::setCount && !(assets->wanted >> next & 1u))
                    ++next;
            }
            if (next < store::setCount) {
                usvk::setup::endIfStopped();
                failed = !usvk::setup::fetchSet(job, store::sets[next]) || failed;
                takeIntoUse(*assets);
            } else {
                usvk::setup::clean(job);
            }
            const std::lock_guard<std::mutex> hold(assets->fetchLock);
            if (next < store::setCount)
                assets->wanted &= ~(1u << next);
            else if (!assets->wanted) { // none was added since
                assets->failed = failed;
                assets->finished = true;
                return;
            }
        }
    } catch (const std::exception &) {
        const std::lock_guard<std::mutex> hold(assets->fetchLock);
        assets->wanted = 0;
        assets->failed = assets->finished = true;
    }
} catch (...) { // no memory left even for that: usvkAssetsPoll keeps saying that it runs
}
#endif

} // namespace

UsVkResult usvkAssetsOpen(const UsVkAssetsInfo *info, UsVkAssets **outAssets)
try {
    if (!info || !outAssets)
        return USVK_ERROR_INVALID_ARGUMENT;
    *outAssets = nullptr;
    UsVkAssets *assets = new UsVkAssets;
    try {
        assets->application = info->application ? info->application : "";
        if (info->ownFiles) {
            assets->hasOwn = true;
            assets->own = *info->ownFiles;
            if (assets->own.userData == info->ownFiles) // as usvkAssetLoaderInitDirectory makes them
                assets->own.userData = &assets->own;
        }
        assets->root = info->dataDir && info->dataDir[0] ? fs::path(info->dataDir) : store::root();
        assets->setupDir = info->setupDir ? info->setupDir : "";
        assets->adoptDir = info->adoptDir ? info->adoptDir : "";
        takeIntoUse(*assets);
    } catch (...) {
        delete assets;
        throw;
    }
    assets->loader.userData = assets;
    assets->loader.readBinary = readBinary;
    assets->loader.freeBinary = freeBinary;
    assets->loader.fileExists = fileExists;
    *outAssets = assets;
    return USVK_OK;
} catch (const std::bad_alloc &) {
    return USVK_ERROR_OUT_OF_MEMORY;
} catch (const std::exception &) {
    return USVK_ERROR_IO;
}

void usvkAssetsClose(UsVkAssets *assets)
{
    if (!assets)
        return;
    assets->stop = true;
    if (assets->worker.joinable())
        assets->worker.join();
    delete assets;
}

const UsVkAssetLoader *usvkAssetsGetLoader(const UsVkAssets *assets) { return assets ? &assets->loader : nullptr; }

bool usvkLoaderGetFolder(const UsVkAssetLoader *loader, const char *name, char *outPath, size_t pathSize)
try {
    if (!loader)
        return false;
    fs::path places[3];
    if (loader->readBinary == readBinary) {
        const UsVkAssets &assets = *static_cast<const UsVkAssets *>(loader->userData);
        if (const char *shared = usvkAssetsGetFolder(&assets, name))
            places[0] = shared;
        if (assets.hasOwn && assets.own.rootDir[0])
            places[1] = fs::path(assets.own.rootDir) / name;
        if (!assets.setupDir.empty())
            places[2] = assets.setupDir / name;
    } else if (loader->rootDir[0])
        places[0] = fs::path(loader->rootDir) / name;
    std::error_code error;
    for (const fs::path &place : places)
        if (!place.empty() && fs::is_directory(place, error)) {
            const std::string text = place.string();
            if (text.size() >= pathSize)
                return false;
            std::memcpy(outPath, text.c_str(), text.size() + 1);
            return true;
        }
    return false;
} catch (const std::exception &) {
    return false;
}

const char *usvkAssetsGetFolder(const UsVkAssets *assets, const char *name)
{
    if (!assets || !name)
        return nullptr;
    const std::lock_guard<std::mutex> hold(assets->setsLock);
    for (size_t i = 0; i < store::setCount; ++i)
        if (!std::strcmp(store::sets[i].folder, name) && !assets->sets[i].name.empty())
            return assets->sets[i].name.c_str();
    return nullptr;
}

bool usvkAssetSetGetInfo(UsVkAssetSet set, UsVkAssetSetInfo *outInfo)
{
    if (unsigned(set) >= store::setCount || !outInfo)
        return false;
    const store::Set &from = store::sets[set];
    *outInfo = {};
    outInfo->key = from.name;
    outInfo->label = from.label;
    outInfo->host = from.host;
    outInfo->licenceUrl = from.licence;
    outInfo->downloadSize = from.size;
    return true;
}

uint32_t usvkScalerGetAssetSets(UsVkScalerId scaler)
{
    switch (scaler) {
    case USVK_SCALER_AUTO: // which prefers FSR 4
    case USVK_SCALER_FSR4: return 1u << USVK_ASSET_SET_FSR4;
    case USVK_SCALER_XESS: return 1u << USVK_ASSET_SET_XESS;
    case USVK_SCALER_DLSS: return 1u << USVK_ASSET_SET_DLSS;
    case USVK_SCALER_DLSS5: return 1u << USVK_ASSET_SET_DLSS5;
    default: return 0u;
    }
}

uint32_t usvkFrameGenGetAssetSets(UsVkFrameGenBackend backend)
{
    switch (backend) {
    case USVK_FRAMEGEN_BACKEND_FSR4_ML: return 1u << USVK_ASSET_SET_FSR4_FRAMEGEN;
    case USVK_FRAMEGEN_BACKEND_XESS: return 1u << USVK_ASSET_SET_XESS_FRAMEGEN;
    case USVK_FRAMEGEN_BACKEND_DLSS: return 1u << USVK_ASSET_SET_DLSS_FRAMEGEN;
    default: return 0u;
    }
}

uint32_t usvkAssetsGetMissing(const UsVkAssets *assets, const UsVkGpuCapabilities *caps)
try {
    uint32_t missing = 0;
    for (size_t i = 0; canFetch && assets && i < store::setCount; ++i)
        if (isMissing(*assets, i, caps))
            missing |= 1u << i;
    return missing;
} catch (const std::exception &) {
    return 0;
}

bool usvkAssetsNeedFetch(const UsVkAssets *assets, const UsVkGpuCapabilities *caps) { return usvkAssetsGetMissing(assets, caps) != 0; }

UsVkResult usvkAssetsFetch(UsVkAssets *assets, const UsVkGpuCapabilities *caps) { return usvkAssetsFetchSets(assets, caps, ~0u); }

UsVkResult usvkAssetsFetchSets(UsVkAssets *assets, const UsVkGpuCapabilities *caps, uint32_t sets)
try {
    if (!assets)
        return USVK_ERROR_INVALID_ARGUMENT;
#ifdef USVK_NO_SETUP
    (void)caps, (void)sets;
    return USVK_ERROR_UNSUPPORTED;
#else
    if (assets->root.empty())
        return USVK_ERROR_IO;
    const std::lock_guard<std::mutex> hold(assets->fetchLock);
    sets &= usvkAssetsGetMissing(assets, caps);
    if (!sets)
        return USVK_OK;
    if (assets->worker.joinable() && !assets->finished) {
        assets->wanted |= sets;
        return USVK_OK;
    }
    if (assets->worker.joinable()) // ended, and not reported yet
        assets->worker.join();
    assets->finished = false;
    assets->wanted = sets;
    assets->worker = std::thread(work, assets);
    return USVK_OK;
#endif
} catch (const std::exception &) {
    return USVK_ERROR_IO;
}

UsVkFetchState usvkAssetsPoll(UsVkAssets *assets, char *outLine, uint32_t lineSize)
{
    if (outLine && lineSize)
        outLine[0] = 0;
    if (!assets)
        return USVK_FETCH_IDLE;
    // The other thread has a low priority and may be stopped while it holds this. A game's frame should not wait for it.
    const std::unique_lock<std::mutex> hold(assets->fetchLock, std::try_to_lock);
    if (!hold)
        return USVK_FETCH_RUNNING;
    if (!assets->lines.empty()) {
        const std::string &line = assets->lines.front();
        if (outLine && lineSize) {
            const size_t size = std::min<size_t>(line.size(), lineSize - 1);
            std::memcpy(outLine, line.data(), size);
            outLine[size] = 0;
        }
        assets->lines.pop_front();
        return USVK_FETCH_RUNNING;
    }
    if (!assets->worker.joinable())
        return USVK_FETCH_IDLE;
    if (!assets->finished)
        return USVK_FETCH_RUNNING;
    assets->worker.join();
    return assets->failed ? USVK_FETCH_FAILED : USVK_FETCH_DONE;
}
