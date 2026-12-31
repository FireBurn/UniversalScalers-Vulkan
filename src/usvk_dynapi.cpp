// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#include "internal/usvk_dynapi.hpp"
#include "internal/usvk_replacement.hpp"
#include "internal/usvk_vk_entry.hpp"
#include "usvk_store.hpp"

#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#define USVK_EXPORT extern "C" __declspec(dllexport)
#else
#include <dlfcn.h>
#define USVK_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace usvk {
namespace {

std::filesystem::path replacement;
std::string description;

std::string versionText()
{
    return std::to_string(USVK_API_VERSION_MAJOR) + "." + std::to_string(USVK_API_VERSION_MINOR) + "." + std::to_string(USVK_API_VERSION_PATCH);
}

} // namespace

const std::filesystem::path &replacementFolder() { return replacement; }

namespace dynapi {
namespace {

struct Tables {
    CatalogTable catalog;
    VulkanTable vulkan;
};

constexpr Tables realFunctions = {{
#define USVK_FUNCTION(result, name, parameters, arguments) name##_REAL,
#define USVK_VOID(name, parameters, arguments) name##_REAL,
#define USVK_CATALOG_FUNCTIONS
#include "internal/usvk_functions.inc"
#undef USVK_CATALOG_FUNCTIONS
}, {
#define USVK_VULKAN_FUNCTIONS
#include "internal/usvk_functions.inc"
#undef USVK_VULKAN_FUNCTIONS
#undef USVK_FUNCTION
#undef USVK_VOID
}};

constexpr Tables ownFunctions = [] {
    Tables tables = realFunctions;
    tables.vulkan.usvkQueryDeviceCapabilities = entry::queryDeviceCapabilities;
    tables.vulkan.usvkQueryRequiredDeviceFeatures = entry::queryRequiredDeviceFeatures;
    tables.vulkan.usvkNrQueryCapabilities = entry::nrQueryCapabilities;
    tables.vulkan.usvkUpscalerCreate = entry::upscalerCreate;
    tables.vulkan.usvkUpscalerDispatch = entry::upscalerDispatch;
    tables.vulkan.usvkUpscalerRetireFrame = entry::upscalerRetireFrame;
    tables.vulkan.usvkUpscalerGetMemoryUsage = entry::upscalerGetMemoryUsage;
    tables.vulkan.usvkUpscalerDestroy = entry::upscalerDestroy;
    tables.vulkan.usvkFsr4Create = entry::fsr4Create;
    tables.vulkan.usvkFsr4Dispatch = entry::fsr4Dispatch;
    tables.vulkan.usvkFsr4RetireFrame = entry::fsr4RetireFrame;
    tables.vulkan.usvkFsr4GetMemoryUsage = entry::fsr4GetMemoryUsage;
    tables.vulkan.usvkFsr4Destroy = entry::fsr4Destroy;
    tables.vulkan.usvkFrameGenCreate = entry::frameGenCreate;
    tables.vulkan.usvkFrameGenPrepare = entry::frameGenPrepare;
    tables.vulkan.usvkFrameGenDispatch = entry::frameGenDispatch;
    tables.vulkan.usvkFrameGenRetireFrame = entry::frameGenRetireFrame;
    tables.vulkan.usvkFrameGenGetMemoryUsage = entry::frameGenGetMemoryUsage;
    tables.vulkan.usvkFrameGenDestroy = entry::frameGenDestroy;
    tables.vulkan.usvkFrameGenPresenterCreate = entry::frameGenPresenterCreate;
    tables.vulkan.usvkFrameGenPresenterPresent = entry::frameGenPresenterPresent;
    tables.vulkan.usvkFrameGenPresenterDestroy = entry::frameGenPresenterDestroy;
    tables.vulkan.usvkNrCreate = entry::nrCreate;
    tables.vulkan.usvkNrDispatch = entry::nrDispatch;
    tables.vulkan.usvkNrGetLastGpuMs = entry::nrGetLastGpuMs;
    tables.vulkan.usvkNrDestroy = entry::nrDestroy;
    return tables;
}();

using Entry = int (*)(uint32_t, void *, uint32_t, void *, uint32_t);

// The library stays loaded: the driver or a thread may still be in it when the program ends.
bool load(const std::filesystem::path &path, Tables &tables)
{
#ifdef _WIN32
    const HMODULE library = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    const Entry entry = library ? reinterpret_cast<Entry>(reinterpret_cast<void *>(GetProcAddress(library, "usvkDynamicEntry"))) : nullptr;
#else
    void *const library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    const Entry entry = library ? reinterpret_cast<Entry>(dlsym(library, "usvkDynamicEntry")) : nullptr;
#endif
    Tables found{};
    if (!entry || !entry(USVK_ABI_VERSION, &found.catalog, sizeof(found.catalog), &found.vulkan, sizeof(found.vulkan)))
        return false;
    tables = found;
    return true;
}

Tables choose()
{
    Tables tables = ownFunctions;
    description = versionText() + " (built in)";
    try {
#ifdef _WIN32
        const wchar_t *const wanted = _wgetenv(L"USVK_LIBRARY");
#else
        const char *const wanted = std::getenv("USVK_LIBRARY");
#endif
        std::filesystem::path path;
        // Keeps the version from being removed while this program runs.
        static store::Lock inUse;
        if (wanted && *wanted) {
            if (std::filesystem::path(wanted) == "builtin")
                return tables;
            path = std::filesystem::absolute(wanted);
        } else {
            const std::filesystem::path root = store::root();
            if (root.empty())
                return tables;
            const std::vector<store::Version> found = store::versions(root / "library" / std::to_string(USVK_ABI_VERSION), 0);
            if (found.empty() || found[0].numbers <= store::parseVersion(versionText()))
                return tables;
            path = found[0].path / store::libraryName;
            inUse = store::Lock(found[0].path / ".lock", false, true);
        }
        if (!load(path, tables))
            description = versionText() + " (built in, as " + store::text(path) + " does not work)";
    } catch (const std::exception &) {
        // An unreadable folder must not stop the game.
    }
    return tables;
}

const Tables &tables()
{
    static const Tables chosen = choose();
    return chosen;
}

} // namespace

const CatalogTable &catalog() { return tables().catalog; }
const VulkanTable &vulkan() { return tables().vulkan; }

} // namespace dynapi
} // namespace usvk

extern "C" const char *usvkGetLibraryDescription_REAL(void) { return usvk::description.c_str(); }

// Fills a game's tables with this library's functions. A game newer than this library has larger ones and is refused.
USVK_EXPORT int usvkDynamicEntry(uint32_t abi, void *catalog, uint32_t catalogSize, void *vulkan, uint32_t vulkanSize)
{
    using namespace usvk::dynapi;
    if (abi != USVK_ABI_VERSION || catalogSize > sizeof(CatalogTable) || vulkanSize > sizeof(VulkanTable))
        return 0;
    try {
        usvk::replacement = usvk::store::programFolder();
        usvk::description = usvk::versionText() + " (" + usvk::store::text(usvk::replacement) + ")";
    } catch (const std::exception &) {
        return 0;
    }
    std::memcpy(catalog, &ownFunctions.catalog, catalogSize);
    std::memcpy(vulkan, &ownFunctions.vulkan, vulkanSize);
    return 1;
}

USVK_EXPORT const char *usvkDescribeLibrary(unsigned *abi)
{
    static const std::string version = usvk::versionText();
    *abi = USVK_ABI_VERSION;
    return version.c_str();
}

extern "C" {
#define USVK_FUNCTION(result, name, parameters, arguments) \
    result name parameters { return usvk::dynapi::vulkan().name arguments; }
#define USVK_VOID(name, parameters, arguments) \
    void name parameters { usvk::dynapi::vulkan().name arguments; }
#define USVK_VULKAN_FUNCTIONS
#include "internal/usvk_functions.inc"
}
