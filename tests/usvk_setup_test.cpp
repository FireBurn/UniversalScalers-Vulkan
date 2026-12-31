// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// The shared folder, the setup interface and the replacement of a built-in library. Runs itself as several "games".
#include "usvk.h"
#ifndef USVK_NO_SETUP
#include "setup/setup.hpp"
#endif
#include "usvk_store.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <chrono>
#include <random>
#include <string>
#include <thread>

namespace fs = std::filesystem;
namespace store = usvk::store;

#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            return 1; \
        } \
    } while (0)

// Games are built with these sizes: raise USVK_ABI_VERSION if one has to change. New members use up `reserved`.
static_assert(USVK_ABI_VERSION == 1);
static_assert(sizeof(void *) != 8 ||
              (sizeof(UsVkGpuCapabilities) == 492 && sizeof(UsVkInstalledAssets) == 84 && sizeof(UsVkChoiceAvailability) == 131 &&
               sizeof(UsVkUpscalerCreateInfo) == 184 && sizeof(UsVkUpscalerDispatchDesc) == 432 && sizeof(UsVkUpscalerStatus) == 248 &&
               sizeof(UsVkFrameGenCreateInfo) == 120 && sizeof(UsVkFrameGenPrepareDesc) == 288 && sizeof(UsVkFrameGenDispatchDesc) == 248 &&
               sizeof(UsVkNrCreateInfo) == 152 && sizeof(UsVkNrDispatchDesc) == 200 && sizeof(UsVkFsr4CreateInfo) == 144 &&
               sizeof(UsVkFsr4DispatchDesc) == 424 && sizeof(UsVkAssetLoader) == 544 && sizeof(UsVkAssetsInfo) == 96));

static void setEnvironment(const char *name, const std::string &value)
{
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

static void write(const fs::path &path, const std::string &text)
{
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

static void makeOld(const fs::path &folder)
{
    fs::last_write_time(folder, fs::file_time_type::clock::now() - std::chrono::hours(24 * 100));
}

static int run(const std::string &program, const std::string &argument)
{
#ifdef _WIN32
    return std::system(("\"\"" + program + "\" " + argument + "\"").c_str());
#else
    return std::system(("'" + program + "' " + argument).c_str());
#endif
}

static int testStore(const fs::path &root)
{
    const std::string abi = std::to_string(USVK_ABI_VERSION);
    CHECK(store::parseVersion("310.10.2") > store::parseVersion("310.9.16"));
    CHECK(store::parseVersion("2.1") < store::parseVersion("2.1.1"));
    CHECK(store::parseVersion("1.x").empty() && store::parseVersion(".work-12").empty());

    const store::Set &set = store::sets[0];
    const fs::path folder = store::setFolder(root, set);
    store::Lock lock;
    CHECK(store::use(root, set, "game", lock).empty() && !lock);
    write(folder / "4.1.2-1" / "a", "old");
    write(folder / "4.10.0-1" / "a", "new");
    write(folder / "4.0.0-9" / "a", "for another library");
    write(folder / ".work-1" / "a", "interrupted");
    write(folder / "notes" / "a", "not ours");
    CHECK(store::use(root, set, "my game/1", lock) == folder / "4.10.0-1" && lock);
    CHECK(fs::exists(folder / "4.10.0-1" / ".used-by" / "my_game_1"));

    // A version in use stays, and so does one in another format that was used lately.
    store::Lock old(folder / "4.1.2-1" / ".lock", false, false);
    CHECK(old && !store::Lock(folder / "4.1.2-1" / ".lock", true, false));
    CHECK(store::clean(root, abi).size() == 1 && !fs::exists(folder / ".work-1"));
    CHECK(fs::exists(folder / "4.1.2-1" / "a") && fs::exists(folder / "4.0.0-9") && fs::exists(folder / "notes"));
    old = store::Lock();
    makeOld(folder / "4.0.0-9");
    CHECK(store::clean(root, abi).size() == 2);
    CHECK(!fs::exists(folder / "4.1.2-1") && !fs::exists(folder / "4.0.0-9") && fs::exists(folder / "4.10.0-1" / "a"));
    return 0;
}

static int testAssets(const fs::path &root, const fs::path &own)
{
    write(own / "xess" / "xess-quality-1.xessvk", "own");
    write(own / "dlss_models" / "CC_SMALL_FP8.bin", "own");
    write(root / "models" / "xess" / "2.0.2-1" / "xess-quality-1.xessvk", "shared");
    UsVkAssetLoader files;
    usvkAssetLoaderInitDirectory(&files, store::text(own).c_str());
    UsVkAssetsInfo info = {};
    info.application = "test";
    info.ownFiles = &files;
    const std::string none = store::text(own);
    info.setupDir = none.c_str();
    UsVkAssets *assets = nullptr;
    CHECK(usvkAssetsOpen(&info, &assets) == USVK_OK && assets);
    const UsVkAssetLoader *loader = usvkAssetsGetLoader(assets);
    uint8_t *bytes = nullptr;
    size_t size = 0;
    CHECK(usvkAssetLoaderReadBinary(loader, "xess/xess-quality-1.xessvk", &bytes, &size) && size == 6 && !std::memcmp(bytes, "shared", 6));
    usvkAssetLoaderFreeBinary(loader, bytes);
    CHECK(usvkAssetLoaderReadBinary(loader, "dlss_models/CC_SMALL_FP8.bin", &bytes, &size) && size == 3);
    usvkAssetLoaderFreeBinary(loader, bytes);
    CHECK(!usvkAssetLoaderFileExists(loader, "xess/other") && !usvkAssetLoaderFileExists(loader, "dlss4_models/k/weights.bin"));
    CHECK(usvkAssetsGetFolder(assets, "xess") && !usvkAssetsGetFolder(assets, "dlss_models") && !usvkAssetsGetFolder(assets, "xes"));
    UsVkInstalledAssets installed;
    usvkProbeInstalledAssets(loader, &installed);
    CHECK(installed.hasXessQuality1 && installed.hasNrCompactFp8Model && !installed.hasNrFullModel);
    UsVkGpuCapabilities weak = {}, able = {};
    able.supportsDlss4 = able.supportsXessDp4a = true;
#ifndef USVK_NO_SETUP
    CHECK(usvkAssetsNeedFetch(assets, nullptr) && usvkAssetsNeedFetch(assets, &able) && !usvkAssetsNeedFetch(assets, &weak));
    UsVkGpuCapabilities neural = {};
    neural.supportsDlssNrWave32 = true;
    CHECK(usvkAssetsNeedFetch(assets, &neural));
#endif
    char line[64];
    CHECK(usvkAssetsPoll(assets, line, sizeof(line)) == USVK_FETCH_IDLE);
    usvkAssetsClose(assets);
    return 0;
}

#ifdef USVK_NO_SETUP
static int testFetch(const fs::path &) { return 0; }
#else
// Stands in for the download: makes a set at once, or waits until it is stopped.
static bool waits = false;
static bool pretendToFetch(const usvk::setup::Job &job, const store::Set &set)
{
    while (waits) {
        usvk::setup::endIfStopped();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    write(store::setFolder(job.root, set) / (std::string(set.version) + "-" + std::to_string(set.format)) / "k" / "weights.bin", "made");
    job.say(set.name);
    return true;
}

static int testFetch(const fs::path &root)
{
    usvk::setup::fetchSet = pretendToFetch;
    for (int i = 0; i < USVK_ASSET_SET_COUNT; ++i) {
        UsVkAssetSetInfo info;
        CHECK(usvkAssetSetGetInfo(UsVkAssetSet(i), &info) && info.downloadSize > 1000000 && !std::strncmp(info.host, "https://", 8));
        CHECK(!info.licenceUrl == (i == USVK_ASSET_SET_DLSS5));
    }
    CHECK(!std::strcmp(store::sets[USVK_ASSET_SET_DLSS].name, "dlss") && !std::strcmp(store::sets[USVK_ASSET_SET_DLSS_FRAMEGEN].name, "dlssg"));
    CHECK(!usvkScalerGetAssetSets(USVK_SCALER_FSR3) && !usvkFrameGenGetAssetSets(USVK_FRAMEGEN_BACKEND_FSR3));

    const std::string data = store::text(root / "app data");
    UsVkAssetsInfo info = {};
    info.application = "test";
    info.dataDir = data.c_str();
    UsVkAssets *assets = nullptr;
    CHECK(usvkAssetsOpen(&info, &assets) == USVK_OK);
    const uint32_t dlss = usvkScalerGetAssetSets(USVK_SCALER_DLSS), dlss5 = usvkScalerGetAssetSets(USVK_SCALER_DLSS5);
    CHECK(usvkAssetsGetMissing(assets, nullptr) == (1u << USVK_ASSET_SET_COUNT) - 1u);
    UsVkGpuCapabilities able = {};
    able.supportsDlss4 = true;
    CHECK(usvkAssetsGetMissing(assets, &able) == dlss);
    CHECK(usvkAssetsFetchSets(assets, &able, dlss5) == USVK_OK && usvkAssetsPoll(assets, nullptr, 0) == USVK_FETCH_IDLE);

    // The second is asked for while the first runs, and another thread reads meanwhile.
    const UsVkAssetLoader *loader = usvkAssetsGetLoader(assets);
    CHECK(usvkAssetsFetchSets(assets, nullptr, dlss) == USVK_OK && usvkAssetsFetchSets(assets, nullptr, dlss | dlss5) == USVK_OK);
    bool read = false;
    std::thread reader([&] {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!read && std::chrono::steady_clock::now() < end) {
            uint8_t *bytes = nullptr;
            size_t size = 0;
            read = usvkAssetsGetFolder(assets, "dlss_models") && usvkAssetLoaderReadBinary(loader, "dlss4_models/k/weights.bin", &bytes, &size) && size == 4;
            if (bytes)
                usvkAssetLoaderFreeBinary(loader, bytes);
        }
    });
    std::string lines;
    UsVkFetchState state;
    char line[64];
    while ((state = usvkAssetsPoll(assets, line, sizeof(line))) == USVK_FETCH_RUNNING)
        if (line[0])
            lines += std::string(line) + " ";
        else
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    reader.join();
    CHECK(state == USVK_FETCH_DONE && lines == "dlss dlss5 " && read);
    CHECK(usvkAssetsPoll(assets, line, sizeof(line)) == USVK_FETCH_IDLE);
    CHECK(!(usvkAssetsGetMissing(assets, nullptr) & (dlss | dlss5)) && !fs::exists(root / "store" / "models" / "dlss"));

    // Closing ends a fetch that would never end itself.
    waits = true;
    CHECK(usvkAssetsFetch(assets, nullptr) == USVK_OK && usvkAssetsPoll(assets, line, sizeof(line)) == USVK_FETCH_RUNNING);
    usvkAssetsClose(assets);
    waits = false;
    return 0;
}
#endif

int main(int count, char **values)
{
    const std::string wanted = count > 2 ? values[2] : "";
    if (count > 1 && !std::strcmp(values[1], "--library")) {
        const std::string found = usvkGetLibraryDescription();
        std::printf("%s\n", found.c_str());
        CHECK(found.find(wanted) != std::string::npos);
        // The other functions come from there too.
        CHECK(!std::strcmp(usvkScalerGetKey(USVK_SCALER_FSR4), "fsr4") && !std::strcmp(usvkResultToString(USVK_OK), "OK"));
        return 0;
    }

    const std::string program = store::text(store::programFolder() / fs::path(values[0]).filename());
    const fs::path root = fs::temp_directory_path() / ("usvk-setup-test-" + std::to_string(std::random_device{}()));
    struct Remove {
        const fs::path &path;
        ~Remove()
        {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } remove{root};
    setEnvironment("USVK_DATA_DIR", store::text(root / "store"));
    setEnvironment("USVK_LIBRARY", "");
    if (testStore(root / "store") || testAssets(root / "store", root / "own") || testFetch(root))
        return 1;

    CHECK(run(program, "--library \"(built in)\"") == 0);
#ifdef USVK_TEST_SHARED_LIBRARY
    // One that says it is newer than any game's.
    const fs::path newer = root / "store" / "library" / std::to_string(USVK_ABI_VERSION) / "999.0.0";
    fs::create_directories(newer);
    fs::copy_file(USVK_TEST_SHARED_LIBRARY, newer / store::libraryName);
    CHECK(run(program, "--library 999.0.0") == 0);
    setEnvironment("USVK_LIBRARY", "builtin");
    CHECK(run(program, "--library \"(built in)\"") == 0);
    setEnvironment("USVK_LIBRARY", USVK_TEST_SHARED_LIBRARY);
    CHECK(run(program, "--library \"" + store::text(fs::path(USVK_TEST_SHARED_LIBRARY).parent_path().filename()) + "\"") == 0);
#endif
    setEnvironment("USVK_LIBRARY", store::text(root / "nothing"));
    CHECK(run(program, "--library \"does not work\"") == 0);
    std::printf("shared folder and library replacement: ok\n");
    return 0;
}
