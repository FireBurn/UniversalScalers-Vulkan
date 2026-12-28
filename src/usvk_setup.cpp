// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#include "internal/usvk_loader_folder.h"
#include "usvk_setup.h"
#include "internal/usvk_replacement.hpp"
#include "usvk_store.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace store = usvk::store;
namespace fs = std::filesystem;

struct UsVkAssets {
    std::string application;
    bool hasOwn = false;
    UsVkAssetLoader own = {}, loader = {};
    fs::path root, setupDir, adoptDir;
    struct {
        store::Lock lock;
        fs::path folder;
        std::string name; // as fopen takes it; empty if that is impossible
    } sets[store::setCount];

    bool running = false;
    std::string output;
#ifdef _WIN32
    HANDLE process = nullptr, pipe = nullptr;
#else
    pid_t process = 0;
    int pipe = -1;
#endif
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
static_assert(sizeof(probes) / sizeof(probes[0]) == store::setCount);

// The path of a file of a set in the shared folder. Empty if it is not from one that is there.
fs::path sharedPath(const UsVkAssets &assets, const char *relative)
{
    const char *slash = std::strchr(relative, '/');
    if (!slash)
        return {};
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

void takeIntoUse(UsVkAssets &assets)
{
    for (size_t i = 0; i < store::setCount; ++i)
        if (assets.sets[i].folder.empty()) {
            assets.sets[i].folder = store::use(assets.root, store::sets[i], assets.application, assets.sets[i].lock);
            try {
                assets.sets[i].name = assets.sets[i].folder.string();
            } catch (const std::exception &) {
            }
        }
}

// What the setup program should be asked for.
bool isMissing(const UsVkAssets &assets, size_t i, const UsVkGpuCapabilities *caps)
{
    const bool usable[] = {!caps || caps->supportsFsr4Navi2 || caps->supportsFsr4Lite || caps->supportsFsr4Rdna3 || caps->supportsFsr4Fp8,
                           !caps || caps->supportsFsr4Mlfg, !caps || caps->supportsXessDp4a, !caps || caps->supportsXessFrameGen,
                           !caps || caps->supportsDlss4, !caps || caps->supportsDlssFrameGen,
                           !caps || caps->supportsDlssNrWave32};
    static_assert(sizeof(usable) == store::setCount);
    std::error_code error;
    return usable[i] && assets.sets[i].folder.empty() &&
           (!fileExists(const_cast<UsVkAssets *>(&assets), probes[i]) ||
            (!assets.adoptDir.empty() && fs::is_directory(assets.adoptDir / store::sets[i].folder, error)));
}

fs::path findSetup(const UsVkAssets &assets)
{
#ifdef _WIN32
    const char *const name = "usvk-setup.exe";
#else
    const char *const name = "usvk-setup";
#endif
    std::error_code error;
    // One beside a newer library knows that library's files; a game's may not.
    for (const fs::path &folder : {usvk::replacementFolder(), assets.setupDir, store::programFolder()})
        if (!folder.empty() && fs::is_regular_file(folder / name, error))
            return fs::absolute(folder / name);
    return {};
}

#ifdef _WIN32

std::wstring quoted(const std::wstring &argument)
{
    std::wstring out = L"\"";
    size_t slashes = 0;
    for (wchar_t c : argument) {
        if (c == L'"')
            out.append(slashes + 1, L'\\');
        slashes = c == L'\\' ? slashes + 1 : 0;
        out += c;
    }
    return out.append(slashes, L'\\') + L'"';
}

bool start(UsVkAssets &assets, const std::vector<std::string> &arguments)
{
    std::wstring command;
    for (const std::string &argument : arguments)
        command += (command.empty() ? L"" : L" ") + quoted(store::fromText(argument).wstring());
    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), nullptr, TRUE};
    HANDLE writeEnd;
    if (!CreatePipe(&assets.pipe, &writeEnd, &inherit, 0))
        return false;
    SetHandleInformation(assets.pipe, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW startup = {};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdOutput = startup.hStdError = writeEnd;
    PROCESS_INFORMATION info;
    const bool ok = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, nullptr, nullptr, &startup, &info);
    CloseHandle(writeEnd);
    if (!ok) {
        CloseHandle(assets.pipe);
        return false;
    }
    CloseHandle(info.hThread);
    assets.process = info.hProcess;
    return true;
}

// Collects output. False once there will be no more.
bool collect(UsVkAssets &assets)
{
    char text[512];
    DWORD available = 0, size = 0;
    while (PeekNamedPipe(assets.pipe, nullptr, 0, nullptr, &available, nullptr)) {
        if (!available)
            return true;
        if (!ReadFile(assets.pipe, text, sizeof(text), &size, nullptr))
            break;
        assets.output.append(text, size);
    }
    return false;
}

// Waits for the program, which has closed its output or was stopped.
bool finish(UsVkAssets &assets)
{
    DWORD code = 1;
    WaitForSingleObject(assets.process, INFINITE);
    GetExitCodeProcess(assets.process, &code);
    CloseHandle(assets.pipe);
    CloseHandle(assets.process);
    assets.running = false;
    return code == 0;
}

void stop(UsVkAssets &assets) { TerminateProcess(assets.process, 1); }

#else

bool start(UsVkAssets &assets, const std::vector<std::string> &arguments)
{
    std::vector<char *> values;
    for (const std::string &argument : arguments)
        values.push_back(const_cast<char *>(argument.c_str()));
    values.push_back(nullptr);
    int ends[2];
    if (::pipe(ends) != 0)
        return false;
    for (int end : ends)
        fcntl(end, F_SETFD, FD_CLOEXEC);
    fcntl(ends[0], F_SETFL, O_NONBLOCK);
    if (access(values[0], X_OK) != 0) // lost in a zip file
        chmod(values[0], 0755);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, ends[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, ends[1], STDERR_FILENO);
    // Its own group, so that stopping it also stops a compiler it runs. Games may ignore signals; it should not.
    posix_spawnattr_t attributes;
    sigset_t none, usual;
    sigemptyset(&none);
    sigemptyset(&usual);
    sigaddset(&usual, SIGPIPE);
    sigaddset(&usual, SIGTERM);
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
    posix_spawnattr_setpgroup(&attributes, 0);
    posix_spawnattr_setsigmask(&attributes, &none);
    posix_spawnattr_setsigdefault(&attributes, &usual);
    const int result = posix_spawn(&assets.process, values[0], &actions, &attributes, values.data(), environ);
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    close(ends[1]);
    if (result != 0) {
        close(ends[0]);
        return false;
    }
    assets.pipe = ends[0];
    return true;
}

bool collect(UsVkAssets &assets)
{
    char text[512];
    for (;;) {
        const ssize_t size = read(assets.pipe, text, sizeof(text));
        if (size > 0)
            assets.output.append(text, size_t(size));
        else if (size < 0 && errno == EAGAIN)
            return true;
        else if (size == 0 || errno != EINTR)
            return false;
    }
}

bool finish(UsVkAssets &assets)
{
    int status = 1;
    while (waitpid(assets.process, &status, 0) < 0)
        if (errno != EINTR) {
            status = 1; // the game reaps every child itself
            break;
        }
    close(assets.pipe);
    assets.running = false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

void stop(UsVkAssets &assets) { kill(-assets.process, SIGTERM); }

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
        assets->root = store::root();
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
    if (assets->running) {
        stop(*assets);
        finish(*assets);
    }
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
    if (assets && name)
        for (size_t i = 0; i < store::setCount; ++i)
            if (!std::strcmp(store::sets[i].folder, name) && !assets->sets[i].name.empty())
                return assets->sets[i].name.c_str();
    return nullptr;
}

bool usvkAssetsNeedFetch(const UsVkAssets *assets, const UsVkGpuCapabilities *caps)
try {
    for (size_t i = 0; assets && i < store::setCount; ++i)
        if (isMissing(*assets, i, caps))
            return true;
    return false;
} catch (const std::exception &) {
    return false;
}

UsVkResult usvkAssetsFetch(UsVkAssets *assets, const UsVkGpuCapabilities *caps)
try {
    if (!assets)
        return USVK_ERROR_INVALID_ARGUMENT;
    if (assets->running)
        return USVK_OK;
    if (assets->root.empty())
        return USVK_ERROR_IO;
    const fs::path program = findSetup(*assets);
    if (program.empty())
        return USVK_ERROR_NOT_FOUND;
    std::vector<std::string> arguments{store::text(program), "fetch"};
    if (!assets->adoptDir.empty()) {
        arguments.push_back("--adopt");
        arguments.push_back(store::text(assets->adoptDir));
    }
    const size_t before = arguments.size();
    for (size_t i = 0; i < store::setCount; ++i)
        if (isMissing(*assets, i, caps))
            arguments.push_back(store::sets[i].name);
    if (arguments.size() == before)
        return USVK_OK;
    assets->output.clear();
    assets->running = start(*assets, arguments);
    return assets->running ? USVK_OK : USVK_ERROR_IO;
} catch (const std::exception &) {
    return USVK_ERROR_IO;
}

UsVkFetchState usvkAssetsPoll(UsVkAssets *assets, char *outLine, uint32_t lineSize)
try {
    if (outLine && lineSize)
        outLine[0] = 0;
    if (!assets || !assets->running)
        return USVK_FETCH_IDLE;
    const bool more = collect(*assets);
    size_t end = assets->output.find('\n');
    if (end == std::string::npos && !more)
        end = assets->output.size();
    if (end != std::string::npos && !assets->output.empty()) {
        std::string line = assets->output.substr(0, end);
        assets->output.erase(0, end + 1);
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (outLine && lineSize) {
            const size_t size = std::min<size_t>(line.size(), lineSize - 1);
            std::memcpy(outLine, line.data(), size);
            outLine[size] = 0;
        }
        return USVK_FETCH_RUNNING;
    }
    if (more)
        return USVK_FETCH_RUNNING;
    const bool succeeded = finish(*assets);
    takeIntoUse(*assets);
    return succeeded ? USVK_FETCH_DONE : USVK_FETCH_FAILED;
} catch (const std::exception &) {
    return USVK_FETCH_RUNNING;
}
