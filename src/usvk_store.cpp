// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#include "usvk_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace usvk::store {

#ifdef __ANDROID__
namespace {
// The app's own folder that is not backed up: Android gives up on an app's backup above 25 MB. Empty outside an app.
fs::path appFolder()
{
    std::string name;
    std::getline(std::ifstream("/proc/self/cmdline"), name, '\0'); // "package" or "package:process"
    name.resize(std::min(name.size(), name.find(':')));
    if (name.empty() || name.find('/') != std::string::npos)
        return {};
    const fs::path data = fs::path("/data/user") / std::to_string(getuid() / 100000) / name;
    return access(data.c_str(), W_OK) == 0 ? data / "no_backup" : fs::path();
}
} // namespace
#endif

fs::path root()
{
#ifdef _WIN32
    const wchar_t *chosen = _wgetenv(L"USVK_DATA_DIR"), *local = _wgetenv(L"LOCALAPPDATA");
    if (chosen && *chosen)
        return chosen;
    return local && *local ? fs::path(local) / "UniversalScalers" : fs::path();
#else
    const char *chosen = std::getenv("USVK_DATA_DIR"), *data = std::getenv("XDG_DATA_HOME"), *home = std::getenv("HOME");
    if (chosen && *chosen)
        return chosen;
    if (data && *data == '/')
        return fs::path(data) / "universal-scalers";
#ifdef __ANDROID__
    if (const fs::path app = appFolder(); !app.empty())
        return app / "universal-scalers";
#endif
    return home && *home ? fs::path(home) / ".local/share/universal-scalers" : fs::path();
#endif
}

fs::path programFolder()
{
#ifdef _WIN32
    HMODULE module = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&programFolder), &module);
    std::wstring path(32768, L'\0');
    path.resize(GetModuleFileNameW(module, path.data(), DWORD(path.size())));
    return fs::path(path).parent_path();
#else
    Dl_info info;
    std::error_code error;
    // A program's own name may be relative to where it was started.
    if (dladdr(reinterpret_cast<void *>(&programFolder), &info) && info.dli_fname && *info.dli_fname == '/')
        return fs::path(info.dli_fname).parent_path();
    return fs::read_symlink("/proc/self/exe", error).parent_path();
#endif
}

#ifdef _WIN32

Lock::Lock(const fs::path &file, bool exclusive, bool wait)
{
    const HANDLE handle = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        return;
    OVERLAPPED place = {};
    if (LockFileEx(handle, (exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0) | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY), 0, 1, 0, &place))
        handle_ = reinterpret_cast<intptr_t>(handle);
    else
        CloseHandle(handle);
}

Lock::~Lock()
{
    if (handle_ != none)
        CloseHandle(reinterpret_cast<HANDLE>(handle_));
}

#else

Lock::Lock(const fs::path &file, bool exclusive, bool wait)
{
    const int handle = open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (handle < 0)
        return;
    int result;
    while ((result = flock(handle, (exclusive ? LOCK_EX : LOCK_SH) | (wait ? 0 : LOCK_NB))) != 0 && errno == EINTR)
        ;
    if (result == 0)
        handle_ = handle;
    else
        close(handle);
}

Lock::~Lock()
{
    if (handle_ != none)
        close(int(handle_));
}

#endif

std::vector<unsigned> parseVersion(const std::string &text)
{
    std::vector<unsigned> numbers{0};
    for (char c : text) {
        if (c == '.')
            numbers.push_back(0);
        else if (c >= '0' && c <= '9' && numbers.back() < 100000000)
            numbers.back() = numbers.back() * 10 + unsigned(c - '0');
        else
            return {};
    }
    return numbers;
}

std::vector<Version> versions(const fs::path &folder, unsigned format)
{
    std::vector<Version> out;
    std::error_code error;
    for (fs::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
        Version version;
        version.path = it->path();
        version.name = it->path().filename().string();
        const size_t dash = version.name.find('-');
        version.numbers = parseVersion(version.name.substr(0, dash));
        if (dash != std::string::npos) {
            const std::vector<unsigned> number = parseVersion(version.name.substr(dash + 1));
            version.format = number.size() == 1 ? number[0] : 0;
        }
        std::error_code ignored;
        if (!version.numbers.empty() && fs::is_directory(it->path(), ignored) && (!format || version.format == format))
            out.push_back(std::move(version));
    }
    std::sort(out.begin(), out.end(), [](const Version &a, const Version &b) { return a.numbers > b.numbers; });
    return out;
}

namespace {

void markUsed(const fs::path &folder, const std::string &application)
{
    std::string name;
    for (char c : application)
        name += (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ? c : '_';
    std::error_code error;
    fs::create_directory(folder / ".used-by", error);
    std::ofstream(folder / ".used-by" / (name.empty() ? "unknown" : name)) << "";
    fs::last_write_time(folder / ".used-by" / (name.empty() ? "unknown" : name), fs::file_time_type::clock::now(), error);
}

fs::file_time_type lastUse(const fs::path &folder)
{
    std::error_code error;
    fs::file_time_type last = fs::last_write_time(folder, error);
    for (fs::directory_iterator it(folder / ".used-by", error), end; !error && it != end; it.increment(error)) {
        std::error_code ignored;
        last = std::max(last, fs::last_write_time(it->path(), ignored));
    }
    return last;
}

// Only if nothing has it in use.
bool discard(const fs::path &folder)
{
    std::error_code error;
    const fs::path gone = folder.parent_path() / (".old-" + folder.filename().string());
    {
        const Lock lock(folder / ".lock", true, false);
        if (!lock)
            return false;
        fs::remove_all(gone, error);
#ifndef _WIN32
        fs::rename(folder, gone, error); // so that it never looks complete while it is being removed
        if (error)
            return false;
#endif
    }
#ifdef _WIN32
    fs::rename(folder, gone, error); // fails if it was taken into use since
    if (error)
        return false;
#endif
    fs::remove_all(gone, error);
    return true;
}

} // namespace

fs::path use(const fs::path &root, const Set &set, const std::string &application, Lock &lock)
{
    if (root.empty())
        return {};
    for (int attempt = 0; attempt < 3; ++attempt) {
        const std::vector<Version> found = versions(setFolder(root, set), set.format);
        if (found.empty())
            return {};
        Lock taken(found[0].path / ".lock", false, true);
        std::error_code error;
        if (!fs::is_directory(found[0].path, error))
            continue; // replaced and removed in between
        if (taken)
            markUsed(found[0].path, application);
        lock = std::move(taken);
        return found[0].path; // without a lock if the folder is not ours to write
    }
    return {};
}

std::vector<fs::path> clean(const fs::path &root, const std::string &abi)
{
    std::vector<fs::path> removed;
    const auto remove = [&](const fs::path &path) {
        if (discard(path))
            removed.push_back(path);
    };
    const auto cutoff = fs::file_time_type::clock::now() - std::chrono::hours(24 * 90);
    const auto sweep = [&](const fs::path &folder, const auto &isOurs) {
        const Lock turn(folder / ".lock", true, false);
        if (!turn)
            return; // nothing there, or another program is adding to it
        std::vector<fs::path> remains;
        std::error_code error;
        for (fs::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
            const std::string name = it->path().filename().string();
            if (!name.compare(0, 6, ".work-") || !name.compare(0, 5, ".old-"))
                remains.push_back(it->path());
        }
        for (const fs::path &path : remains) {
            fs::remove_all(path, error);
            removed.push_back(path);
        }
        std::vector<unsigned> kept;
        for (const Version &version : versions(folder, 0)) {
            const bool replaced = std::find(kept.begin(), kept.end(), version.format) != kept.end();
            if (replaced || (!isOurs(version) && lastUse(version.path) < cutoff))
                remove(version.path);
            else
                kept.push_back(version.format);
        }
    };
    for (const Set &set : sets)
        sweep(setFolder(root, set), [&](const Version &version) { return version.format == set.format; });
    std::error_code error;
    std::vector<fs::path> abis;
    for (fs::directory_iterator it(root / "library", error), end; !error && it != end; it.increment(error))
        abis.push_back(it->path());
    for (const fs::path &path : abis)
        sweep(path, [&](const Version &) { return path.filename() == abi; });
    return removed;
}

} // namespace usvk::store
