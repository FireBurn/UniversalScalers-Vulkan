// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// The folder that games share. Used by the library and by usvk-setup, so it needs neither Vulkan nor the rest of them.
//
//   models/SET/VERSION-FORMAT/      converted files; FORMAT changes when this library reads them differently
//   library/ABI/VERSION/            newer builds of this library, which replace the one a game came with
//
// A folder with a version in its name is complete: it is made elsewhere and renamed. Its `.lock` is held, shared, by
// every program that uses it, and `.used-by` holds an empty file for each, whose date is that of the last use.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace usvk::store {

namespace fs = std::filesystem;

struct Set {
    const char *name, *label;
    const char *folder;  // what the library calls it
    const char *version; // of the vendor's file
    unsigned format;
};
inline constexpr Set sets[] = {
    {"fsr4", "AMD FSR 4.1.2", "fsr4_shaders", "4.1.2", 1},
    {"fsr4_mlfg", "AMD FSR 4.0.2 frame generation", "fsr4_mlfg_shaders", "4.0.2", 1},
    {"xess", "Intel XeSS 2.0.2", "xess", "2.0.2", 1},
    {"xefg", "Intel XeSS frame generation", "xefg_models", "3.0.2", 1},
    {"dlss", "NVIDIA DLSS 4 and 4.5", "dlss4_models", "310.9.16", 1},
    {"dlssg", "NVIDIA DLSS frame generation", "dlssg_models", "310.9.16", 1},
    {"dlss5", "NVIDIA DLSS 5", "dlss_models", "310.9.16", 1},
};
inline constexpr size_t setCount = sizeof(sets) / sizeof(sets[0]);

#ifdef _WIN32
inline constexpr const char *libraryName = "universal_scalers.dll";
#elif defined(__APPLE__)
inline constexpr const char *libraryName = "libuniversal_scalers.dylib";
#else
inline constexpr const char *libraryName = "libuniversal_scalers.so";
#endif

// Paths as UTF-8, whatever the system uses.
inline std::string text(const fs::path &path)
{
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}
inline fs::path fromText(const std::string &text) { return fs::path(std::u8string(text.begin(), text.end())); }

// USVK_DATA_DIR, or the usual place for a user's data. Empty if there is none.
fs::path root();
// The folder this code runs from: the program or, in the shared library, that library.
fs::path programFolder();

class Lock {
public:
    Lock() = default;
    Lock(const fs::path &file, bool exclusive, bool wait);
    Lock(Lock &&other) noexcept : handle_(other.handle_) { other.handle_ = none; }
    Lock &operator=(Lock &&other) noexcept
    {
        std::swap(handle_, other.handle_);
        return *this;
    }
    ~Lock();
    explicit operator bool() const { return handle_ != none; }

private:
    static constexpr intptr_t none = -1;
    intptr_t handle_ = none;
};

struct Version {
    std::string name;
    std::vector<unsigned> numbers;
    unsigned format = 0; // 0 for libraries, which have none
    fs::path path;
};
std::vector<unsigned> parseVersion(const std::string &text);
// Newest first. `format` 0 lists every one.
std::vector<Version> versions(const fs::path &folder, unsigned format);
inline fs::path setFolder(const fs::path &root, const Set &set) { return root / "models" / set.name; }

// Takes the newest usable version into use for as long as the lock is held. Empty if there is none.
fs::path use(const fs::path &root, const Set &set, const std::string &application, Lock &lock);

// Removes what nothing uses: versions with a newer replacement, ones no game has used for 90 days that this library
// cannot read, and the remains of interrupted work. Returns what it removed.
std::vector<fs::path> clean(const fs::path &root, const std::string &abi);

} // namespace usvk::store
