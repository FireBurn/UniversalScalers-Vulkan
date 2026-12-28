// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Shared by the parts of usvk-setup, which turns the vendors' own DLLs into the files this library loads.
#pragma once

#include "usvk_store.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace setup {

namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Words = std::vector<uint32_t>;

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Joins its arguments. A braced list is evaluated from left to right, which the PTX converter relies on.
std::string cat(std::initializer_list<std::string_view> parts);

Bytes readFile(const fs::path &path);
void writeFile(const fs::path &path, const void *data, size_t size);
inline void writeFile(const fs::path &path, const Bytes &data) { writeFile(path, data.data(), data.size()); }

class Sha256 {
public:
    void add(const void *data, size_t size);
    std::array<uint8_t, 32> finish();

private:
    void block(const uint8_t *data);
    uint32_t state_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t pending_[64];
    uint64_t size_ = 0;
};
std::string sha256(const void *data, size_t size);
inline std::string sha256(const Bytes &data) { return sha256(data.data(), data.size()); }
uint32_t crc32(const Bytes &data);
Bytes inflateRaw(const uint8_t *data, size_t size, size_t expected);
Bytes inflateZlib(const uint8_t *data, size_t size, size_t expected);
// The first file in a zip archive.
Bytes unzip(const Bytes &archive);

// Bounds-checked reads of a file from a vendor.
const uint8_t *at(const Bytes &data, size_t offset, size_t size);
template <typename T> T read(const Bytes &data, size_t offset)
{
    T value;
    std::memcpy(&value, at(data, offset, sizeof(T)), sizeof(T));
    return value;
}
inline Bytes slice(const Bytes &data, size_t offset, size_t size)
{
    const uint8_t *start = at(data, offset, size);
    return Bytes(start, start + size);
}
inline void append(Bytes &to, const Bytes &from) { to.insert(to.end(), from.begin(), from.end()); }
inline void pad(Bytes &data, size_t alignment) { data.resize((data.size() + alignment - 1) / alignment * alignment); }

Words toWords(const uint8_t *data, size_t size);
inline void writeWords(const fs::path &path, const Words &words) { writeFile(path, words.data(), words.size() * 4); }

// Runs jobs on every processor and throws the first error.
void parallel(size_t count, const std::function<void(size_t)> &job);
// Runs a program and returns its exit code; its output goes to `log`.
int run(const std::vector<std::string> &arguments, const fs::path &log);

double halfToDouble(uint16_t bits);
uint16_t halfFromDouble(double value); // to nearest, ties to even

// One SPIR-V instruction for each entry; the first word holds its length and operation.
struct Spirv {
    uint32_t header[5];
    std::vector<Words> code;

    explicit Spirv(const Words &words);
    Words words() const;
};

struct Paths {
    fs::path glslang;
};

void convertFsr4(const Bytes &dll, const fs::path &out);
void convertFsr4FrameGeneration(const Bytes &dll, const fs::path &out);
void convertXess(const Bytes &dll, const fs::path &out);
void convertXessFrameGeneration(const Bytes &dll, const fs::path &out);
void convertDlss(const Bytes &dll, const fs::path &out, const Paths &paths);
void convertDlssFrameGeneration(const Bytes &dll, const fs::path &out, const Paths &paths);
// Writes the models a DLL holds and returns how many. `check` is only ever false in tests.
int convertDlss5(const Bytes &dll, const fs::path &out, bool check = true);

Words dxilToSpirv(const Bytes &shader, uint32_t constantRegister, uint32_t constantWords);

// Fetches an address into `path`, reporting how many bytes have arrived.
void download(const std::string &url, const fs::path &path, const std::function<void(uint64_t)> &progress);

} // namespace setup
