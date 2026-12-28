// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#include "setup.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <mutex>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace setup {

std::string cat(std::initializer_list<std::string_view> parts)
{
    std::string out;
    for (std::string_view part : parts)
        out += part;
    return out;
}

Bytes readFile(const fs::path &path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw Error("cannot read " + usvk::store::text(path));
    Bytes data(size_t(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char *>(data.data()), std::streamsize(data.size()));
    if (!file)
        throw Error("cannot read " + usvk::store::text(path));
    return data;
}

void writeFile(const fs::path &path, const void *data, size_t size)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(static_cast<const char *>(data), std::streamsize(size));
    file.close();
    if (!file)
        throw Error("cannot write " + usvk::store::text(path));
}

void Sha256::block(const uint8_t *data)
{
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    const auto turn = [](uint32_t x, int n) { return x >> n | x << (32 - n); };
    uint32_t w[64], s[8];
    for (int i = 0; i < 16; ++i)
        w[i] = uint32_t(data[4 * i]) << 24 | uint32_t(data[4 * i + 1]) << 16 | uint32_t(data[4 * i + 2]) << 8 | data[4 * i + 3];
    for (int i = 16; i < 64; ++i)
        w[i] = w[i - 16] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] +
               (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ w[i - 2] >> 10);
    std::memcpy(s, state_, sizeof(s));
    for (int i = 0; i < 64; ++i) {
        const uint32_t a = s[7] + (turn(s[4], 6) ^ turn(s[4], 11) ^ turn(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + k[i] + w[i];
        const uint32_t b = (turn(s[0], 2) ^ turn(s[0], 13) ^ turn(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
        std::memmove(s + 1, s, 7 * sizeof(uint32_t));
        s[4] += a;
        s[0] = a + b;
    }
    for (int i = 0; i < 8; ++i)
        state_[i] += s[i];
}

void Sha256::add(const void *data, size_t size)
{
    const uint8_t *from = static_cast<const uint8_t *>(data);
    while (size) {
        const size_t used = size_ % 64;
        if (!used && size >= 64) {
            block(from);
            from += 64, size -= 64, size_ += 64;
            continue;
        }
        const size_t n = std::min(size, 64 - used);
        std::memcpy(pending_ + used, from, n);
        from += n, size -= n, size_ += n;
        if (size_ % 64 == 0)
            block(pending_);
    }
}

std::array<uint8_t, 32> Sha256::finish()
{
    const uint64_t bits = size_ * 8;
    const uint8_t one = 0x80, zero = 0;
    add(&one, 1);
    while (size_ % 64 != 56)
        add(&zero, 1);
    uint8_t length[8];
    for (int i = 0; i < 8; ++i)
        length[i] = uint8_t(bits >> (56 - 8 * i));
    add(length, 8);
    std::array<uint8_t, 32> out;
    for (int i = 0; i < 32; ++i)
        out[size_t(i)] = uint8_t(state_[i / 4] >> (24 - 8 * (i % 4)));
    return out;
}

std::string sha256(const void *data, size_t size)
{
    Sha256 sum;
    sum.add(data, size);
    std::string text;
    for (uint8_t byte : sum.finish()) {
        text += "0123456789abcdef"[byte >> 4];
        text += "0123456789abcdef"[byte & 15];
    }
    return text;
}

uint32_t crc32(const Bytes &data)
{
    uint32_t table[256];
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t v = i;
        for (int k = 0; k < 8; ++k)
            v = v >> 1 ^ (v & 1 ? 0xEDB88320u : 0u);
        table[i] = v;
    }
    uint32_t crc = ~0u;
    for (uint8_t byte : data)
        crc = crc >> 8 ^ table[(crc ^ byte) & 255];
    return ~crc;
}

namespace {

struct Bits {
    const uint8_t *data;
    size_t size, at = 0;
    uint32_t held = 0;
    int count = 0;

    uint32_t take(int n)
    {
        while (count < n) {
            if (at >= size)
                throw Error("damaged compressed data");
            held |= uint32_t(data[at++]) << count;
            count += 8;
        }
        const uint32_t value = held & ((1u << n) - 1);
        held >>= n;
        count -= n;
        return value;
    }
};

struct Huffman {
    uint16_t count[16] = {}, symbol[320];

    Huffman(const uint8_t *lengths, int n)
    {
        for (int i = 0; i < n; ++i)
            ++count[lengths[i]];
        count[0] = 0;
        uint16_t start[16] = {};
        for (int i = 1; i < 16; ++i)
            start[i] = uint16_t(start[i - 1] + count[i - 1]);
        for (int i = 0; i < n; ++i)
            if (lengths[i])
                symbol[start[lengths[i]]++] = uint16_t(i);
    }
    int next(Bits &bits) const
    {
        int code = 0, first = 0, index = 0;
        for (int length = 1; length < 16; ++length) {
            code |= int(bits.take(1));
            if (code - count[length] < first)
                return symbol[index + code - first];
            index += count[length];
            first = (first + count[length]) << 1;
            code <<= 1;
        }
        throw Error("damaged compressed data");
    }
};

} // namespace

Bytes inflateRaw(const uint8_t *data, size_t size, size_t expected)
{
    static const uint16_t lengthBase[] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const uint8_t lengthExtra[] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const uint16_t backBase[] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const uint8_t backExtra[] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    Bits bits{data, size};
    Bytes out;
    out.reserve(expected);
    for (bool last = false; !last;) {
        last = bits.take(1);
        const uint32_t kind = bits.take(2);
        if (kind == 0) {
            bits.held = 0, bits.count = 0;
            const uint32_t n = bits.take(16);
            if ((bits.take(16) ^ n) != 0xFFFF || n > bits.size - bits.at || out.size() + n > expected)
                throw Error("damaged compressed data");
            out.insert(out.end(), bits.data + bits.at, bits.data + bits.at + n);
            bits.at += n;
            continue;
        }
        if (kind == 3)
            throw Error("damaged compressed data");
        uint8_t lengths[320] = {};
        int literals = 288, backs = 30;
        if (kind == 1) {
            for (int i = 0; i < 288; ++i)
                lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            std::memset(lengths + 288, 5, 30);
        } else {
            static const uint8_t order[] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            literals = int(bits.take(5)) + 257;
            backs = int(bits.take(5)) + 1;
            const int codes = int(bits.take(4)) + 4;
            uint8_t small[19] = {};
            for (int i = 0; i < codes; ++i)
                small[order[i]] = uint8_t(bits.take(3));
            const Huffman huffman(small, 19);
            for (int i = 0; i < literals + backs;) {
                const int symbol = huffman.next(bits);
                if (symbol < 16) {
                    lengths[i++] = uint8_t(symbol);
                    continue;
                }
                if (symbol == 16 && !i)
                    throw Error("damaged compressed data");
                const uint8_t value = symbol == 16 ? lengths[i - 1] : 0;
                int repeat = symbol == 16 ? 3 + int(bits.take(2)) : symbol == 17 ? 3 + int(bits.take(3)) : 11 + int(bits.take(7));
                if (i + repeat > literals + backs)
                    throw Error("damaged compressed data");
                while (repeat--)
                    lengths[i++] = value;
            }
        }
        const Huffman literal(lengths, literals), distance(lengths + literals, backs);
        for (int symbol; (symbol = literal.next(bits)) != 256;) {
            if (symbol < 256) {
                if (out.size() == expected)
                    throw Error("damaged compressed data");
                out.push_back(uint8_t(symbol));
                continue;
            }
            symbol -= 257;
            if (symbol >= 29)
                throw Error("damaged compressed data");
            const size_t n = lengthBase[symbol] + bits.take(lengthExtra[symbol]);
            const int code = distance.next(bits);
            if (code >= 30)
                throw Error("damaged compressed data");
            const size_t back = backBase[code] + bits.take(backExtra[code]);
            if (back > out.size() || out.size() + n > expected)
                throw Error("damaged compressed data");
            for (size_t i = 0; i < n; ++i)
                out.push_back(out[out.size() - back]);
        }
    }
    if (out.size() != expected)
        throw Error("damaged compressed data");
    return out;
}

Bytes inflateZlib(const uint8_t *data, size_t size, size_t expected)
{
    if (size < 6 || (data[0] & 15) != 8 || (data[0] << 8 | data[1]) % 31 || data[1] & 32)
        throw Error("damaged compressed data");
    return inflateRaw(data + 2, size - 2, expected);
}

Bytes unzip(const Bytes &archive)
{
    // Sizes are only certain to be in the directory, which the last 22 bytes point to when there is no comment.
    if (archive.size() < 22 || read<uint32_t>(archive, archive.size() - 22) != 0x06054b50)
        throw Error("damaged archive");
    const size_t entry = read<uint32_t>(archive, archive.size() - 6);
    if (read<uint32_t>(archive, entry) != 0x02014b50)
        throw Error("damaged archive");
    const uint16_t method = read<uint16_t>(archive, entry + 10);
    const size_t packed = read<uint32_t>(archive, entry + 20), size = read<uint32_t>(archive, entry + 24), local = read<uint32_t>(archive, entry + 42);
    if (size > size_t(1) << 30 || (method != 0 && method != 8) || (method == 0 && packed != size))
        throw Error("damaged archive");
    const size_t start = local + 30 + read<uint16_t>(archive, local + 26) + read<uint16_t>(archive, local + 28);
    return method ? inflateRaw(at(archive, start, packed), packed, size) : slice(archive, start, size);
}

const uint8_t *at(const Bytes &data, size_t offset, size_t size)
{
    if (offset > data.size() || size > data.size() - offset)
        throw Error("the file is not laid out as expected");
    return data.data() + offset;
}

Words toWords(const uint8_t *data, size_t size)
{
    if (size % 4)
        throw Error("damaged SPIR-V");
    Words words(size / 4);
    std::memcpy(words.data(), data, size);
    return words;
}

void parallel(size_t count, const std::function<void(size_t)> &job)
{
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex lock;
    std::vector<std::thread> threads(std::min<size_t>(count, std::max(1u, std::thread::hardware_concurrency())));
    for (std::thread &thread : threads)
        thread = std::thread([&] {
            for (size_t i; (i = next++) < count;) {
                try {
                    job(i);
                } catch (...) {
                    const std::lock_guard<std::mutex> hold(lock);
                    if (!error)
                        error = std::current_exception();
                    next = count;
                }
            }
        });
    for (std::thread &thread : threads)
        thread.join();
    if (error)
        std::rethrow_exception(error);
}

int run(const std::vector<std::string> &arguments, const fs::path &log)
{
#ifdef _WIN32
    std::wstring command;
    for (const std::string &argument : arguments) {
        command += command.empty() ? L"\"" : L" \"";
        command += usvk::store::fromText(argument).wstring() + L"\"";
    }
    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), nullptr, TRUE};
    const HANDLE file = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, CREATE_ALWAYS, 0, nullptr);
    // Several of these run at once, and a program that inherits another one's log keeps it locked.
    STARTUPINFOEXW startup = {};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdOutput = startup.StartupInfo.hStdError = file;
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> attributes(size);
    startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
    HANDLE inherited = file;
    PROCESS_INFORMATION info;
    bool started = InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &size);
    if (started) {
        started = UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &inherited, sizeof(inherited), nullptr, nullptr) &&
                  CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr, &startup.StartupInfo, &info);
        DeleteProcThreadAttributeList(startup.lpAttributeList);
    }
    CloseHandle(file);
    if (!started)
        return -1;
    WaitForSingleObject(info.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(info.hProcess, &code);
    CloseHandle(info.hThread);
    CloseHandle(info.hProcess);
    return int(code);
#else
    std::vector<char *> list;
    for (const std::string &argument : arguments)
        list.push_back(const_cast<char *>(argument.c_str()));
    list.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
    pid_t child;
    const int result = posix_spawnp(&child, list[0], &actions, nullptr, list.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (result)
        return -1;
    int status = 0;
    while (waitpid(child, &status, 0) < 0 && errno == EINTR)
        ;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

double halfToDouble(uint16_t bits)
{
    const int exponent = bits >> 10 & 31, fraction = bits & 1023;
    const double value = !exponent ? std::ldexp(double(fraction), -24)
                         : exponent == 31 ? (fraction ? std::nan("") : INFINITY)
                                          : std::ldexp(double(1024 + fraction), exponent - 25);
    return bits & 0x8000 ? -value : value;
}

uint16_t halfFromDouble(double value)
{
    const uint16_t sign = std::signbit(value) ? 0x8000 : 0;
    value = std::fabs(value);
    if (value < 0x1p-14)
        return uint16_t(sign | uint16_t(std::nearbyint(value * 0x1p24)));
    if (!(value < 65520.0))
        throw Error("a value does not fit a 16-bit float");
    const int exponent = std::ilogb(value);
    return uint16_t(sign | uint16_t(((exponent + 14) << 10) + int(std::nearbyint(std::ldexp(value, 10 - exponent)))));
}

} // namespace setup
