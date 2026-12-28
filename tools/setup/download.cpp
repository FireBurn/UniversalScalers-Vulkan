// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Uses what the system has: WinHTTP on Windows, elsewhere libcurl or, without it, the curl program.
#include "setup.hpp"

#include <cstdio>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winhttp.h>
#else
#include <dlfcn.h>
#endif

namespace setup {
namespace {

struct File {
    std::FILE *file;
    const std::function<void(uint64_t)> &progress;
    uint64_t size = 0;

    ~File()
    {
        if (file)
            std::fclose(file);
    }
    bool write(const void *data, size_t bytes)
    {
        if (std::fwrite(data, 1, bytes, file) != bytes)
            return false;
        size += bytes;
        progress(size);
        return true;
    }
    void close()
    {
        std::FILE *old = file;
        file = nullptr;
        if (std::fclose(old))
            throw Error("the download cannot be written");
    }
};

} // namespace

#ifdef _WIN32

void download(const std::string &url, const fs::path &path, const std::function<void(uint64_t)> &progress)
{
    struct Handle {
        HINTERNET handle;
        ~Handle()
        {
            if (handle)
                WinHttpCloseHandle(handle);
        }
    };
    const auto need = [](bool ok) {
        if (!ok)
            throw Error("the download failed (Windows error " + std::to_string(GetLastError()) + ")");
    };
    const std::wstring address(url.begin(), url.end());
    wchar_t host[256];
    URL_COMPONENTS parts = {};
    parts.dwStructSize = sizeof(parts);
    parts.lpszHostName = host;
    parts.dwHostNameLength = 256;
    parts.dwUrlPathLength = DWORD(-1);
    need(WinHttpCrackUrl(address.c_str(), 0, 0, &parts));
    const Handle session{WinHttpOpen(L"UniversalScalers-Vulkan", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, nullptr, nullptr, 0)};
    need(session.handle);
    const Handle server{WinHttpConnect(session.handle, host, parts.nPort, 0)};
    need(server.handle);
    const Handle request{WinHttpOpenRequest(server.handle, L"GET", parts.lpszUrlPath, nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE)};
    need(request.handle);
    need(WinHttpSendRequest(request.handle, nullptr, 0, nullptr, 0, 0, 0));
    need(WinHttpReceiveResponse(request.handle, nullptr));
    DWORD status = 0, size = sizeof(status);
    need(WinHttpQueryHeaders(request.handle, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr, &status, &size, nullptr));
    if (status != 200)
        throw Error("the server answered " + std::to_string(status));
    File file{_wfopen(path.c_str(), L"wb"), progress};
    if (!file.file)
        throw Error("cannot write " + usvk::store::text(path));
    std::vector<char> block(1 << 18);
    for (DWORD got = 0;;) {
        need(WinHttpReadData(request.handle, block.data(), DWORD(block.size()), &got));
        if (!got)
            break;
        if (!file.write(block.data(), got))
            throw Error("the download cannot be written");
    }
    file.close();
}

#else

void download(const std::string &url, const fs::path &path, const std::function<void(uint64_t)> &progress)
{
    // Only its fixed binary interface is used, so its headers are not needed.
    void *library = nullptr;
    for (const char *name : {"libcurl.so.4", "libcurl-gnutls.so.4", "libcurl.4.dylib"})
        if ((library = dlopen(name, RTLD_NOW | RTLD_LOCAL)))
            break;
    using Handle = void *;
    const auto init = library ? reinterpret_cast<Handle (*)()>(dlsym(library, "curl_easy_init")) : nullptr;
    const auto option = library ? reinterpret_cast<int (*)(Handle, int, ...)>(dlsym(library, "curl_easy_setopt")) : nullptr;
    const auto perform = library ? reinterpret_cast<int (*)(Handle)>(dlsym(library, "curl_easy_perform")) : nullptr;
    const auto cleanup = library ? reinterpret_cast<void (*)(Handle)>(dlsym(library, "curl_easy_cleanup")) : nullptr;
    const auto explain = library ? reinterpret_cast<const char *(*)(int)>(dlsym(library, "curl_easy_strerror")) : nullptr;
    if (!init || !option || !perform || !cleanup || !explain) {
        const fs::path log = path.string() + ".log";
        const int code = run({"curl", "-fsSL", "--proto", "=https", "-A", "UniversalScalers-Vulkan", "-o", usvk::store::text(path), url}, log);
        if (code)
            throw Error(code < 0 || code == 127 ? "libcurl is not installed" : "the download failed (curl error " + std::to_string(code) + ")");
        return;
    }
    File file{std::fopen(path.c_str(), "wb"), progress};
    if (!file.file)
        throw Error("cannot write " + usvk::store::text(path));
    size_t (*const write)(char *, size_t, size_t, void *) = [](char *data, size_t size, size_t count, void *to) -> size_t {
        return static_cast<File *>(to)->write(data, size * count) ? size * count : 0;
    };
    const Handle handle = init();
    if (!handle)
        throw Error("libcurl does not work");
    option(handle, 10002, url.c_str());               // CURLOPT_URL
    option(handle, 10018, "UniversalScalers-Vulkan"); // CURLOPT_USERAGENT
    option(handle, 20011, write);                     // CURLOPT_WRITEFUNCTION
    option(handle, 10001, &file);                     // CURLOPT_WRITEDATA
    option(handle, 45, 1L);                           // CURLOPT_FAILONERROR
    option(handle, 52, 1L);                           // CURLOPT_FOLLOWLOCATION
    option(handle, 182, 2L);                          // CURLOPT_REDIR_PROTOCOLS: only HTTPS
    option(handle, 78, 30L);                          // CURLOPT_CONNECTTIMEOUT
    option(handle, 19, 1L);                           // CURLOPT_LOW_SPEED_LIMIT, in bytes a second
    option(handle, 20, 30L);                          // CURLOPT_LOW_SPEED_TIME
    const int code = perform(handle);
    cleanup(handle);
    if (code)
        throw Error(std::string("the download failed: ") + explain(code));
    file.close();
}

#endif

} // namespace setup
