// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Uses what the system has, so that nothing has to come with a game: WinHTTP on Windows, Java's classes in an Android app,
// elsewhere libcurl or, without it, the curl program.
#include "setup.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winhttp.h>
#else
#include <cerrno>
#include <csignal>
#include <dlfcn.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __ANDROID__
#include <jni.h>
#endif
extern char **environ;
#endif

namespace usvk::setup {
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
    void write(const void *data, size_t bytes)
    {
        endIfStopped();
        if (std::fwrite(data, 1, bytes, file) != bytes)
            throw Error("the download cannot be written");
        size += bytes;
        progress(size);
    }
    void close()
    {
        std::FILE *old = file;
        file = nullptr;
        if (std::fclose(old))
            throw Error("the download cannot be written");
    }
};

#ifdef __ANDROID__
// Ends a wait for the network, which cannot look at `endIfStopped` itself, by calling `end` from another thread.
class Watch {
public:
    explicit Watch(std::function<void()> end)
        : end_(std::move(end)), stop_(stopFlag()), thread_([this] {
              std::unique_lock<std::mutex> hold(lock_);
              while (!wake_.wait_for(hold, std::chrono::milliseconds(100), [this] { return done_; }))
                  if (stop_ && *stop_) {
                      end_();
                      return;
                  }
          })
    {
    }
    ~Watch()
    {
        {
            const std::lock_guard<std::mutex> hold(lock_);
            done_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }

private:
    const std::function<void()> end_;
    const std::atomic<bool> *const stop_;
    std::mutex lock_;
    std::condition_variable wake_;
    bool done_ = false;
    std::thread thread_;
};
#endif

} // namespace

#ifdef _WIN32

namespace {

// A request that runs beside this thread, as WinHTTP cannot be interrupted while it waits itself. WinHTTP may use this
// after the request was given up, so it is shared with it.
struct Request {
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr), closed = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    DWORD error = 0, size = 0;
    std::vector<char> block = std::vector<char>(1 << 18);

    ~Request()
    {
        CloseHandle(done);
        CloseHandle(closed);
    }
};

void CALLBACK requestChanged(HINTERNET, DWORD_PTR context, DWORD status, void *information, DWORD length)
{
    const auto *const kept = reinterpret_cast<std::shared_ptr<Request> *>(context);
    if (!kept)
        return;
    Request &request = **kept;
    switch (status) {
    case WINHTTP_CALLBACK_STATUS_REQUEST_ERROR:
        request.error = static_cast<WINHTTP_ASYNC_RESULT *>(information)->dwError;
        SetEvent(request.done);
        break;
    case WINHTTP_CALLBACK_STATUS_READ_COMPLETE:
        request.size = length;
        [[fallthrough]];
    case WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE:
    case WINHTTP_CALLBACK_STATUS_HEADERS_AVAILABLE:
        SetEvent(request.done);
        break;
    case WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING: // the last one
        SetEvent(request.closed);
        delete kept;
        break;
    }
}

} // namespace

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
    const auto fail = [](DWORD error) { throw Error("the download failed (Windows error " + std::to_string(error) + ")"); };
    const auto need = [&](bool ok) {
        if (!ok)
            fail(GetLastError());
    };
    const std::wstring address(url.begin(), url.end());
    wchar_t host[256];
    URL_COMPONENTS parts = {};
    parts.dwStructSize = sizeof(parts);
    parts.lpszHostName = host;
    parts.dwHostNameLength = 256;
    parts.dwUrlPathLength = DWORD(-1);
    need(WinHttpCrackUrl(address.c_str(), 0, 0, &parts));
    const Handle session{WinHttpOpen(L"UniversalScalers-Vulkan", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, nullptr, nullptr, WINHTTP_FLAG_ASYNC)};
    need(session.handle);
    const Handle server{WinHttpConnect(session.handle, host, parts.nPort, 0)};
    need(server.handle);
    const auto state = std::make_shared<Request>();
    struct Close {
        Request &state;
        bool told = false; // WinHTTP says when it no longer needs `state`
        ~Close()
        {
            if (told)
                WaitForSingleObject(state.closed, 2000);
        }
    } closing{*state};
    const Handle request{WinHttpOpenRequest(server.handle, L"GET", parts.lpszUrlPath, nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE)};
    need(request.handle);
    need(WinHttpSetStatusCallback(request.handle, requestChanged, WINHTTP_CALLBACK_FLAG_ALL_COMPLETIONS | WINHTTP_CALLBACK_FLAG_HANDLES, 0) != WINHTTP_INVALID_STATUS_CALLBACK);
    auto kept = std::make_unique<std::shared_ptr<Request>>(state);
    DWORD_PTR context = reinterpret_cast<DWORD_PTR>(kept.get());
    need(WinHttpSetOption(request.handle, WINHTTP_OPTION_CONTEXT_VALUE, &context, sizeof(context)));
    (void)kept.release();
    closing.told = true;
    const auto finish = [&](bool started) {
        need(started);
        while (WaitForSingleObject(state->done, 100) == WAIT_TIMEOUT)
            endIfStopped();
        if (state->error)
            fail(state->error);
    };
    finish(WinHttpSendRequest(request.handle, nullptr, 0, nullptr, 0, 0, context));
    finish(WinHttpReceiveResponse(request.handle, nullptr));
    DWORD status = 0, size = sizeof(status);
    need(WinHttpQueryHeaders(request.handle, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr, &status, &size, nullptr));
    if (status != 200)
        throw Error("the server answered " + std::to_string(status));
    File file{_wfopen(path.c_str(), L"wb"), progress};
    if (!file.file)
        throw Error("cannot write " + store::text(path));
    for (;;) {
        finish(WinHttpReadData(request.handle, state->block.data(), DWORD(state->block.size()), nullptr));
        if (!state->size)
            break;
        file.write(state->block.data(), state->size);
    }
    file.close();
}

#else

namespace {

#ifdef __ANDROID__
// Through java.net.URL. False outside an app, where there is no Java.
bool downloadWithJava(const std::string &url, const fs::path &path, const std::function<void(uint64_t)> &progress)
{
    void *library = dlopen("libnativehelper.so", RTLD_NOW); // which apps may use from Android 12
    using Find = jint (*)(JavaVM **, jsize, jsize *);
    const Find find = reinterpret_cast<Find>(dlsym(library ? library : RTLD_DEFAULT, "JNI_GetCreatedJavaVMs"));
    JavaVM *vm = nullptr;
    jsize count = 0;
    if (!find || find(&vm, 1, &count) != JNI_OK || count < 1)
        return false;
    struct Attached {
        JavaVM *vm;
        JNIEnv *env = nullptr;
        explicit Attached(JavaVM *machine) : vm(machine) { vm->AttachCurrentThread(&env, nullptr); }
        ~Attached() { vm->DetachCurrentThread(); }
    } const attached(vm);
    JNIEnv *const env = attached.env;
    if (!env)
        return false;
    const auto need = [&](bool ok) {
        const jthrowable thrown = env->ExceptionOccurred();
        if (!thrown && ok)
            return;
        env->ExceptionClear();
        endIfStopped();
        std::string text = "the download failed";
        if (thrown)
            if (const auto line = static_cast<jstring>(env->CallObjectMethod(thrown, env->GetMethodID(env->GetObjectClass(thrown), "toString", "()Ljava/lang/String;"))))
                if (const char *characters = env->GetStringUTFChars(line, nullptr)) {
                    text += cat({": ", characters});
                    env->ReleaseStringUTFChars(line, characters);
                }
        env->ExceptionClear();
        throw Error(text);
    };
    const auto method = [&](jobject object, const char *name, const char *type) {
        const jmethodID id = env->GetMethodID(env->GetObjectClass(object), name, type);
        need(id);
        return id;
    };
    const jclass addressClass = env->FindClass("java/net/URL");
    need(addressClass);
    const jmethodID make = env->GetMethodID(addressClass, "<init>", "(Ljava/lang/String;)V");
    need(make);
    const jobject address = env->NewObject(addressClass, make, env->NewStringUTF(url.c_str()));
    need(address);
    const jobject connection = env->CallObjectMethod(address, method(address, "openConnection", "()Ljava/net/URLConnection;"));
    need(connection);
    // Android follows redirections only to the same protocol, so it stays with HTTPS.
    env->CallVoidMethod(connection, method(connection, "setConnectTimeout", "(I)V"), 30000);
    need(true);
    env->CallVoidMethod(connection, method(connection, "setReadTimeout", "(I)V"), 30000);
    need(true);
    env->CallVoidMethod(connection, method(connection, "setRequestProperty", "(Ljava/lang/String;Ljava/lang/String;)V"),
                        env->NewStringUTF("User-Agent"), env->NewStringUTF("UniversalScalers-Vulkan"));
    need(true);
    const jmethodID disconnect = method(connection, "disconnect", "()V");
    const jobject shared = env->NewGlobalRef(connection);
    need(shared);
    struct End {
        JNIEnv *env;
        jobject shared;
        jmethodID disconnect;
        ~End()
        {
            env->ExceptionClear();
            env->CallVoidMethod(shared, disconnect);
            env->ExceptionClear();
            env->DeleteGlobalRef(shared);
        }
    } const end{env, shared, disconnect};
    const Watch watch([vm, shared, disconnect] {
        const Attached other(vm);
        if (other.env) {
            other.env->CallVoidMethod(shared, disconnect);
            other.env->ExceptionClear();
        }
    });
    const jint status = env->CallIntMethod(connection, method(connection, "getResponseCode", "()I"));
    need(true);
    if (status != 200)
        throw Error("the server answered " + std::to_string(status));
    const jobject stream = env->CallObjectMethod(connection, method(connection, "getInputStream", "()Ljava/io/InputStream;"));
    need(stream);
    const jmethodID read = method(stream, "read", "([B)I");
    const jbyteArray block = env->NewByteArray(1 << 17);
    need(block);
    File file{std::fopen(path.c_str(), "wb"), progress};
    if (!file.file)
        throw Error("cannot write " + store::text(path));
    std::vector<jbyte> bytes(1 << 17);
    for (;;) {
        const jint got = env->CallIntMethod(stream, read, block);
        need(true);
        if (got < 0)
            break;
        env->GetByteArrayRegion(block, 0, got, bytes.data());
        need(true);
        file.write(bytes.data(), size_t(got));
    }
    file.close();
    return true;
}
#endif

void downloadWithProgram(const std::string &url, const fs::path &path, const std::function<void(uint64_t)> &progress)
{
    const std::string to = store::text(path);
    const char *const values[] = {"curl", "-fsSL", "--proto", "=https", "--connect-timeout", "30", "--speed-limit", "1", "--speed-time", "30",
                                  "-A", "UniversalScalers-Vulkan", "-o", to.c_str(), url.c_str(), nullptr};
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    for (int output : {STDOUT_FILENO, STDERR_FILENO})
        posix_spawn_file_actions_addopen(&actions, output, "/dev/null", O_WRONLY, 0);
    // This thread has signals blocked and a game may ignore them; the program needs them.
    posix_spawnattr_t attributes;
    sigset_t none, usual;
    sigemptyset(&none);
    sigemptyset(&usual);
    sigaddset(&usual, SIGPIPE);
    sigaddset(&usual, SIGTERM);
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
    posix_spawnattr_setsigmask(&attributes, &none);
    posix_spawnattr_setsigdefault(&attributes, &usual);
    pid_t child = 0;
    const int result = posix_spawnp(&child, values[0], &actions, &attributes, const_cast<char **>(values), environ);
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    if (result)
        throw Error("neither libcurl nor curl is installed");
    int status = 0;
    try {
        for (pid_t ended; (ended = waitpid(child, &status, WNOHANG)) != child;) {
            if (ended < 0 && errno != EINTR) {
                status = 0; // the game reaps every child itself: the checksum will tell
                break;
            }
            endIfStopped();
            std::error_code none_yet;
            const uintmax_t size = fs::file_size(path, none_yet);
            if (!none_yet)
                progress(size);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    } catch (...) {
        kill(child, SIGTERM);
        while (waitpid(child, &status, 0) < 0 && errno == EINTR)
            ;
        throw;
    }
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (code)
        throw Error(code == 127 ? "neither libcurl nor curl is installed" : "the download failed (curl error " + std::to_string(code) + ")");
}

} // namespace

void download(const std::string &url, const fs::path &path, const std::function<void(uint64_t)> &progress)
{
#ifdef __ANDROID__
    if (downloadWithJava(url, path, progress))
        return;
#endif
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
    if (!init || !option || !perform || !cleanup || !explain)
        return downloadWithProgram(url, path, progress);
    struct Transfer {
        File file;
        std::exception_ptr error; // libcurl is C, which exceptions may not pass through
    } transfer{{std::fopen(path.c_str(), "wb"), progress}, nullptr};
    if (!transfer.file.file)
        throw Error("cannot write " + store::text(path));
    size_t (*const write)(char *, size_t, size_t, void *) = [](char *data, size_t size, size_t count, void *user) -> size_t {
        Transfer &to = *static_cast<Transfer *>(user);
        try {
            to.file.write(data, size * count);
            return size * count;
        } catch (...) {
            to.error = std::current_exception();
            return 0;
        }
    };
    // Called about once a second even when nothing arrives.
    int (*const look)(void *, int64_t, int64_t, int64_t, int64_t) = [](void *user, int64_t, int64_t, int64_t, int64_t) {
        try {
            endIfStopped();
            return 0;
        } catch (...) {
            static_cast<Transfer *>(user)->error = std::current_exception();
            return 1;
        }
    };
    const Handle handle = init();
    if (!handle)
        throw Error("libcurl does not work");
    option(handle, 10002, url.c_str());               // CURLOPT_URL
    option(handle, 10018, "UniversalScalers-Vulkan"); // CURLOPT_USERAGENT
    option(handle, 20011, write);                     // CURLOPT_WRITEFUNCTION
    option(handle, 10001, &transfer);                 // CURLOPT_WRITEDATA
    option(handle, 20219, look);                      // CURLOPT_XFERINFOFUNCTION
    option(handle, 10057, &transfer);                 // CURLOPT_XFERINFODATA
    option(handle, 43, 0L);                           // CURLOPT_NOPROGRESS
    option(handle, 99, 1L);                           // CURLOPT_NOSIGNAL
    option(handle, 45, 1L);                           // CURLOPT_FAILONERROR
    option(handle, 52, 1L);                           // CURLOPT_FOLLOWLOCATION
    option(handle, 182, 2L);                          // CURLOPT_REDIR_PROTOCOLS: only HTTPS
    option(handle, 78, 30L);                          // CURLOPT_CONNECTTIMEOUT
    option(handle, 19, 1L);                           // CURLOPT_LOW_SPEED_LIMIT, in bytes a second
    option(handle, 20, 30L);                          // CURLOPT_LOW_SPEED_TIME
    const int code = perform(handle);
    cleanup(handle);
    if (transfer.error)
        std::rethrow_exception(transfer.error);
    if (code)
        throw Error(std::string("the download failed: ") + explain(code));
    transfer.file.close();
}

#endif

} // namespace usvk::setup
