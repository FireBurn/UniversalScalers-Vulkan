// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// usvk-setup: fetches, converts and looks after the files that games using this library share.
#include "setup.hpp"
#include "usvk_store.hpp"
#include "usvk_catalog.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <csignal>
#include <dlfcn.h>
#include <unistd.h>
#endif

using namespace setup;
namespace store = usvk::store;

namespace {

const std::string version = std::to_string(USVK_API_VERSION_MAJOR) + "." + std::to_string(USVK_API_VERSION_MINOR) + "." + std::to_string(USVK_API_VERSION_PATCH);
const std::string abi = std::to_string(USVK_ABI_VERSION);

const char usage[] =
    "usvk-setup looks after the files that games using UniversalScalers-Vulkan share.\n"
    "\n"
    "  usvk-setup                        show what is there and which games use it\n"
    "  usvk-setup fetch [SET...]         download the vendors' files and convert them: fsr4 fsr4_mlfg xess xefg dlss dlssg dlss5\n"
    "  usvk-setup import FILE...         convert a vendor's DLL that you already have\n"
    "  usvk-setup install-library FILE   use this build of the library in every game that has an older one\n"
    "  usvk-setup remove-library         let games use their own again\n"
    "  usvk-setup clean                  remove what no game needs; fetching does this too\n"
    "  usvk-setup convert FILE FOLDER    convert a DLL into FOLDER instead\n"
    "\n"
    "The converted files hold the vendors' code and data under the vendors' licences: do not redistribute them.\n";

constexpr const char *FSR = "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/Kits/FidelityFX/signedbin/";
constexpr const char *FSR_LICENCE = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v2.4.0/docs/license.md";
constexpr const char *XESS = "https://raw.githubusercontent.com/intel/xess/v3.0.2/bin/";
constexpr const char *XESS_LICENCE = "https://github.com/intel/xess/blob/v3.0.2/LICENSE.txt";
constexpr const char *DLSS = "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/";
constexpr const char *DLSS_LICENCE = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

// NVIDIA gives nvngx_dlssnr.dll only to games, so this is a copy that players keep. The checksum is of NVIDIA's signed file.
constexpr const char *DLSS5 = "https://github.com/RankFTW/rhi-repo/releases/download/dlssnr-310.9.16-nvidia/";

// The files each set is made from. `result` is the checksum of what comes out, which must be the same on every machine;
// it leaves out shaders that glslang compiles, as its versions differ.
struct Source {
    const char *set, *version;
    const char *host, *file, *licence; // no host: not offered for download
    uint64_t size;                     // of the download
    const char *sha256, *result;       // of the DLL, which may be in a zip archive, and of what is made from it
};
const Source sources[] = {
    {"fsr4", "4.1.2", FSR, "amd_fidelityfx_upscaler_vk.dll", FSR_LICENCE, 36135696, "4a7e895af6e0b615d40a84d59eb8c2b1054ad91cdd0c739567940270d51bdab7", "21eb9a0624e596a3f3e9cc58598306b42333cd9528b7dfbc8de385e623871b68"},
    {"fsr4_mlfg", "4.0.2", FSR, "amd_fidelityfx_framegeneration_vk.dll", FSR_LICENCE, 36806928, "d002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4", "4601de5aa1472db00ee21cc348c60ac80c63273ccd0150e2409626d1c615f917"},
    {"xess", "2.0.2", XESS, "libxess.dll", XESS_LICENCE, 77795704, "251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7", "3ef95cce2a0bcd2db4ca0b7edc37e93d92c42b4f3b1c8ef87608c2912e743450"},
    {"xefg", "3.0.2", XESS, "libxess_fg.dll", XESS_LICENCE, 22957432, "ec5e0c65e075570c6ede72618bb666d0be0c2e10b2ea9762c0fe8cb8e375ab27", "dbdc0b751757a9c0ace8efd267ba92ae9da64914f2d2635ea3767dcc08ffbe45"},
    {"dlss", "310.9.16", DLSS, "nvngx_dlss.dll", DLSS_LICENCE, 58956912, "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e", "c41dda64775c02ee33aabff2cc9537d0d0e02a3ec92026cf7bac526052bc19a7"},
    {"dlssg", "310.9.16", DLSS, "nvngx_dlssg.dll", DLSS_LICENCE, 7506544, "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7", "7cdbb0987a964eb5bf0941d5a9d4f5cedd1fbdd85737fc29a3956530612747e4"},
    {"dlss5", "310.9.16", DLSS5, "nvngx_dlssnr_310.9.16-nvidia.zip", nullptr, 184678049, "2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f", "8e501639a8446c65694348f4804d5375be692764d1ea59e6ed6ff2872be7c41e"},
    {"dlss5", "310.8.0", nullptr, "nvngx_dlssnr.dll", nullptr, 0, "e16bcf15e16e13f527491cdf7845b2fe6521a738d8f7c9c721866a8496e1fc8e", nullptr},
};

void say(const std::string &text)
{
    std::printf("%s\n", text.c_str());
    std::fflush(stdout);
}

const store::Set &findSet(const std::string &name)
{
    for (const store::Set &set : store::sets)
        if (name == set.name)
            return set;
    throw Error("there is no set called " + name);
}

fs::path glslang()
{
#ifdef _WIN32
    const char *const names[] = {"glslang.exe", "glslangValidator.exe"};
    const char separator = ';';
#else
    const char *const names[] = {"glslang", "glslangValidator"};
    const char separator = ':';
#endif
    std::error_code error;
    if (const char *chosen = std::getenv("USVK_GLSLANG"))
        return chosen;
    std::vector<fs::path> folders{store::programFolder()};
    const char *path = std::getenv("PATH");
    for (std::string rest = path ? path : ""; !rest.empty();) {
        const size_t end = std::min(rest.find(separator), rest.size());
        folders.push_back(rest.substr(0, end));
        rest.erase(0, end + 1);
    }
    for (const fs::path &folder : folders)
        for (const char *name : names)
            if (!folder.empty() && fs::is_regular_file(folder / name, error)) {
#ifndef _WIN32
                if (folder == folders[0] && access((folder / name).c_str(), X_OK) != 0) // lost in a zip file
                    fs::permissions(folder / name, fs::perms::owner_exec, fs::perm_options::add, error);
#endif
                return folder / name;
            }
    throw Error("glslang is not installed");
}

void convert(const std::string &set, const Bytes &dll, const fs::path &out)
{
    const Paths paths{set == "dlss" || set == "dlssg" ? glslang() : fs::path()};
    if (set == "fsr4")
        convertFsr4(dll, out);
    else if (set == "fsr4_mlfg")
        convertFsr4FrameGeneration(dll, out);
    else if (set == "xess")
        convertXess(dll, out);
    else if (set == "xefg")
        convertXessFrameGeneration(dll, out);
    else if (set == "dlss")
        convertDlss(dll, out, paths);
    else if (set == "dlssg")
        convertDlssFrameGeneration(dll, out, paths);
    else
        convertDlss5(dll, out);
}

// The checksum of a folder: of the name and checksum of every file in it that does not depend on glslang.
std::string resultOf(const std::string &set, const fs::path &folder)
{
    std::map<std::string, fs::path> files;
    std::error_code error;
    for (fs::recursive_directory_iterator it(folder, error), end; !error && it != end; it.increment(error))
        if (it->is_regular_file() && it->path().filename().native()[0] != '.' &&
            ((set != "dlss" && set != "dlssg") || it->path().extension() == ".bin"))
            files.emplace(it->path().lexically_relative(folder).generic_string(), it->path());
    std::vector<std::pair<std::string, fs::path>> list(files.begin(), files.end());
    std::vector<std::string> sums(list.size());
    parallel(list.size(), [&](size_t i) { sums[i] = sha256(readFile(list[i].second)); });
    std::string all;
    for (size_t i = 0; i < list.size(); ++i)
        all += cat({sums[i], "  ", list[i].first, "\n"});
    return sha256(all.data(), all.size());
}

void check(const Source &source, const fs::path &folder)
{
    if (source.result && resultOf(source.set, folder) != source.result)
        throw Error("the converted files differ from the tested ones");
}

Bytes checkedDownload(const Source &source, const std::string &label, const fs::path &path)
{
    const std::string url = cat({source.host, source.file});
    uint64_t shown = 0;
    download(url, path, [&](uint64_t size) {
        if (size > source.size)
            throw Error("the download is larger than expected");
        if (size * 4 / source.size > shown) {
            shown = size * 4 / source.size;
            say(cat({label, ": ", std::to_string(size >> 20), " of ", std::to_string(source.size >> 20), " MB"}));
        }
    });
    Bytes data = readFile(path);
    const bool whole = data.size() == source.size;
    if (whole && fs::path(source.file).extension() == ".zip") {
        say(label + ": unpacking");
        data = unzip(data);
    }
    if (!whole || sha256(data) != source.sha256)
        throw Error("the download is incomplete or not the expected version");
    return data;
}

struct Options {
    fs::path root, adopt;
};

std::string folderName(const Source &source, const store::Set &set) { return cat({source.version, "-", std::to_string(set.format)}); }

// Makes a set, or finds that it is there. Another program may be doing the same: then this waits for it.
void obtain(const Options &options, const Source &source, const Bytes *dll)
{
    const store::Set &set = findSet(source.set);
    const fs::path folder = store::setFolder(options.root, set), target = folder / folderName(source, set);
    const std::string label = set.label;
    fs::create_directories(folder);
    store::Lock turn(folder / ".lock", true, false);
    if (!turn) {
        say(label + ": waiting for another program that is preparing it");
        turn = store::Lock(folder / ".lock", true, true);
        if (!turn)
            throw Error("cannot write to " + store::text(folder));
    }
    const std::vector<store::Version> found = store::versions(folder, set.format);
    if (!found.empty() && found[0].numbers >= store::parseVersion(source.version)) {
        say(label + ": ready");
        return;
    }
    const fs::path old = options.adopt / set.folder;
    std::error_code error;
    if (!options.adopt.empty() && source.result && fs::is_directory(fs::symlink_status(old, error)) && resultOf(set.name, old) == source.result) {
        fs::rename(old, target, error);
        if (!error) {
            say(cat({label, ": moved from ", store::text(old)}));
            return;
        }
    }
#ifdef _WIN32
    const fs::path work = folder / (".work-" + std::to_string(GetCurrentProcessId()));
#else
    const fs::path work = folder / (".work-" + std::to_string(getpid()));
#endif
    struct Remove {
        const fs::path &path;
        ~Remove()
        {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } const remove{work};
    fs::create_directories(work);
    if (!dll && (set.name == std::string("dlss") || set.name == std::string("dlssg")))
        glslang(); // before a long download
    Bytes data;
    if (!dll) {
        say(cat({label, ": downloading from ", source.host + 8, source.file, source.licence ? ", licence " : ", a copy of NVIDIA's file that NVIDIA does not offer itself", source.licence ? source.licence : ""}));
        data = checkedDownload(source, label, work / "source");
        dll = &data;
    }
    say(label + ": converting");
    convert(set.name, *dll, work / "out");
    check(source, work / "out");
    fs::rename(work / "out", target);
    say(label + ": ready");
}

const Source &identify(const Bytes &dll, const std::string &name)
{
    const std::string sum = sha256(dll);
    for (const Source &source : sources)
        if (sum == source.sha256)
            return source;
    throw Error(name + " is not a file, or not a version, that this program knows");
}

void clean(const Options &options, bool quiet)
{
    const std::vector<fs::path> removed = store::clean(options.root, abi);
    for (const fs::path &path : removed)
        say("Removed " + store::text(path));
    if (removed.empty() && !quiet)
        say("Nothing to remove");
}

void status(const Options &options)
{
    say(cat({"usvk-setup ", version, ", shared folder ", store::text(options.root)}));
    const auto show = [](const fs::path &path) {
        uint64_t size = 0;
        std::string users;
        std::error_code error;
        std::map<uintmax_t, int> linked;
        for (fs::recursive_directory_iterator it(path, error), end; !error && it != end; it.increment(error)) {
            std::error_code ignored;
            if (it->path().parent_path().filename() == ".used-by")
                users += (users.empty() ? "" : ", ") + it->path().filename().string();
            else if (it->is_regular_file(ignored))
                size += it->file_size(ignored) / std::max<uintmax_t>(1, it->hard_link_count(ignored));
        }
        return cat({std::to_string((size + (1 << 20) - 1) >> 20), " MB", users.empty() ? "" : ", used by ", users});
    };
    for (const store::Set &set : store::sets) {
        const std::vector<store::Version> found = store::versions(store::setFolder(options.root, set), 0);
        if (found.empty())
            say(cat({"  ", set.name, ": ", set.label, ", not here"}));
        for (const store::Version &version : found)
            say(cat({"  ", set.name, ": ", set.label, ", ", version.name, ", ", show(version.path)}));
    }
    for (const store::Version &version : store::versions(options.root / "library" / abi, 0))
        say(cat({"  library ", version.name, ", ", show(version.path)}));
}

// The version and interface of a built library, by asking it.
std::string libraryVersion(const fs::path &file)
{
    using Describe = const char *(*)(unsigned *);
#ifdef _WIN32
    const HMODULE library = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    const Describe describe = library ? reinterpret_cast<Describe>(reinterpret_cast<void *>(GetProcAddress(library, "usvkDescribeLibrary"))) : nullptr;
#else
    void *library = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    const Describe describe = library ? reinterpret_cast<Describe>(dlsym(library, "usvkDescribeLibrary")) : nullptr;
#endif
    if (!describe)
        throw Error(store::text(file) + " is not a shared build of this library, or needs something that is missing");
    unsigned found = 0;
    const std::string described = describe(&found);
    if (found != USVK_ABI_VERSION)
        throw Error(cat({"library ", described, " has interface ", std::to_string(found), ", and this program installs interface ", abi}));
    return described;
}

void installLibrary(const Options &options, const fs::path &argument)
{
    const fs::path file = fs::canonical(argument), from = file.parent_path();
    const std::string installed = libraryVersion(file);
    const fs::path folder = options.root / "library" / abi, target = folder / installed, work = folder / ".work-library";
    fs::create_directories(folder);
    const store::Lock turn(folder / ".lock", true, true);
    fs::remove_all(work);
    fs::create_directories(work);
    fs::copy_file(file, work / store::libraryName);
    // What else belongs to a build: DLSS 5's shaders and this program with its licences and compiler.
    std::error_code error;
    for (const char *name : {"dlssnr_shaders", "usvk-setup", "usvk-setup.exe", "usvk-setup-licenses.txt", "glslang", "glslang.exe"})
        if (fs::exists(from / name, error))
            fs::copy(from / name, work / name, fs::copy_options::recursive);
    if (fs::exists(target)) {
        fs::path old = folder / (".old-" + installed);
        fs::remove_all(old);
        fs::rename(target, old); // a running game keeps the files it has open
        fs::rename(work, target);
        fs::remove_all(old, error);
    } else {
        fs::rename(work, target);
    }
    say(cat({"Library ", installed, " is installed. Games that have an older one use it from their next start; USVK_LIBRARY=builtin prevents that."}));
}

int command(std::vector<std::string> arguments)
{
    Options options;
    options.root = store::root();
    bool failed = false;
    for (size_t i = 0; i < arguments.size();) {
        if (arguments[i] == "--adopt" && i + 1 < arguments.size()) {
            options.adopt = store::fromText(arguments[i + 1]);
            arguments.erase(arguments.begin() + ptrdiff_t(i), arguments.begin() + ptrdiff_t(i + 2));
        } else {
            ++i;
        }
    }
    const std::string verb = arguments.empty() ? "status" : arguments[0];
    if (!arguments.empty())
        arguments.erase(arguments.begin());
    if (verb == "--help" || verb == "-h" || verb == "help") {
        std::fputs(usage, stdout);
        return 0;
    }
    if (verb == "convert" && arguments.size() == 2) {
        const Bytes dll = readFile(store::fromText(arguments[0]));
        const Source &source = identify(dll, arguments[0]);
        const fs::path out = store::fromText(arguments[1]);
        if (fs::exists(out) && !fs::is_empty(out))
            throw Error(store::text(out) + " is not empty");
        convert(source.set, dll, out);
        check(source, out);
        return 0;
    }
    if (options.root.empty())
        throw Error("there is no folder for user data: set USVK_DATA_DIR");
    if (verb == "status" && arguments.empty()) {
        status(options);
    } else if (verb == "clean" && arguments.empty()) {
        clean(options, false);
    } else if (verb == "fetch") {
        std::vector<const Source *> wanted;
        for (const Source &source : sources)
            if (source.host && (arguments.empty() || std::find(arguments.begin(), arguments.end(), source.set) != arguments.end()))
                wanted.push_back(&source);
        for (const std::string &name : arguments)
            if (std::none_of(wanted.begin(), wanted.end(), [&](const Source *source) { return name == source->set; }))
                throw Error("there is no set called " + name);
        clean(options, true); // makes room first
        for (const Source *source : wanted) {
            try {
                obtain(options, *source, nullptr);
            } catch (const std::exception &error) {
                say(cat({findSet(source->set).label, ": failed: ", error.what()}));
                failed = true;
            }
        }
        clean(options, true);
    } else if (verb == "import" && !arguments.empty()) {
        for (const std::string &name : arguments) {
            const Bytes dll = readFile(store::fromText(name));
            obtain(options, identify(dll, name), &dll);
        }
        clean(options, true);
    } else if (verb == "install-library" && arguments.size() == 1) {
        installLibrary(options, store::fromText(arguments[0]));
        clean(options, true);
    } else if (verb == "remove-library" && arguments.empty()) {
        const fs::path folder = options.root / "library" / abi;
        const store::Lock turn(folder / ".lock", true, true);
        for (const store::Version &version : store::versions(folder, 0)) {
            fs::rename(version.path, folder / (".old-" + version.name));
            say("Removed library " + version.name);
        }
        clean(options, true);
    } else {
        std::fputs(usage, stderr);
        return 2;
    }
    return failed ? 1 : 0;
}

} // namespace

#ifdef _WIN32
int wmain(int count, wchar_t **values)
#else
int main(int count, char **values)
#endif
{
    std::vector<std::string> arguments;
    for (int i = 1; i < count; ++i) {
        arguments.push_back(store::text(values[i]));
    }
    try {
        return command(std::move(arguments));
    } catch (const std::exception &error) {
        std::fprintf(stderr, "usvk-setup: %s\n", error.what());
        return 1;
    }
}
