// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// usvk-setup: does by hand what the library does in a game, and looks after the files that games share.
#include "setup/setup.hpp"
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

using namespace usvk::setup;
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
    "--data FOLDER before any of these uses another shared folder than the usual one.\n"
    "\n"
    "The converted files hold the vendors' code and data under the vendors' licences: do not redistribute them.\n";

void say(const std::string &text)
{
    std::printf("%s\n", text.c_str());
    std::fflush(stdout);
}

void status(const Job &options)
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

void installLibrary(const Job &options, const fs::path &argument)
{
    const fs::path file = fs::canonical(argument), from = file.parent_path();
    const std::string installed = libraryVersion(file);
    const fs::path folder = options.root / "library" / abi, target = folder / installed, work = folder / ".work-library";
    fs::create_directories(folder);
    const store::Lock turn(folder / ".lock", true, true);
    fs::remove_all(work);
    fs::create_directories(work);
    fs::copy_file(file, work / store::libraryName);
    // What else belongs to a build: DLSS 5's shaders and licences.
    std::error_code error;
    for (const char *name : {"dlssnr_shaders", "usvk-setup-licenses.txt"})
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
    Job options;
    options.say = say;
    options.root = store::root();
    bool failed = false;
    for (size_t i = 0; i < arguments.size();) {
        if (arguments[i] == "--adopt" && i + 1 < arguments.size()) {
            options.adopt = store::fromText(arguments[i + 1]);
            arguments.erase(arguments.begin() + ptrdiff_t(i), arguments.begin() + ptrdiff_t(i + 2));
        } else if (arguments[i] == "--data" && i + 1 < arguments.size()) {
            options.root = store::fromText(arguments[i + 1]);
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
        const VendorFile &source = identify(dll, arguments[0]);
        const fs::path out = store::fromText(arguments[1]);
        if (fs::exists(out) && !fs::is_empty(out))
            throw Error(store::text(out) + " is not empty");
        convert(source, dll, out);
        return 0;
    }
    if (options.root.empty())
        throw Error("there is no folder for user data: set USVK_DATA_DIR");
    if (verb == "status" && arguments.empty()) {
        status(options);
    } else if (verb == "clean" && arguments.empty()) {
        if (!clean(options))
            say("Nothing to remove");
    } else if (verb == "fetch") {
        std::vector<const store::Set *> wanted;
        for (const store::Set &set : store::sets)
            if (arguments.empty() || std::find(arguments.begin(), arguments.end(), set.name) != arguments.end())
                wanted.push_back(&set);
        for (const std::string &name : arguments)
            if (std::none_of(wanted.begin(), wanted.end(), [&](const store::Set *set) { return name == set->name; }))
                throw Error("there is no set called " + name);
        clean(options); // makes room first
        for (const store::Set *set : wanted)
            failed = !fetch(options, *set) || failed;
        clean(options);
    } else if (verb == "import" && !arguments.empty()) {
        for (const std::string &name : arguments) {
            const Bytes dll = readFile(store::fromText(name));
            obtain(options, identify(dll, name), &dll);
        }
        clean(options);
    } else if (verb == "install-library" && arguments.size() == 1) {
        installLibrary(options, store::fromText(arguments[0]));
        clean(options);
    } else if (verb == "remove-library" && arguments.empty()) {
        const fs::path folder = options.root / "library" / abi;
        const store::Lock turn(folder / ".lock", true, true);
        for (const store::Version &version : store::versions(folder, 0)) {
            fs::rename(version.path, folder / (".old-" + version.name));
            say("Removed library " + version.name);
        }
        clean(options);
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
