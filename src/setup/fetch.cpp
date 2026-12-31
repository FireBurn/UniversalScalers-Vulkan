// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Downloads and converts sets into the folder that games share.
#include "setup.hpp"
#include "usvk_catalog.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iterator>
#include <map>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace usvk::setup {
namespace {

const VendorFile sources[] = {
    {"fsr4", "4.1.2", true, "4a7e895af6e0b615d40a84d59eb8c2b1054ad91cdd0c739567940270d51bdab7", "21eb9a0624e596a3f3e9cc58598306b42333cd9528b7dfbc8de385e623871b68"},
    {"fsr4_mlfg", "4.0.2", true, "d002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4", "4601de5aa1472db00ee21cc348c60ac80c63273ccd0150e2409626d1c615f917"},
    {"xess", "2.0.2", true, "251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7", "3ef95cce2a0bcd2db4ca0b7edc37e93d92c42b4f3b1c8ef87608c2912e743450"},
    {"xefg", "3.0.2", true, "ec5e0c65e075570c6ede72618bb666d0be0c2e10b2ea9762c0fe8cb8e375ab27", "dbdc0b751757a9c0ace8efd267ba92ae9da64914f2d2635ea3767dcc08ffbe45"},
    {"dlss", "310.9.16", true, "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e", "c41dda64775c02ee33aabff2cc9537d0d0e02a3ec92026cf7bac526052bc19a7"},
    {"dlssg", "310.9.16", true, "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7", "7cdbb0987a964eb5bf0941d5a9d4f5cedd1fbdd85737fc29a3956530612747e4"},
    {"dlss5", "310.9.16", true, "2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f", "8e501639a8446c65694348f4804d5375be692764d1ea59e6ed6ff2872be7c41e"},
    {"dlss5", "310.8.0", false, "e16bcf15e16e13f527491cdf7845b2fe6521a738d8f7c9c721866a8496e1fc8e", nullptr},
};

const store::Set &findSet(const std::string &name)
{
    for (const store::Set &set : store::sets)
        if (name == set.name)
            return set;
    throw Error("there is no set called " + name);
}

void convertSet(const std::string &set, const Bytes &dll, const fs::path &out)
{
    if (set == "fsr4")
        convertFsr4(dll, out);
    else if (set == "fsr4_mlfg")
        convertFsr4FrameGeneration(dll, out);
    else if (set == "xess")
        convertXess(dll, out);
    else if (set == "xefg")
        convertXessFrameGeneration(dll, out);
    else if (set == "dlss")
        convertDlss(dll, out);
    else if (set == "dlssg")
        convertDlssFrameGeneration(dll, out);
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

Bytes checkedDownload(const Job &job, const store::Set &set, const char *checksum, const fs::path &path)
{
    const std::string url = cat({set.host, set.file}), label = set.label;
    uint64_t shown = 0;
    download(url, path, [&](uint64_t size) {
        if (size > set.size)
            throw Error("the download is larger than expected");
        if (size * 4 / set.size > shown) {
            shown = size * 4 / set.size;
            job.say(cat({label, ": ", std::to_string(size >> 20), " of ", std::to_string(set.size >> 20), " MB"}));
        }
    });
    Bytes data = readFile(path);
    const bool whole = data.size() == set.size;
    if (whole && fs::path(set.file).extension() == ".zip") {
        job.say(label + ": unpacking");
        data = unzip(data);
    }
    if (!whole || sha256(data) != checksum)
        throw Error("the download is incomplete or not the expected version");
    return data;
}

std::string folderName(const VendorFile &source, const store::Set &set) { return cat({source.version, "-", std::to_string(set.format)}); }

} // namespace

void convert(const VendorFile &source, const Bytes &dll, const fs::path &out)
{
    convertSet(source.set, dll, out);
    if (source.result && resultOf(source.set, out) != source.result)
        throw Error("the converted files differ from the tested ones");
}

void obtain(const Job &job, const VendorFile &source, const Bytes *dll)
{
    const store::Set &set = findSet(source.set);
    const fs::path folder = store::setFolder(job.root, set), target = folder / folderName(source, set);
    const std::string label = set.label;
    fs::create_directories(folder);
    store::Lock turn(folder / ".lock", true, false);
    if (!turn) {
        job.say(label + ": waiting for another program that is preparing it");
        const bool writable = bool(std::ofstream(folder / ".lock", std::ios::app));
        if (!writable)
            throw Error("cannot write to " + store::text(folder));
        while (!(turn = store::Lock(folder / ".lock", true, false))) {
            endIfStopped();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    const std::vector<store::Version> found = store::versions(folder, set.format);
    if (!found.empty() && found[0].numbers >= store::parseVersion(source.version)) {
        job.say(label + ": ready");
        return;
    }
    const fs::path old = job.adopt / set.folder;
    std::error_code error;
    if (!job.adopt.empty() && source.result && fs::is_directory(fs::symlink_status(old, error)) && resultOf(set.name, old) == source.result) {
        fs::rename(old, target, error);
        if (!error) {
            job.say(cat({label, ": moved from ", store::text(old)}));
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
    Bytes data;
    if (!dll) {
        job.say(cat({label, ": downloading from ", set.host + 8, set.file, set.licence ? ", licence " : ", a copy of NVIDIA's file that NVIDIA does not offer itself", set.licence ? set.licence : ""}));
        data = checkedDownload(job, set, source.sha256, work / "source");
        dll = &data;
    }
    job.say(label + ": converting");
    convert(source, *dll, work / "out");
    fs::rename(work / "out", target);
    job.say(label + ": ready");
}

const VendorFile &identify(const Bytes &dll, const std::string &name)
{
    const std::string sum = sha256(dll);
    for (const VendorFile &source : sources)
        if (sum == source.sha256)
            return source;
    throw Error(name + " is not a file, or not a version, that this program knows");
}

bool fetch(const Job &job, const store::Set &set)
try {
    const VendorFile *offered = std::find_if(std::begin(sources), std::end(sources), [&](const VendorFile &source) { return source.offered && !std::strcmp(source.set, set.name); });
    obtain(job, *offered, nullptr);
    return true;
} catch (const Stopped &) {
    throw;
} catch (const std::exception &error) {
    job.say(cat({set.label, ": failed: ", error.what()}));
    return false;
}

bool (*fetchSet)(const Job &job, const store::Set &set) = fetch;

bool clean(const Job &job)
{
    const std::vector<fs::path> removed = store::clean(job.root, std::to_string(USVK_ABI_VERSION));
    for (const fs::path &path : removed)
        job.say("Removed " + store::text(path));
    return !removed.empty();
}

} // namespace usvk::setup
