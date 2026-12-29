/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Saves the results of each stage to a file and compares two such files.
 */

#pragma once

#include "internal/usvk_stages.h"
#include "usvk_quality_common.h"

#include <map>

namespace stages {

/* Followed by the number of bytes kept, and those bytes. */
struct Header {
    char name[24];
    uint32_t frame, stage, format, width, height, padding;
    uint64_t bytes;
};

struct Pending {
    Header header;
    VkBuffer buffer;
    VkDeviceMemory memory;
};

inline std::FILE *file = nullptr;
inline uint32_t frame = 0;
inline std::vector<Pending> pending;
inline std::map<std::string, std::vector<uint8_t>> last;

inline uint32_t texelBytes(uint32_t format)
{
    switch (format) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: return 1;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R16_SFLOAT: return 2;
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R32G32_SFLOAT: return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
    default: return 4;
    }
}

inline void hook(VkCommandBuffer cmd, const UsVkStageData *data)
{
    Pending item{};
    std::snprintf(item.header.name, sizeof(item.header.name), "%s", data->name);
    item.header.frame = frame;
    item.header.stage = data->stage;
    item.header.format = uint32_t(data->format);
    item.header.width = data->width;
    item.header.height = data->height;
    item.header.bytes = data->buffer ? data->size
        : uint64_t(data->width) * data->height * texelBytes(uint32_t(data->format));
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = item.header.bytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    check(vkCreateBuffer(device, &info, nullptr, &item.buffer), "stage buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, item.buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size,
        memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    check(vkAllocateMemory(device, &alloc, nullptr, &item.memory), "stage memory");
    check(vkBindBufferMemory(device, item.buffer, item.memory, 0), "stage bind");

    VkMemoryBarrier full{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    const auto wait = [&] {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 1, &full, 0, nullptr, 0, nullptr);
    };
    wait();
    if (data->buffer) {
        const VkBufferCopy copy{0, 0, data->size};
        vkCmdCopyBuffer(cmd, data->buffer, item.buffer, 1, &copy);
    } else {
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {data->width, data->height, 1};
        vkCmdCopyImageToBuffer(cmd, data->image, VK_IMAGE_LAYOUT_GENERAL, item.buffer, 1, &copy);
    }
    wait();
    pending.push_back(item);
}

inline void write(const Header &header, const uint8_t *bytes)
{
    /* Stages share buffers. Only the change since the last stage is kept, so that the file packs small. */
    std::vector<uint8_t> &before = last[header.name];
    before.resize(size_t(header.bytes));
    std::vector<uint8_t> change(before.size());
    for (size_t i = 0; i < change.size(); ++i)
        change[i] = before[i] ^ bytes[i];
    std::memcpy(before.data(), bytes, before.size());
    while (!change.empty() && !change.back())
        change.pop_back();
    const uint64_t kept = change.size();
    if (std::fwrite(&header, sizeof(header), 1, file) != 1 || std::fwrite(&kept, sizeof(kept), 1, file) != 1 ||
        std::fwrite(change.data(), 1, change.size(), file) != change.size()) {
        std::fprintf(stderr, "could not write the stages\n");
        std::exit(1);
    }
}

/* Call once the frame has finished. */
inline void finishFrame()
{
    for (const Pending &item : pending) {
        void *bytes;
        check(vkMapMemory(device, item.memory, 0, VK_WHOLE_SIZE, 0, &bytes), "stage map");
        write(item.header, static_cast<const uint8_t *>(bytes));
        vkDestroyBuffer(device, item.buffer, nullptr);
        vkFreeMemory(device, item.memory, nullptr);
    }
    pending.clear();
    ++frame;
}

inline std::vector<float> decode(const Header &h, const std::vector<uint8_t> &bytes)
{
    std::vector<float> out;
    const auto half = [&](size_t i) { uint16_t v; std::memcpy(&v, &bytes[i], 2); return fromHalf(v); };
    switch (h.format) {
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        for (size_t i = 0; i + 2 <= bytes.size(); i += 2)
            out.push_back(half(i));
        break;
    case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT:
        out.resize(bytes.size() / 4);
        std::memcpy(out.data(), bytes.data(), out.size() * 4);
        break;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        for (size_t i = 0; i + 4 <= bytes.size(); i += 4) {
            uint32_t v;
            std::memcpy(&v, &bytes[i], 4);
            out.push_back(fromHalf(uint16_t((v & 0x7ffu) << 4)));
            out.push_back(fromHalf(uint16_t((v >> 11 & 0x7ffu) << 4)));
            out.push_back(fromHalf(uint16_t((v >> 22) << 5)));
        }
        break;
    case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8_SINT:
        for (uint8_t v : bytes)
            out.push_back(float(int8_t(v)));
        break;
    default:
        for (uint8_t v : bytes)
            out.push_back(float(v));
    }
    return out;
}

/* Prints how far each stage of one file is from the other's. */
inline int compare(const char *firstName, const char *secondName)
{
    std::FILE *files[2] = {std::fopen(firstName, "rb"), std::fopen(secondName, "rb")};
    if (!files[0] || !files[1]) {
        std::fprintf(stderr, "could not open the files\n");
        return 2;
    }
    std::map<std::string, std::vector<uint8_t>> data[2];
    std::printf("frame stage result            differ  error/signal  largest\n");
    for (;;) {
        Header h[2];
        const size_t got[2] = {std::fread(&h[0], sizeof(Header), 1, files[0]), std::fread(&h[1], sizeof(Header), 1, files[1])};
        if (!got[0] && !got[1])
            break;
        if (got[0] != got[1] || std::memcmp(&h[0], &h[1], sizeof(Header)) || h[0].bytes > (uint64_t(1) << 31)) {
            std::fprintf(stderr, "the files are of different runs\n");
            return 2;
        }
        h[0].name[sizeof(h[0].name) - 1] = 0;
        std::vector<float> values[2];
        for (int f = 0; f < 2; ++f) {
            std::vector<uint8_t> change(size_t(h[0].bytes)), &now = data[f][h[0].name];
            uint64_t kept = 0;
            if (std::fread(&kept, sizeof(kept), 1, files[f]) != 1 || kept > change.size() ||
                std::fread(change.data(), 1, size_t(kept), files[f]) != kept) {
                std::fprintf(stderr, "a file is cut short\n");
                return 2;
            }
            now.resize(change.size());
            for (size_t i = 0; i < now.size(); ++i)
                now[i] ^= change[i];
            values[f] = decode(h[0], now);
        }
        double error = 0.0, signal = 0.0, largest = 0.0;
        size_t differ = 0, invalid = 0;
        for (size_t i = 0; i < values[0].size(); ++i) {
            const double a = values[0][i], b = values[1][i];
            if (a == b || (!std::isfinite(a) && !std::isfinite(b)))
                continue;
            ++differ;
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++invalid;
                continue;
            }
            error += (a - b) * (a - b);
            largest = std::max(largest, std::fabs(a - b));
        }
        for (float v : values[0])
            signal += std::isfinite(v) ? double(v) * v : 0.0;
        std::printf("%5u %5u %-16s %6.2f%%  %12.5f  %g", h[0].frame, h[0].stage, h[0].name,
            values[0].empty() ? 0.0 : 100.0 * double(differ) / double(values[0].size()),
            signal > 0.0 ? std::sqrt(error / signal) : 0.0, largest);
        if (invalid)
            std::printf("  (%zu left out: a number in one file only)", invalid);
        std::printf("\n");
    }
    std::fclose(files[0]);
    std::fclose(files[1]);
    return 0;
}

} // namespace stages
