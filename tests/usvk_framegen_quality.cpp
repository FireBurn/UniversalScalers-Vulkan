/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Generates frames between those of a ray-traced moving scene and compares them
 * with the scene rendered at the generated moment.
 *
 * usvk_framegen_quality fsr3|fsr4|dlss|xess ASSET_DIR [--device NAME] [--size WxH] [--render WxH]
 *     [--frames N] [--generated N] [--linear 0|1] [--dump PREFIX] [--min-gain DB] [--replay DIR]
 *     [--save DIR] [--inverted 0|1] [--color-only 0|1] [--format rgba8|bgra8|rgba8-srgb|bgra8-srgb|rgb10|bgr10|rgba16f]
 *     [--skip N]
 *
 * --replay reads frameN-{color.rgba8,motion.rg32f,depth.r32f,expected.rgba8} instead of
 * rendering the scene, and compares with the expected frames. --save writes such a set.
 * --skip generates nothing from the first N frames, only prepares them.
 */

#include "usvk_framegen.h"
#include "usvk_quality_common.h"

namespace {

std::vector<uint8_t> readFile(const std::string &path)
{
    std::vector<uint8_t> out;
    if (FILE *file = std::fopen(path.c_str(), "rb")) {
        std::fseek(file, 0, SEEK_END);
        out.resize(size_t(std::ftell(file)));
        std::rewind(file);
        if (std::fread(out.data(), 1, out.size(), file) != out.size())
            out.clear();
        std::fclose(file);
    }
    return out;
}

float encode(float x)
{
    x = std::clamp(x * 0.5f, 0.0f, 1.0f);
    return x <= 0.0031308f ? x * 12.92f : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

float decode(float x)
{
    return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f);
}

Camera cameraBetween(double frame)
{
    const float t = float(frame) * 4.0f;
    return {{0.013f * t, 0.1f + 0.002f * t, 0.01f * t}, 0.0011f * t};
}

/* Display-encoded 8-bit picture of the scene. */
std::vector<uint8_t> render(double frame, uint32_t width, uint32_t height)
{
    std::vector<uint8_t> out(size_t(width) * height * 4u, 255);
    uint8_t *data = out.data();
    const Camera camera = cameraBetween(frame);
    parallelRows(height, [=](uint32_t y) {
        for (uint32_t x = 0; x < width; ++x) {
            Vec sum{0, 0, 0};
            for (int s = 0; s < 4; ++s)
                sum = sum + trace(camera, (float(x) + 0.25f + 0.5f * float(s & 1)) / float(width),
                    (float(y) + 0.25f + 0.5f * float(s >> 1)) / float(height), float(width) / float(height)).colour * 0.25f;
            const float rgb[3] = {sum.x, sum.y, sum.z};
            for (int c = 0; c < 3; ++c)
                data[(size_t(y) * width + x) * 4 + c] = uint8_t(std::lround(encode(rgb[c]) * 255.0f));
        }
    });
    return out;
}

struct Format {
    const char *name;
    VkFormat format;
    int red, blue, bits; /* 16: half floats */
};

const Format kFormats[] = {
    {"rgba8", VK_FORMAT_R8G8B8A8_UNORM, 0, 2, 8}, {"bgra8", VK_FORMAT_B8G8R8A8_UNORM, 2, 0, 8},
    {"rgba8-srgb", VK_FORMAT_R8G8B8A8_SRGB, 0, 2, 8}, {"bgra8-srgb", VK_FORMAT_B8G8R8A8_SRGB, 2, 0, 8},
    {"rgb10", VK_FORMAT_A2B10G10R10_UNORM_PACK32, 0, 2, 10}, {"bgr10", VK_FORMAT_A2R10G10B10_UNORM_PACK32, 2, 0, 10},
    {"rgba16f", VK_FORMAT_R16G16B16A16_SFLOAT, 0, 2, 16}};

/* The value of a channel, 0 to 1, in a picture of the format, and back. */
void put(void *data, size_t pixel, int channel, const Format &f, float value)
{
    const int place = channel == 0 ? f.red : channel == 2 ? f.blue : channel;
    if (f.bits == 16)
        static_cast<uint16_t *>(data)[pixel * 4 + size_t(channel)] = toHalf(value);
    else if (f.bits == 8)
        static_cast<uint8_t *>(data)[pixel * 4 + size_t(place)] = uint8_t(std::lround(value * 255.0f));
    else if (channel == 3)
        static_cast<uint32_t *>(data)[pixel] |= 3u << 30;
    else
        static_cast<uint32_t *>(data)[pixel] |= uint32_t(std::lround(value * 1023.0f)) << (10 * place);
}

float get(const void *data, size_t pixel, int channel, const Format &f)
{
    const int place = channel == 0 ? f.red : channel == 2 ? f.blue : channel;
    return f.bits == 16 ? fromHalf(static_cast<const uint16_t *>(data)[pixel * 4 + size_t(channel)])
        : f.bits == 8 ? float(static_cast<const uint8_t *>(data)[pixel * 4 + size_t(place)]) / 255.0f
        : float(static_cast<const uint32_t *>(data)[pixel] >> (10 * place) & 1023u) / 1023.0f;
}

double psnr8(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
{
    double error = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        if (i % 4 != 3) {
            const double d = double(a[i]) - double(b[i]);
            error += d * d;
        }
    return 10.0 * std::log10(255.0 * 255.0 / std::max(error / (double(a.size()) * 0.75), 1e-9));
}

void writePicture(const std::string &path, uint32_t width, uint32_t height, const std::vector<uint8_t> &rgba)
{
    if (FILE *file = std::fopen(path.c_str(), "wb")) {
        std::fprintf(file, "P6\n%u %u\n255\n", width, height);
        for (size_t i = 0; i < rgba.size(); ++i)
            if (i % 4 != 3)
                std::fputc(rgba[i], file);
        std::fclose(file);
    }
}

void writeFile(const std::string &path, const void *data, size_t size)
{
    if (FILE *file = std::fopen(path.c_str(), "wb")) {
        std::fwrite(data, 1, size, file);
        std::fclose(file);
    }
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    return values.empty() ? 0.0 : values[values.size() / 2];
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s fsr3|fsr4|dlss|xess ASSET_DIR [options]\n", argv[0]);
        return 2;
    }
    std::string deviceName, dump, replay, save, formatName;
    uint32_t w = 1280, h = 720, rw = 640, rh = 360;
    int frames = 8, generated = 1, skip = 0;
    bool linear = true, inverted = false, colorOnly = false;
    double minGain = -1000.0;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string option = argv[i], value = argv[i + 1];
        if (option == "--device") deviceName = value;
        else if (option == "--size") std::sscanf(argv[i + 1], "%ux%u", &w, &h);
        else if (option == "--render") std::sscanf(argv[i + 1], "%ux%u", &rw, &rh);
        else if (option == "--frames") frames = std::atoi(argv[i + 1]);
        else if (option == "--generated") generated = std::atoi(argv[i + 1]);
        else if (option == "--linear") linear = std::atoi(argv[i + 1]) != 0;
        else if (option == "--dump") dump = value;
        else if (option == "--min-gain") minGain = std::atof(argv[i + 1]);
        else if (option == "--replay") replay = value;
        else if (option == "--inverted") inverted = std::atoi(argv[i + 1]) != 0;
        else if (option == "--save") save = value;
        else if (option == "--color-only") colorOnly = value != "0";
        else if (option == "--format") formatName = value;
        else if (option == "--skip") skip = std::atoi(argv[i + 1]);
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    const std::string name = argv[1];
    const UsVkFrameGenBackend backend = name == "dlss" ? USVK_FRAMEGEN_BACKEND_DLSS
        : name == "xess" ? USVK_FRAMEGEN_BACKEND_XESS
        : name == "fsr4" ? USVK_FRAMEGEN_BACKEND_FSR4_ML : USVK_FRAMEGEN_BACKEND_FSR3;
    if (formatName.empty())
        formatName = replay.empty() ? "rgba16f" : "rgba8"; /* captured pictures are 8-bit, and the network notices */
    const Format *const chosen = std::find_if(std::begin(kFormats), std::end(kFormats),
        [&](const Format &f) { return formatName == f.name; });
    if (chosen == std::end(kFormats)) {
        std::fprintf(stderr, "unknown format %s\n", formatName.c_str());
        return 2;
    }
    const Format &layout = *chosen;
    const VkFormat format = layout.format;
    if (layout.bits != 16)
        linear = false;
    if (!openDevice(deviceName))
        return 77;

    UsVkAssetLoader loader;
    usvkAssetLoaderInitDirectory(&loader, argv[2]);
    UsVkInstalledAssets assets;
    usvkProbeInstalledAssets(&loader, &assets);
    const char *reason = "";
    if (!usvkCheckFrameGenBackendSupport(&capabilities, &assets, backend, &reason)) {
        std::printf("%s frame generation on %s: unavailable (%s)\n", argv[1], props.deviceName, reason);
        return 77;
    }

    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags inputUsage = usage;
    if (layout.format == VK_FORMAT_R8G8B8A8_SRGB || layout.format == VK_FORMAT_B8G8R8A8_SRGB)
        usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT);
    char why[256] = "";
    UsVkFrameGenCreateInfo create{};
    create.physicalDevice = physicalDevice;
    create.device = device;
    create.instance = instance;
    create.getInstanceProcAddr = testInstanceProcAddr();
    create.getDeviceProcAddr = testDeviceProcAddr(instance);
    if (!colorOnly) {
        create.maxRenderWidth = rw;
        create.maxRenderHeight = rh;
    }
    create.errorText = why;
    create.errorTextSize = sizeof(why);
    create.displayWidth = w;
    create.displayHeight = h;
    create.colorFormat = format;
    create.flags = (linear ? USVK_FRAMEGEN_FLAG_LINEAR_COLOR : 0u) | (inverted ? USVK_FRAMEGEN_FLAG_DEPTH_INVERTED : 0u) |
        (colorOnly ? USVK_FRAMEGEN_FLAG_COLOR_ONLY : 0u);
    create.backend = backend;
    create.assetLoader = &loader;
    UsVkFrameGenContext *context = nullptr;
    const UsVkResult created = usvkFrameGenCreate(&create, &context);
    if (created != USVK_OK) {
        std::printf("%s frame generation on %s: create failed (%s)\n", argv[1], props.deviceName, why);
        return 1;
    }

    const GpuImage colour = makeImage(w, h, format, usage), depth = makeImage(rw, rh, VK_FORMAT_R32_SFLOAT);
    const GpuImage motion = makeImage(rw, rh, VK_FORMAT_R32G32_SFLOAT);
    std::vector<GpuImage> outputs;
    for (int i = 0; i < generated; ++i)
        outputs.push_back(makeImage(w, h, format, usage));
    const VkDeviceSize pixels = VkDeviceSize(w) * h, renderPixels = VkDeviceSize(rw) * rh;
    const VkDeviceSize motionOffset = pixels * 8u * VkDeviceSize(generated + 1), depthOffset = motionOffset + renderPixels * 8u;
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = depthOffset + renderPixels * 4u;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer;
    check(vkCreateBuffer(device, &bufferInfo, nullptr, &buffer), "buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = memoryType(req.memoryTypeBits, coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (type == UINT32_MAX)
        type = memoryType(req.memoryTypeBits, coherent);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, type};
    VkDeviceMemory memory;
    check(vkAllocateMemory(device, &alloc, nullptr, &memory), "buffer memory");
    check(vkBindBufferMemory(device, buffer, memory, 0), "buffer bind");
    uint8_t *mapped;
    check(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void **>(&mapped)), "map");

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = family;
    VkCommandPool pool;
    check(vkCreateCommandPool(device, &poolInfo, nullptr, &pool), "command pool");
    VkCommandBufferAllocateInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
        VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device, &cmdInfo, &cmd), "command buffer");
    VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = 3;
    VkQueryPool queries;
    check(vkCreateQueryPool(device, &queryInfo, nullptr, &queries), "query pool");

    std::vector<uint8_t> picture, previous;
    std::vector<double> prepareTimes, dispatchTimes;
    double total = 0.0, totalBase = 0.0, worst = 1000.0;
    int compared = 0;
    size_t broken = 0;
    for (int frame = 0; frame < frames; ++frame) {
        float *motionData = reinterpret_cast<float *>(mapped + motionOffset);
        float *depthData = reinterpret_cast<float *>(mapped + depthOffset);
        const std::string prefix = replay + "/frame" + std::to_string(frame);
        previous = picture;
        if (replay.empty()) {
            picture = render(frame, w, h);
            const Camera camera = cameraBetween(frame), before = cameraBetween(std::max(frame - 1, 0));
            const float aspect = float(w) / float(h);
            const uint32_t width = rw, height = rh;
            parallelRows(rh, [=](uint32_t y) {
                const float scale = std::tan(kFov * 0.5f);
                for (uint32_t x = 0; x < width; ++x) {
                    const size_t i = size_t(y) * width + x;
                    const float u = (float(x) + 0.5f) / float(width), v = (float(y) + 0.5f) / float(height);
                    const Sample s = trace(camera, u, v, aspect);
                    depthData[i] = std::clamp(kFar / (kFar - kNear) * (1.0f - kNear / s.depth), 0.0f, 1.0f);
                    const Vec p = before.toView(s.world - before.position);
                    motionData[i * 2] = (0.5f + 0.5f * p.x / (p.z * scale * aspect) - u) * float(width);
                    motionData[i * 2 + 1] = (0.5f - 0.5f * p.y / (p.z * scale) - v) * float(height);
                }
            });
        } else {
            picture = readFile(prefix + "-color.rgba8");
            const auto m = readFile(prefix + "-motion.rg32f"), d = readFile(prefix + "-depth.r32f");
            if (picture.size() != pixels * 4u || m.size() != renderPixels * 8u || d.size() != renderPixels * 4u) {
                std::fprintf(stderr, "%s: missing or wrong size\n", prefix.c_str());
                return 1;
            }
            std::memcpy(motionData, m.data(), m.size());
            std::memcpy(depthData, d.data(), d.size());
        }
        if (!save.empty()) {
            const std::string path = save + "/frame" + std::to_string(frame);
            writeFile(path + "-color.rgba8", picture.data(), picture.size());
            writeFile(path + "-motion.rg32f", motionData, renderPixels * 8u);
            writeFile(path + "-depth.r32f", depthData, renderPixels * 4u);
        }
        if (inverted)
            for (size_t i = 0; i < renderPixels; ++i)
                depthData[i] = 1.0f - depthData[i];
        uint16_t table[256];
        for (int i = 0; i < 256; ++i)
            table[i] = toHalf(linear ? decode(float(i) / 255.0f) : float(i) / 255.0f);
        uint16_t *colourData = reinterpret_cast<uint16_t *>(mapped);
        std::memset(mapped, 0, size_t(pixels) * 4u);
        for (size_t i = 0; i < picture.size(); ++i)
            if (layout.bits != 16)
                put(mapped, i / 4, int(i % 4), layout, float(picture[i]) / 255.0f);
            else
                colourData[i] = i % 4 == 3 ? toHalf(1.0f) : table[picture[i]];

        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd, &begin), "begin");
        std::vector<VkImage> images = {colour.image, motion.image, depth.image};
        for (const GpuImage &image : outputs)
            images.push_back(image.image);
        std::vector<VkImageMemoryBarrier> barriers;
        for (VkImage image : images) {
            VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            barriers.push_back(barrier);
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, uint32_t(barriers.size()), barriers.data());
        const auto region = [](VkDeviceSize offset, uint32_t width, uint32_t height) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = offset;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {width, height, 1};
            return copy;
        };
        const VkBufferImageCopy uploads[3] = {region(0, w, h), region(motionOffset, rw, rh), region(depthOffset, rw, rh)};
        for (int i = 0; i < 3; ++i)
            vkCmdCopyBufferToImage(cmd, buffer, images[size_t(i)], VK_IMAGE_LAYOUT_GENERAL, 1, &uploads[i]);
        VkMemoryBarrier full{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        const auto wait = [&] {
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0, 1, &full, 0, nullptr, 0, nullptr);
        };
        wait();

        UsVkFrameGenPrepareDesc prepare{};
        prepare.commandBuffer = cmd;
        prepare.frameIndex = uint64_t(frame) + 1u;
        prepare.reset = frame == 0;
        prepare.color = {colour.image, format, w, h, VK_IMAGE_LAYOUT_GENERAL, usage};
        if (!colorOnly) {
            prepare.depth = {depth.image, VK_FORMAT_R32_SFLOAT, rw, rh, VK_IMAGE_LAYOUT_GENERAL, inputUsage};
            prepare.motionVectors = {motion.image, VK_FORMAT_R32G32_SFLOAT, rw, rh, VK_IMAGE_LAYOUT_GENERAL, inputUsage};
            prepare.renderWidth = rw;
            prepare.renderHeight = rh;
            prepare.motionVectorScaleX = prepare.motionVectorScaleY = 1.0f;
            prepare.cameraNear = kNear;
            prepare.cameraFar = kFar;
            prepare.viewSpaceToMeters = 1.0f;
            prepare.cameraVerticalFovRadians = kFov;
            const Camera camera = cameraBetween(frame);
            const Vec up{0, 1, 0}, right = camera.toWorld({1, 0, 0}), forward = camera.toWorld({0, 0, 1});
            std::memcpy(prepare.cameraPosition, &camera.position, 12);
            std::memcpy(prepare.cameraUp, &up, 12);
            std::memcpy(prepare.cameraRight, &right, 12);
            std::memcpy(prepare.cameraForward, &forward, 12);
        }
        prepare.frameTimeMilliseconds = 16.667f;
        prepare.minLuminance = 0.0f;
        prepare.maxLuminance = 80.0f;
        prepare.transferFunction = linear ? USVK_FRAMEGEN_TRANSFER_SCRGB : USVK_FRAMEGEN_TRANSFER_SRGB;
        vkCmdResetQueryPool(cmd, queries, 0, 3);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 0);
        UsVkResult result = usvkFrameGenPrepare(context, &prepare);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 1);
        for (int i = 0; i < generated && result == USVK_OK && frame >= skip; ++i) {
            UsVkFrameGenDispatchDesc dispatch{};
            dispatch.commandBuffer = cmd;
            dispatch.frameIndex = prepare.frameIndex;
            dispatch.reset = frame == 0;
            dispatch.color = prepare.color;
            dispatch.output = {outputs[size_t(i)].image, format, w, h, VK_IMAGE_LAYOUT_GENERAL, usage};
            dispatch.frameTimeMilliseconds = prepare.frameTimeMilliseconds;
            if (!colorOnly) {
                dispatch.displayWidth = w;
                dispatch.displayHeight = h;
                dispatch.cameraNear = kNear;
                dispatch.cameraFar = kFar;
                dispatch.viewSpaceToMeters = 1.0f;
                dispatch.cameraVerticalFovRadians = kFov;
                dispatch.interpolationWidth = w;
                dispatch.interpolationHeight = h;
            }
            dispatch.minLuminance = prepare.minLuminance;
            dispatch.maxLuminance = prepare.maxLuminance;
            dispatch.transferFunction = prepare.transferFunction;
            dispatch.interpolationPhase = float(i + 1) / float(generated + 1);
            result = usvkFrameGenDispatch(context, &dispatch);
        }
        if (result != USVK_OK) {
            std::fprintf(stderr, "frame %d failed: %s\n", frame, usvkResultToString(result));
            return 1;
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 2);
        wait();
        for (int i = 0; i < generated; ++i) {
            const VkBufferImageCopy copy = region(pixels * 8u * VkDeviceSize(i + 1), w, h);
            vkCmdCopyImageToBuffer(cmd, outputs[size_t(i)].image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &copy);
        }
        wait();
        check(vkEndCommandBuffer(cmd), "end");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit");
        stopAfterSetup(argv[1], "frame generation");
        check(vkQueueWaitIdle(queue), "wait");
        usvkFrameGenRetireFrame(context, prepare.frameIndex);
        uint64_t ticks[3];
        check(vkGetQueryPoolResults(device, queries, 0, 3, sizeof(ticks), ticks, 8,
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "queries");
        if (frame == 0 || frame < skip)
            continue;
        prepareTimes.push_back(double(ticks[1] - ticks[0]) * props.limits.timestampPeriod * 1e-6);
        dispatchTimes.push_back(double(ticks[2] - ticks[1]) * props.limits.timestampPeriod * 1e-6 / generated);

        for (int i = 0; i < generated; ++i) {
            const uint8_t *read = mapped + pixels * 8u * size_t(i + 1);
            std::vector<uint8_t> image(pixels * 4u, 255);
            for (size_t p = 0; p < image.size(); ++p) {
                if (p % 4 == 3)
                    continue;
                const float value = get(read, p / 4, int(p % 4), layout);
                broken += !std::isfinite(value);
                const float shown = linear ? encode(value * 2.0f) : std::clamp(value, 0.0f, 1.0f);
                image[p] = std::isfinite(value) ? uint8_t(std::lround(shown * 255.0f)) : 0;
            }
            const auto expected = replay.empty()
                ? render(double(frame) - 1.0 + double(i + 1) / double(generated + 1), w, h)
                : readFile(prefix + "-expected.rgba8");
            if (expected.size() != image.size())
                continue;
            if (!save.empty() && 2 * (i + 1) == generated + 1)
                writeFile(save + "/frame" + std::to_string(frame) + "-expected.rgba8", expected.data(), expected.size());
            const double score = psnr8(image, expected), base = psnr8(2 * (i + 1) > generated ? picture : previous, expected);
            if (std::getenv("USVK_VERBOSE"))
                std::printf("frame %d.%d: %.2f dB (repeat %.2f)\n", frame, i + 1, score, base);
            total += score;
            totalBase += base;
            worst = std::min(worst, score);
            ++compared;
            if (!dump.empty()) {
                const std::string path = dump + "-" + std::to_string(frame) + "-" + std::to_string(i + 1);
                writePicture(path + "-generated.ppm", w, h, image);
                writePicture(path + "-expected.ppm", w, h, expected);
            }
        }
    }

    const double score = total / std::max(compared, 1), base = totalBase / std::max(compared, 1);
    uint64_t bytes = 0;
    usvkFrameGenGetMemoryUsage(context, &bytes, nullptr);
    std::printf("%s frame generation on %s: %.2f dB, worst %.2f (repeated frame %.2f), %.3f ms + %.3f ms per generated frame, "
        "%.0f MB, %zu non-finite, %s\n", argv[1], props.deviceName, score, worst, base,
        median(prepareTimes), median(dispatchTimes), double(bytes) / 1048576.0, broken, validationResult().c_str());

    usvkFrameGenDestroy(context);
    vkDestroyQueryPool(device, queries, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
    outputs.insert(outputs.end(), {colour, depth, motion});
    for (const GpuImage &image : outputs) {
        vkDestroyImageView(device, image.view, nullptr);
        vkDestroyImage(device, image.image, nullptr);
        vkFreeMemory(device, image.memory, nullptr);
    }
    vkDestroyDevice(device, nullptr);
    return broken || validationErrors || !compared || score - base < minGain ? 1 : 0;
}
