/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Runs any upscaler over a ray-traced moving scene with exact depth and motion
 * vectors and compares the last frame with a supersampled image.
 *
 * usvk_upscale_quality SCALER ASSET_DIR [--device NAME] [--backend KEY] [--fsr4 KEY]
 *     [--render WxH] [--output WxH] [--frames N] [--dump PREFIX] [--min-gain DB] [--matrix 0|1] [--small 0|1]
 *     [--pad PIXELS]    make the inputs larger than the area rendered, as games do
 *     [--fixes N]       1 and 2 try the shader changes for NVIDIA, 4 turns the driver's optimizer off; 0 for none
 *     [--stages FILE]   save what each stage of DLSS 4.5 or FSR 4 wrote; use few frames and a small size
 * usvk_upscale_quality compare FILE FILE    show how far two such files, of two cards, are apart
 */

#include "usvk_upscaler.h"
#include "usvk_quality_common.h"
#include "usvk_stage_dump.h"
#include "internal/usvk_nvidia.h"

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s SCALER ASSET_DIR [options]\n", argv[0]);
        return 2;
    }
    if (argc == 4 && !std::strcmp(argv[1], "compare"))
        return stages::compare(argv[2], argv[3]);
    std::string deviceName, backend = "auto", fsr4 = "auto", dump, stageFile;
    uint32_t rw = 640, rh = 360, ow = 1280, oh = 720;
    int frames = 24;
    uint32_t pad = 0;
    bool matrix = true;
    int small = -1;
    double minGain = -1000.0;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string option = argv[i], value = argv[i + 1];
        if (option == "--device") deviceName = value;
        else if (option == "--backend") backend = value;
        else if (option == "--fsr4") fsr4 = value;
        else if (option == "--render") std::sscanf(argv[i + 1], "%ux%u", &rw, &rh);
        else if (option == "--output") std::sscanf(argv[i + 1], "%ux%u", &ow, &oh);
        else if (option == "--frames") frames = std::atoi(argv[i + 1]);
        else if (option == "--dump") dump = value;
        else if (option == "--fixes") usvkNvidiaFixes = uint32_t(std::atoi(argv[i + 1]));
        else if (option == "--stages") stageFile = value;
        else if (option == "--min-gain") minGain = std::atof(argv[i + 1]);
        else if (option == "--pad") pad = uint32_t(std::atoi(argv[i + 1]));
        else if (option == "--small") small = std::atoi(argv[i + 1]);
        else if (option == "--matrix") matrix = std::atoi(argv[i + 1]) != 0;
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }

    if (!openDevice(deviceName))
        return 77;

    if (!stageFile.empty()) {
        stages::file = std::fopen(stageFile.c_str(), "wb");
        if (!stages::file) {
            std::fprintf(stderr, "could not open %s\n", stageFile.c_str());
            return 2;
        }
        usvkStageHook = stages::hook;
    }

    UsVkAssetLoader loader;
    usvkAssetLoaderInitDirectory(&loader, argv[2]);
    UsVkUpscalerCreateInfo create{};
    create.instance = instance;
    create.physicalDevice = physicalDevice;
    create.device = device;
    create.graphicsQueue = queue;
    create.queueFamilyIndex = family;
    create.getDeviceProcAddr = vkGetDeviceProcAddr;
    create.scaler = usvkScalerGetIdByKey(argv[1]);
    const double factor = double(ow) / rw;
    create.quality = factor < 1.2 ? USVK_QUALITY_NATIVE_AA : factor < 1.6 ? USVK_QUALITY_QUALITY
        : factor < 1.85 ? USVK_QUALITY_BALANCED : factor < 2.5 ? USVK_QUALITY_PERFORMANCE
        : USVK_QUALITY_ULTRA_PERFORMANCE;
    create.maxRenderExtent = {rw, rh};
    create.maxOutputExtent = {ow, oh};
    create.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    create.flags = USVK_UPSCALER_FLAG_HDR_INPUT | USVK_UPSCALER_FLAG_AUTO_EXPOSURE;
    create.dlssBackend = UsVkDlssBackend(usvkScalerOptionKeyToValue(USVK_OPTION_DLSS_BACKEND, backend.c_str()));
    create.fsr4Variant = UsVkFsr4Variant(usvkScalerOptionKeyToValue(USVK_OPTION_FSR4_VARIANT, fsr4.c_str()));
    create.frameSlots = 2;
    create.assetLoader = &loader;
    capabilities.supportsCooperativeMatrix = capabilities.supportsCooperativeMatrix && matrix;
    if (small >= 0)
        capabilities.needsSmallShaders = small != 0;
    create.capabilities = &capabilities;
    char why[256] = "";
    create.errorText = why;
    create.errorTextSize = sizeof(why);
    UsVkUpscalerContext *context = nullptr;
    const UsVkResult created = usvkUpscalerCreate(&create, &context);
    if (created != USVK_OK) {
        std::printf("%s on %s: create failed: %s\n", argv[1], props.deviceName, why[0] ? why : usvkResultToString(created));
        return created == USVK_ERROR_MISSING_ASSETS || created == USVK_ERROR_INCOMPATIBLE_DEVICE ? 77 : 1;
    }
    UsVkUpscalerStatus status;
    usvkUpscalerGetStatus(context, &status);

    const VkFormat hdr = VK_FORMAT_R16G16B16A16_SFLOAT;
    const GpuImage colour = makeImage(rw + pad, rh + pad, hdr), depth = makeImage(rw + pad, rh + pad, VK_FORMAT_R32_SFLOAT);
    const GpuImage motion = makeImage(rw + pad, rh + pad, hdr), output = makeImage(ow, oh, hdr);
    const VkDeviceSize pixels = VkDeviceSize(rw) * rh;
    const VkDeviceSize bytes = std::max<VkDeviceSize>(pixels * 20u, VkDeviceSize(ow) * oh * 8u);
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = bytes;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer;
    check(vkCreateBuffer(device, &bufferInfo, nullptr, &buffer), "buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size,
        memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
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
    queryInfo.queryCount = 2;
    VkQueryPool queries;
    check(vkCreateQueryPool(device, &queryInfo, nullptr, &queries), "query pool");

    const float aspect = float(ow) / float(oh);
    const int32_t phases = usvkUpscalerGetJitterPhaseCount(status.activeScaler, rw, ow);
    std::vector<float> current(size_t(pixels) * 3);
    std::vector<double> times;
    for (int frame = 0; frame < frames; ++frame) {
        float jx = 0.0f, jy = 0.0f;
        usvkUpscalerGetJitterOffset(frame, phases, &jx, &jy);
        const Camera camera = cameraAt(frame), before = cameraAt(std::max(frame - 1, 0));
        uint16_t *colourData = reinterpret_cast<uint16_t *>(mapped);
        uint16_t *motionData = reinterpret_cast<uint16_t *>(mapped + pixels * 8u);
        float *depthData = reinterpret_cast<float *>(mapped + pixels * 16u);
        float *currentData = current.data();
        parallelRows(rh, [=](uint32_t y) {
            const float scale = std::tan(kFov * 0.5f);
            for (uint32_t x = 0; x < rw; ++x) {
                const size_t i = size_t(y) * rw + x;
                const float u = (float(x) + 0.5f - jx) / float(rw), v = (float(y) + 0.5f - jy) / float(rh);
                const Sample s = trace(camera, u, v, aspect);
                const float rgb[3] = {s.colour.x, s.colour.y, s.colour.z};
                for (int c = 0; c < 3; ++c) {
                    colourData[i * 4 + c] = toHalf(rgb[c]);
                    currentData[i * 3 + c] = rgb[c];
                }
                colourData[i * 4 + 3] = toHalf(1.0f);
                depthData[i] = std::clamp(kFar / (kFar - kNear) * (1.0f - kNear / s.depth), 0.0f, 1.0f);
                const Vec p = before.toView(s.world - before.position);
                motionData[i * 4] = toHalf(0.5f + 0.5f * p.x / (p.z * scale * aspect) - u);
                motionData[i * 4 + 1] = toHalf(0.5f - 0.5f * p.y / (p.z * scale) - v);
                motionData[i * 4 + 2] = motionData[i * 4 + 3] = 0;
            }
        });

        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd, &begin), "begin");
        const VkImage images[4] = {colour.image, motion.image, depth.image, output.image};
        VkImageMemoryBarrier barriers[4]{};
        for (int i = 0; i < 4; ++i) {
            barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barriers[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barriers[i].srcQueueFamilyIndex = barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].image = images[i];
            barriers[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 4, barriers);
        const VkClearColorValue outside{{0.9f, 0.1f, 0.9f, 1.0f}};
        for (int i = 0; pad && i < 3; ++i)
            vkCmdClearColorImage(cmd, images[i], VK_IMAGE_LAYOUT_GENERAL, &outside, 1, &barriers[i].subresourceRange);
        VkMemoryBarrier full{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        if (pad)
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &full, 0, nullptr, 0, nullptr);
        const VkDeviceSize offsets[3] = {0, pixels * 8u, pixels * 16u};
        for (int i = 0; i < 3; ++i) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = offsets[i];
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {rw, rh, 1};
            vkCmdCopyBufferToImage(cmd, buffer, images[i], VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 1, &full, 0, nullptr, 0, nullptr);

        UsVkUpscalerDispatchDesc desc{};
        const auto describe = [](const GpuImage &image, VkFormat format, uint32_t width, uint32_t height) {
            return UsVkImage{image.image, image.view, format, usvkVkFormatToSurfaceFormat(format),
                {width, height}, 1, USVK_IMAGE_LAYOUT_GENERAL};
        };
        desc.commandBuffer = cmd;
        desc.color = describe(colour, hdr, rw + pad, rh + pad);
        desc.depth = describe(depth, VK_FORMAT_R32_SFLOAT, rw + pad, rh + pad);
        desc.motionVectors = describe(motion, hdr, rw + pad, rh + pad);
        desc.output = describe(output, hdr, ow, oh);
        desc.renderSize = {rw, rh};
        desc.outputSize = {ow, oh};
        desc.jitterOffset = {jx, jy};
        desc.motionVectorScale = {float(rw), float(rh)};
        desc.cameraNear = kNear;
        desc.cameraFar = kFar;
        desc.cameraFovVerticalRadians = kFov;
        desc.viewSpaceToMeters = 1.0f;
        desc.frameTimeMilliseconds = 16.667f;
        desc.preExposure = 1.0f;
        desc.reset = frame == 0;
        desc.frameIndex = uint64_t(frame) + 1u;
        desc.frameSlot = uint32_t(frame) % 2u;
        vkCmdResetQueryPool(cmd, queries, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 0);
        if (usvkStageHook) {
            const UsVkStageData inputs[3] = {
                {"colour", 100, hdr, VK_NULL_HANDLE, 0, colour.image, rw, rh},
                {"depth", 100, VK_FORMAT_R32_SFLOAT, VK_NULL_HANDLE, 0, depth.image, rw, rh},
                {"motion in", 100, hdr, VK_NULL_HANDLE, 0, motion.image, rw, rh}};
            for (const UsVkStageData &input : inputs)
                usvkStageHook(cmd, &input);
        }
        const UsVkResult dispatched = usvkUpscalerDispatch(context, &desc);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 1);
        if (dispatched != USVK_OK) {
            std::fprintf(stderr, "dispatch failed: %s\n", usvkResultToString(dispatched));
            return 1;
        }
        if (usvkStageHook) {
            const UsVkStageData result{"output", 101, hdr, VK_NULL_HANDLE, 0, output.image, ow, oh};
            usvkStageHook(cmd, &result);
        }
        if (frame + 1 == frames) {
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0, 1, &full, 0, nullptr, 0, nullptr);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {ow, oh, 1};
            vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &copy);
        }
        check(vkEndCommandBuffer(cmd), "end");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit");
        stopAfterSetup(argv[1], status.reason);
        check(vkQueueWaitIdle(queue), "wait");
        usvkUpscalerRetireFrame(context, desc.frameIndex);
        if (usvkStageHook)
            stages::finishFrame();
        uint64_t ticks[2];
        check(vkGetQueryPoolResults(device, queries, 0, 2, sizeof(ticks), ticks, 8,
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "queries");
        times.push_back(double(ticks[1] - ticks[0]) * props.limits.timestampPeriod * 1e-6);
    }

    const size_t outputPixels = size_t(ow) * oh;
    std::vector<float> result(outputPixels * 3), reference(outputPixels * 3), bilinear(outputPixels * 3);
    const uint16_t *read = reinterpret_cast<const uint16_t *>(mapped);
    size_t broken = 0;
    for (size_t i = 0; i < outputPixels; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float value = fromHalf(read[i * 4 + c]);
            broken += !std::isfinite(value);
            result[i * 3 + c] = std::isfinite(value) ? value : 0.0f;
        }
    }
    float *referenceData = reference.data(), *bilinearData = bilinear.data();
    const float *currentData = current.data();
    const Camera camera = cameraAt(frames - 1);
    parallelRows(oh, [=](uint32_t y) {
        for (uint32_t x = 0; x < ow; ++x) {
            Vec sum{0, 0, 0};
            for (int s = 0; s < 64; ++s)
                sum = sum + trace(camera, (float(x) + (float(s % 8) + 0.5f) / 8.0f) / float(ow),
                    (float(y) + (float(s / 8) + 0.5f) / 8.0f) / float(oh), aspect).colour;
            const size_t i = (size_t(y) * ow + x) * 3;
            referenceData[i] = sum.x / 64.0f;
            referenceData[i + 1] = sum.y / 64.0f;
            referenceData[i + 2] = sum.z / 64.0f;
            const float sx = std::clamp((float(x) + 0.5f) * float(rw) / float(ow) - 0.5f, 0.0f, float(rw - 1));
            const float sy = std::clamp((float(y) + 0.5f) * float(rh) / float(oh) - 0.5f, 0.0f, float(rh - 1));
            const uint32_t x0 = uint32_t(sx), y0 = uint32_t(sy);
            const uint32_t x1 = std::min(x0 + 1, rw - 1), y1 = std::min(y0 + 1, rh - 1);
            const float fx = sx - float(x0), fy = sy - float(y0);
            for (int c = 0; c < 3; ++c) {
                const auto at = [=](uint32_t px, uint32_t py) { return currentData[(size_t(py) * rw + px) * 3 + c]; };
                bilinearData[i + c] = (at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy) +
                    (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy;
            }
        }
    });
    if (!dump.empty()) {
        writePpm(dump + "-result.ppm", ow, oh, result);
        writePpm(dump + "-reference.ppm", ow, oh, reference);
        writePpm(dump + "-bilinear.ppm", ow, oh, bilinear);
    }
    const double score = psnr(result, reference), base = psnr(bilinear, reference);
    std::sort(times.begin(), times.end());
    std::printf("%s on %s: %.2f dB (bilinear %.2f), %.3f ms median, %zu non-finite, %s; %s%s\n",
        argv[1], props.deviceName, score, base, times[times.size() / 2], broken, validationResult().c_str(),
        status.usedFallback ? "FALLBACK: " : "", status.reason);

    if (stages::file && std::fclose(stages::file)) {
        std::fprintf(stderr, "could not write the stages\n");
        return 1;
    }
    usvkUpscalerDestroy(context);
    vkDestroyQueryPool(device, queries, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
    for (const GpuImage &image : {colour, depth, motion, output}) {
        vkDestroyImageView(device, image.view, nullptr);
        vkDestroyImage(device, image.image, nullptr);
        vkFreeMemory(device, image.memory, nullptr);
    }
    vkDestroyDevice(device, nullptr);
    return broken || validationErrors || score - base < minGain ? 1 : 0;
}
