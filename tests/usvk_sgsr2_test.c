/* SPDX-License-Identifier: BSD-3-Clause */
#define USVK_TEST_INTERNALS
#include "usvk_test_loader.h"
#include "internal/usvk_sgsr2.h"
#include "internal/usvk_backend_common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_contract_validation(void)
{
    FfxVkSgsr2Context *ctx = NULL;
    if (ffxVkSgsr2Create(NULL, &ctx) != FFX_VK_PORTABLE_ERROR_INVALID_POINTER) {
        fprintf(stderr, "Expected INVALID_POINTER on NULL createInfo\n");
        exit(1);
    }
    FfxVkSgsr2CreateInfo ci = {0};
    if (ffxVkSgsr2Create(&ci, &ctx) != FFX_VK_PORTABLE_ERROR_INVALID_STRUCT_SIZE) {
        fprintf(stderr, "Expected INVALID_STRUCT_SIZE on bad structSize\n");
        exit(1);
    }
    ci.structSize = sizeof(ci);
    ci.deviceInfo.structSize = sizeof(ci.deviceInfo);
    if (ffxVkSgsr2Create(&ci, &ctx) != FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT) {
        fprintf(stderr, "Expected INVALID_ARGUMENT on null device handles\n");
        exit(1);
    }
}

typedef struct TestImage {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
} TestImage;

static bool create_test_image(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t w,
    uint32_t h,
    VkFormat fmt,
    VkImageUsageFlags usage,
    TestImage *out)
{
    VkImageCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = (VkExtent3D){w, h, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(dev, &ici, NULL, &out->image) != VK_SUCCESS)
        return false;

    VkMemoryRequirements reqs = {0};
    vkGetImageMemoryRequirements(dev, out->image, &reqs);
    uint32_t memIdx = ffxVkSelectMemoryTypeIndex(
        mp, reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, NULL);
    if (memIdx == UINT32_MAX)
        return false;

    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = memIdx;
    if (vkAllocateMemory(dev, &mai, NULL, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(dev, out->image, out->memory, 0u) != VK_SUCCESS)
        return false;

    VkImageViewCreateInfo vci = {0};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = out->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt;
    vci.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    return vkCreateImageView(dev, &vci, NULL, &out->view) == VK_SUCCESS;
}

static float fp16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void destroy_test_image(VkDevice dev, TestImage *img)
{
    if (img->view) vkDestroyImageView(dev, img->view, NULL);
    if (img->image) vkDestroyImage(dev, img->image, NULL);
    if (img->memory) vkFreeMemory(dev, img->memory, NULL);
    memset(img, 0, sizeof(*img));
}

int main(void)
{
    check_contract_validation();

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "sgsr2_test";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        fprintf(stderr, "sgsr2_test: skipping GPU smoke test (no Vulkan instance)\n");
        return 77;
    }

    uint32_t gpuCount = 0u;
    vkEnumeratePhysicalDevices(instance, &gpuCount, NULL);
    if (gpuCount == 0u) {
        vkDestroyInstance(instance, NULL);
        fprintf(stderr, "sgsr2_test: skipping GPU smoke test (no physical devices)\n");
        return 77;
    }
    VkPhysicalDevice *gpus = (VkPhysicalDevice *)calloc(gpuCount, sizeof(*gpus));
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus);

    VkPhysicalDevice chosenGpu = VK_NULL_HANDLE;
    uint32_t chosenQ = 0u;
    for (uint32_t i = 0u; i < gpuCount && !chosenGpu; ++i) {
        uint32_t qCount = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(gpus[i], &qCount, NULL);
        VkQueueFamilyProperties *qProps = (VkQueueFamilyProperties *)calloc(qCount, sizeof(*qProps));
        vkGetPhysicalDeviceQueueFamilyProperties(gpus[i], &qCount, qProps);
        for (uint32_t q = 0u; q < qCount; ++q) {
            if (qProps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                chosenGpu = gpus[i];
                chosenQ = q;
                break;
            }
        }
        free(qProps);
    }
    free(gpus);
    if (!chosenGpu) {
        vkDestroyInstance(instance, NULL);
        return 77;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = chosenQ;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;

    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(chosenGpu, &dci, NULL, &dev) != VK_SUCCESS) {
        vkDestroyInstance(instance, NULL);
        return 77;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, chosenQ, 0u, &queue);

    VkPhysicalDeviceMemoryProperties mp = {0};
    vkGetPhysicalDeviceMemoryProperties(chosenGpu, &mp);

    const uint32_t outW = 128u, outH = 128u;
    TestImage color = {0}, depth = {0}, motion = {0}, output = {0};
    if (!create_test_image(dev, &mp, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &color) ||
        !create_test_image(dev, &mp, outW, outH, VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &depth) ||
        !create_test_image(dev, &mp, outW, outH, VK_FORMAT_R16G16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &motion) ||
        !create_test_image(dev, &mp, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &output)) {
        fprintf(stderr, "Failed to create test images\n");
        return 1;
    }

    /* Staging readback buffer (8 bytes/pixel for RGBA16F output). */
    VkDeviceSize readbackBytes = (VkDeviceSize)outW * (VkDeviceSize)outH * 8u;
    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = readbackBytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer readbackBuf = VK_NULL_HANDLE;
    VkDeviceMemory readbackMem = VK_NULL_HANDLE;
    if (vkCreateBuffer(dev, &bci, NULL, &readbackBuf) != VK_SUCCESS)
        return 1;
    VkMemoryRequirements rbReqs = {0};
    vkGetBufferMemoryRequirements(dev, readbackBuf, &rbReqs);
    uint32_t rbMemIdx = ffxVkSelectMemoryTypeIndex(
        &mp, rbReqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_FALSE, NULL);
    if (rbMemIdx == UINT32_MAX)
        return 1;
    VkMemoryAllocateInfo rbMai = {0};
    rbMai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    rbMai.allocationSize = rbReqs.size;
    rbMai.memoryTypeIndex = rbMemIdx;
    if (vkAllocateMemory(dev, &rbMai, NULL, &readbackMem) != VK_SUCCESS ||
        vkBindBufferMemory(dev, readbackBuf, readbackMem, 0u) != VK_SUCCESS)
        return 1;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = chosenQ;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    vkCreateCommandPool(dev, &cpci, NULL, &cmdPool);

    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);

    FfxVkSgsr2CreateInfo sgsrCi = {0};
    sgsrCi.structSize = sizeof(sgsrCi);
    sgsrCi.deviceInfo.structSize = sizeof(sgsrCi.deviceInfo);
    sgsrCi.deviceInfo.instance = instance;
    sgsrCi.deviceInfo.physicalDevice = chosenGpu;
    sgsrCi.deviceInfo.device = dev;
    /* Match Q2RTX: maxRenderSize = display extent while dispatching smaller renderSize. */
    sgsrCi.maxRenderSize = (FfxVkPortableExtent2D){outW, outH};
    sgsrCi.maxDisplaySize = (FfxVkPortableExtent2D){outW, outH};

    FfxVkSgsr2Context *ctx = NULL;
    testUseVulkan(instance, dev);
    if (ffxVkSgsr2Create(&sgsrCi, &ctx) != FFX_VK_PORTABLE_OK || !ctx) {
        fprintf(stderr, "ffxVkSgsr2Create failed\n");
        return 1;
    }

    const VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    const FfxVkPortableImage pColor = {sizeof(pColor), color.image, VK_FORMAT_R16G16B16A16_SFLOAT, {outW, outH}, 1u, 1u, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ, color.view};
    const FfxVkPortableImage pDepth = {sizeof(pDepth), depth.image, VK_FORMAT_R32_SFLOAT, {outW, outH}, 1u, 1u, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ, depth.view};
    const FfxVkPortableImage pMotion = {sizeof(pMotion), motion.image, VK_FORMAT_R16G16_SFLOAT, {outW, outH}, 1u, 1u, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ, motion.view};

    struct {
        const char *name;
        uint32_t renderW;
        uint32_t renderH;
        float rgb[3];
        float preExposure;
        int frames;
        VkBool32 sameCamera;
        float tol;
        bool fullScan;
    } cases[3] = {
        {"subrect_2x", 64u, 64u, {0.6f, 0.3f, 0.2f}, 1.0f, 4, VK_TRUE, 0.08f, false},
        {"dark_hdr_1p5x", 85u, 85u, {0.04f, 0.02f, 0.004f}, 128.0f, 4, VK_FALSE, 0.006f, true},
        {"pure_black_1p5x", 85u, 85u, {0.0f, 0.0f, 0.0f}, 128.0f, 2, VK_FALSE, 1e-4f, true},
    };
    const float jitterTable[4][2] = {
        {0.0f, -0.1667f}, {-0.25f, 0.1667f}, {0.25f, -0.3889f}, {-0.375f, 0.0f}
    };

    for (int ci = 0; ci < 3; ++ci) {
        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo cbbi = {0};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &cbbi);

        VkImage imgs[3] = {color.image, depth.image, motion.image};
        VkClearColorValue clearVals[3] = {
            {{cases[ci].rgb[0], cases[ci].rgb[1], cases[ci].rgb[2], 1.0f}},
            {{0.5f, 0.0f, 0.0f, 0.0f}},
            {{0.0f, 0.0f, 0.0f, 0.0f}},
        };
        for (int i = 0; i < 3; ++i) {
            VkImageMemoryBarrier b = {0};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.image = imgs[i];
            b.subresourceRange = rng;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0u, 0u, NULL, 0u, NULL, 1u, &b);
            vkCmdClearColorImage(cmd, imgs[i], VK_IMAGE_LAYOUT_GENERAL, &clearVals[i], 1u, &rng);
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0u, 0u, NULL, 0u, NULL, 1u, &b);
        }

        FfxVkPortableImage pOut = {sizeof(pOut), output.image, VK_FORMAT_R16G16B16A16_SFLOAT, {outW, outH}, 1u, 1u, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
            FFX_VK_PORTABLE_RESOURCE_STATE_UNDEFINED, output.view};

        for (int f = 0; f < cases[ci].frames; ++f) {
            FfxVkSgsr2DispatchInfo di = {0};
            di.structSize = sizeof(di);
            di.commandBuffer = cmd;
            di.color = pColor;
            di.depth = pDepth;
            di.motionVectors = pMotion;
            di.output = pOut;
            di.renderSize = (FfxVkPortableExtent2D){cases[ci].renderW, cases[ci].renderH};
            di.displaySize = (FfxVkPortableExtent2D){outW, outH};
            di.jitterOffset = cases[ci].sameCamera
                ? (FfxVkPortableFloat2){0.0f, 0.0f}
                : (FfxVkPortableFloat2){jitterTable[f & 3][0], jitterTable[f & 3][1]};
            di.motionVectorScale = (FfxVkPortableFloat2){(float)cases[ci].renderW, (float)cases[ci].renderH};
            di.preExposure = cases[ci].preExposure;
            di.cameraNear = 0.1f;
            di.cameraFar = 1000.0f;
            di.reset = (f == 0) ? VK_TRUE : VK_FALSE;
            di.sameCameraFrame = (cases[ci].sameCamera && f >= 2) ? VK_TRUE : VK_FALSE;
            if (ffxVkSgsr2Dispatch(ctx, &di) != FFX_VK_PORTABLE_OK) {
                fprintf(stderr, "ffxVkSgsr2Dispatch failed at %s frame %d\n", cases[ci].name, f);
                return 1;
            }
            pOut.state = FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS;
        }

        {
            VkImageMemoryBarrier rb = {0};
            rb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            rb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            rb.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            rb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            rb.image = output.image;
            rb.subresourceRange = rng;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0u, 0u, NULL, 0u, NULL, 1u, &rb);
            VkBufferImageCopy region = {0};
            region.imageSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            region.imageExtent = (VkExtent3D){outW, outH, 1u};
            vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                readbackBuf, 1u, &region);
        }

        vkEndCommandBuffer(cmd);
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
            vkQueueWaitIdle(queue) != VK_SUCCESS) {
            fprintf(stderr, "Vulkan queue execution failed at %s\n", cases[ci].name);
            return 1;
        }

        uint16_t *mapped = NULL;
        if (vkMapMemory(dev, readbackMem, 0u, readbackBytes, 0u, (void **)&mapped) != VK_SUCCESS || !mapped) {
            fprintf(stderr, "Failed to map SGSR2 readback buffer\n");
            return 1;
        }
        if (cases[ci].fullScan) {
            for (uint32_t y = 0u; y < outH; ++y) {
                for (uint32_t x = 0u; x < outW; ++x) {
                    size_t base = ((size_t)y * outW + x) * 4u;
                    float rgb[3] = {
                        fp16_to_f32(mapped[base + 0u]),
                        fp16_to_f32(mapped[base + 1u]),
                        fp16_to_f32(mapped[base + 2u]),
                    };
                    for (int c = 0; c < 3; ++c) {
                        if (!isfinite(rgb[c]) || fabsf(rgb[c] - cases[ci].rgb[c]) > cases[ci].tol) {
                            fprintf(stderr, "SGSR2 %s mismatch at (%u,%u) ch=%d: got %.5f expected %.5f\n",
                                cases[ci].name, x, y, c, rgb[c], cases[ci].rgb[c]);
                            vkUnmapMemory(dev, readbackMem);
                            return 1;
                        }
                    }
                }
            }
        } else {
            const uint32_t sampleCoords[2][2] = {{16u, 16u}, {112u, 112u}};
            for (int s = 0; s < 2; ++s) {
                uint32_t x = sampleCoords[s][0];
                uint32_t y = sampleCoords[s][1];
                size_t base = ((size_t)y * outW + x) * 4u;
                float rgb[3] = {
                    fp16_to_f32(mapped[base + 0u]),
                    fp16_to_f32(mapped[base + 1u]),
                    fp16_to_f32(mapped[base + 2u]),
                };
                for (int c = 0; c < 3; ++c) {
                    if (!isfinite(rgb[c]) || fabsf(rgb[c] - cases[ci].rgb[c]) > cases[ci].tol) {
                        fprintf(stderr, "SGSR2 %s mismatch at (%u,%u) ch=%d: got %.4f expected %.4f\n",
                            cases[ci].name, x, y, c, rgb[c], cases[ci].rgb[c]);
                        vkUnmapMemory(dev, readbackMem);
                        return 1;
                    }
                }
            }
        }
        vkUnmapMemory(dev, readbackMem);
    }

    ffxVkSgsr2Destroy(ctx);
    vkDestroyBuffer(dev, readbackBuf, NULL);
    vkFreeMemory(dev, readbackMem, NULL);
    vkDestroyCommandPool(dev, cmdPool, NULL);
    destroy_test_image(dev, &color);
    destroy_test_image(dev, &depth);
    destroy_test_image(dev, &motion);
    destroy_test_image(dev, &output);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    printf("sgsr2_test passed (4 temporal frames on GPU)\n");
    return 0;
}
