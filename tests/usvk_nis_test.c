/* SPDX-License-Identifier: MIT */
#define USVK_TEST_INTERNALS
#include "usvk_test_loader.h"
#include "internal/usvk_nis.h"
#include "internal/usvk_backend_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_contract_validation(void)
{
    FfxVkNisContext *ctx = NULL;
    if (ffxVkNisCreate(NULL, &ctx) != FFX_VK_PORTABLE_ERROR_INVALID_POINTER) {
        fprintf(stderr, "Expected INVALID_POINTER on NULL createInfo\n");
        exit(1);
    }
    FfxVkNisCreateInfo ci = {0};
    if (ffxVkNisCreate(&ci, &ctx) != FFX_VK_PORTABLE_ERROR_INVALID_STRUCT_SIZE) {
        fprintf(stderr, "Expected INVALID_STRUCT_SIZE on bad structSize\n");
        exit(1);
    }
    ci.structSize = sizeof(ci);
    ci.deviceInfo.structSize = sizeof(ci.deviceInfo);
    if (ffxVkNisCreate(&ci, &ctx) != FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT) {
        fprintf(stderr, "Expected INVALID_ARGUMENT on null handles\n");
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
    app.pApplicationName = "nis_test";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        fprintf(stderr, "nis_test: skipping GPU smoke test (no Vulkan instance)\n");
        return 77;
    }

    uint32_t gpuCount = 0u;
    vkEnumeratePhysicalDevices(instance, &gpuCount, NULL);
    if (gpuCount == 0u) {
        vkDestroyInstance(instance, NULL);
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

    const uint32_t inW = 64u, inH = 64u, outW = 128u, outH = 128u;
    TestImage color = {0}, output = {0};
    if (!create_test_image(dev, &mp, inW, inH, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &color) ||
        !create_test_image(dev, &mp, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, &output)) {
        fprintf(stderr, "Failed to create test images\n");
        return 1;
    }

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

    FfxVkNisCreateInfo nisCi = {0};
    nisCi.structSize = sizeof(nisCi);
    nisCi.deviceInfo.structSize = sizeof(nisCi.deviceInfo);
    nisCi.deviceInfo.instance = instance;
    nisCi.deviceInfo.physicalDevice = chosenGpu;
    nisCi.deviceInfo.device = dev;
    nisCi.maxRenderSize = (FfxVkPortableExtent2D){inW, inH};
    nisCi.maxDisplaySize = (FfxVkPortableExtent2D){outW, outH};
    nisCi.hdrLinear = VK_TRUE;

    FfxVkNisContext *ctx = NULL;
    testUseVulkan(instance, dev);
    if (ffxVkNisCreate(&nisCi, &ctx) != FFX_VK_PORTABLE_OK || !ctx) {
        fprintf(stderr, "ffxVkNisCreate failed\n");
        return 1;
    }

    VkCommandBufferBeginInfo cbbi = {0};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(cmd, &cbbi);

    VkImageMemoryBarrier b = {0};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.image = color.image;
    b.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0u, 0u, NULL, 0u, NULL, 1u, &b);
    VkClearColorValue cv = {{0.5f, 0.7f, 0.3f, 1.0f}};
    vkCmdClearColorImage(cmd, color.image, VK_IMAGE_LAYOUT_GENERAL, &cv, 1u, &b.subresourceRange);
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, NULL, 0u, NULL, 1u, &b);

    FfxVkPortableImage pColor = {sizeof(pColor), color.image, VK_FORMAT_R16G16B16A16_SFLOAT, {inW, inH}, 1u, 1u, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ, color.view};
    FfxVkPortableImage pOut = {sizeof(pOut), output.image, VK_FORMAT_R16G16B16A16_SFLOAT, {outW, outH}, 1u, 1u, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, FFX_VK_PORTABLE_RESOURCE_STATE_UNDEFINED, output.view};

    FfxVkNisDispatchInfo di = {0};
    di.structSize = sizeof(di);
    di.commandBuffer = cmd;
    di.color = pColor;
    di.output = pOut;
    di.renderSize = (FfxVkPortableExtent2D){inW, inH};
    di.displaySize = (FfxVkPortableExtent2D){outW, outH};
    di.sharpness = 0.5f;
    di.preExposure = 1.0f;

    if (ffxVkNisDispatch(ctx, &di) != FFX_VK_PORTABLE_OK) {
        fprintf(stderr, "ffxVkNisDispatch failed\n");
        return 1;
    }

    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    if (vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
        vkQueueWaitIdle(queue) != VK_SUCCESS) {
        fprintf(stderr, "Vulkan queue execution failed\n");
        return 1;
    }

    ffxVkNisDestroy(ctx);
    vkDestroyCommandPool(dev, cmdPool, NULL);
    destroy_test_image(dev, &color);
    destroy_test_image(dev, &output);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    printf("nis_test passed on GPU\n");
    return 0;
}
