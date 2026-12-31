/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * Ray-traced moving scene and minimal Vulkan setup shared by the image-quality tests.
 */

#ifndef USVK_QUALITY_COMMON_H
#define USVK_QUALITY_COMMON_H

#include "usvk_test_loader.h"
#include "usvk_capabilities.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Vec { float x, y, z; };
Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec operator*(Vec a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

constexpr float kNear = 0.1f, kFar = 100.0f, kFov = 1.0f;

struct Camera {
    Vec position;
    float yaw;
    Vec toWorld(Vec v) const
    {
        const float c = std::cos(yaw), s = std::sin(yaw);
        return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
    }
    Vec toView(Vec v) const
    {
        const float c = std::cos(yaw), s = std::sin(yaw);
        return {c * v.x - s * v.z, v.y, s * v.x + c * v.z};
    }
};

Camera cameraAt(int frame)
{
    const float t = float(frame);
    return {{0.013f * t, 0.1f + 0.002f * t, 0.01f * t}, 0.0011f * t};
}

struct Sample { Vec colour; float depth; Vec world; };

Vec pattern(float u, float v)
{
    const int checker = (int(std::floor(u * 2.0f)) + int(std::floor(v * 2.0f))) & 1;
    const float line = std::fabs(u * 8.0f - std::round(u * 8.0f)) < 0.06f ||
        std::fabs(v * 8.0f - std::round(v * 8.0f)) < 0.06f ? 0.15f : 1.0f;
    return checker ? Vec{0.9f * line, 0.55f * line, 0.2f * line} : Vec{0.12f * line, 0.25f * line, 0.5f * line};
}

Sample trace(const Camera &camera, float u, float v, float aspect)
{
    const float scale = std::tan(kFov * 0.5f);
    const Vec view{(2.0f * u - 1.0f) * scale * aspect, (1.0f - 2.0f * v) * scale, 1.0f};
    const Vec ray = camera.toWorld(view);
    const Vec light{0.5f, 0.75f, -0.43f};
    float best = kFar;
    Vec normal{0, 0, -1}, albedo{0.3f, 0.45f, 0.7f};
    if (ray.y < 0.0f) {
        const float t = (-1.0f - camera.position.y) / ray.y;
        if (t < best) {
            best = t;
            const Vec p = camera.position + ray * t;
            normal = {0, 1, 0};
            albedo = pattern(p.x, p.z);
        }
    }
    {
        const float t = (9.0f - camera.position.z) / ray.z;
        const Vec p = camera.position + ray * t;
        if (ray.z > 0.0f && t < best && p.y > -1.0f) {
            best = t;
            normal = {0, 0, -1};
            albedo = pattern(p.x * 0.7f, p.y * 0.7f);
        }
    }
    const Vec centres[4] = {{-1.2f, -0.3f, 4.0f}, {0.9f, -0.5f, 3.0f}, {0.2f, 0.6f, 6.0f}, {2.4f, 0.2f, 5.5f}};
    const float radii[4] = {0.7f, 0.5f, 0.8f, 0.6f};
    for (int i = 0; i < 4; ++i) {
        const Vec o = camera.position - centres[i];
        const float a = dot(ray, ray), b = dot(o, ray), c = dot(o, o) - radii[i] * radii[i];
        const float disc = b * b - a * c;
        if (disc <= 0.0f)
            continue;
        const float t = (-b - std::sqrt(disc)) / a;
        if (t > 0.0f && t < best) {
            best = t;
            normal = (camera.position + ray * t - centres[i]) * (1.0f / radii[i]);
            albedo = pattern(std::atan2(normal.x, normal.z) * 2.0f, normal.y * 2.0f);
        }
    }
    const float shade = 0.25f + 1.6f * std::max(0.0f, dot(normal, light));
    return {albedo * shade, best, camera.position + ray * best};
}

uint16_t toHalf(float value)
{
    if (!(std::fabs(value) >= 6.2e-5f))
        return 0;
    int exponent;
    const float mantissa = std::frexp(std::fabs(value), &exponent);
    const uint32_t bits = (uint32_t(exponent + 14) << 10) + uint32_t(std::lround((mantissa * 2.0f - 1.0f) * 1024.0f));
    return uint16_t((value < 0.0f ? 0x8000u : 0u) | std::min(bits, 0x7bffu));
}

float fromHalf(uint16_t half)
{
    const int exponent = (half >> 10) & 31;
    const float mantissa = float(half & 1023) / 1024.0f;
    const float value = exponent == 31 ? NAN
        : exponent ? std::ldexp(1.0f + mantissa, exponent - 15) : std::ldexp(mantissa, -14);
    return half & 0x8000u ? -value : value;
}

template <typename F>
void parallelRows(uint32_t rows, F function)
{
    const uint32_t count = std::max(1u, std::min(std::thread::hardware_concurrency(), 16u));
    std::vector<std::thread> threads;
    for (uint32_t i = 0; i < count; ++i)
        threads.emplace_back([=] { for (uint32_t y = i; y < rows; y += count) function(y); });
    for (auto &thread : threads)
        thread.join();
}

struct GpuImage { VkImage image; VkImageView view; VkDeviceMemory memory; };

VkDevice device;
VkPhysicalDevice physicalDevice;
int validationErrors;
bool validated; /* set USVK_VALIDATE to check the run against the Vulkan specification */

std::string validationResult()
{
    return validated ? std::to_string(validationErrors) + " validation errors" : "not validated";
}

uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags flags)
{
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &props);
    UsVkMemorySelectionInput input{};
    input.memoryTypeBits = bits;
    input.requiredFlags = flags;
    return usvkSelectMemoryTypeIndex(&props, &input);
}

VkPhysicalDeviceProperties props;

/* With USVK_SETUP_ONLY, stops after the first frame has been recorded and submitted. For drivers that
 * compile for a card that is not there, such as Mesa's drm-shim. */
void stopAfterSetup(const char *name, const char *detail)
{
    if (!std::getenv("USVK_SETUP_ONLY"))
        return;
    std::printf("%s on %s: set up, %s; %s\n", name, props.deviceName, validationResult().c_str(), detail);
    std::fflush(stdout);
    std::_Exit(validationErrors ? 1 : 0);
}

void check(VkResult result, const char *what)
{
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", what, int(result));
        std::exit(1);
    }
}

GpuImage makeImage(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT |
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
{
    GpuImage out{};
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = usage;
    check(vkCreateImage(device, &info, nullptr, &out.image), "image");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, out.image, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size,
        memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    check(vkAllocateMemory(device, &alloc, nullptr, &out.memory), "image memory");
    check(vkBindImageMemory(device, out.image, out.memory, 0), "image bind");
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = out.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    check(vkCreateImageView(device, &view, nullptr, &out.view), "image view");
    return out;
}

void writePpm(const std::string &path, uint32_t width, uint32_t height, const std::vector<float> &rgb)
{
    FILE *file = std::fopen(path.c_str(), "wb");
    if (!file)
        return;
    std::fprintf(file, "P6\n%u %u\n255\n", width, height);
    for (float value : rgb)
        std::fputc(int(std::lround(std::pow(std::clamp(value * 0.7f, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f)), file);
    std::fclose(file);
}

/* PSNR after a simple range compression, so highlights do not dominate. */
double psnr(const std::vector<float> &a, const std::vector<float> &b)
{
    double error = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] / (1.0 + std::fabs(a[i])) - b[i] / (1.0 + std::fabs(b[i]));
        error += d * d;
    }
    return 10.0 * std::log10(1.0 / std::max(error / double(a.size()), 1e-12));
}

VKAPI_ATTR VkBool32 VKAPI_CALL onMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT *data, void *)
{
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT && ++validationErrors <= 5)
        std::fprintf(stderr, "validation: %.700s\n", data->pMessage);
    return VK_FALSE;
}

VkInstance instance;
UsVkGpuCapabilities capabilities;
VkQueue queue;
uint32_t family;

/* Creates a device with everything the library asks for; false when there is no such device. */
bool openDevice(const std::string &deviceName)
{
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    const char *layer = "VK_LAYER_KHRONOS_validation", *debugExtension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &app;
    const bool validate = std::getenv("USVK_VALIDATE") != nullptr;
    validated = validate;
    if (validate) {
        instanceInfo.enabledLayerCount = instanceInfo.enabledExtensionCount = 1;
        instanceInfo.ppEnabledLayerNames = &layer;
        instanceInfo.ppEnabledExtensionNames = &debugExtension;
    }
    if (vkCreateInstance(&instanceInfo, nullptr, &instance) != VK_SUCCESS)
        return false;
    if (validate) {
        VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        info.pfnUserCallback = onMessage;
        VkDebugUtilsMessengerEXT messenger;
        reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"))(instance, &info, nullptr, &messenger);
    }
    uint32_t count = 16;
    VkPhysicalDevice candidates[16];
    vkEnumeratePhysicalDevices(instance, &count, candidates);
    for (uint32_t i = 0; i < count && !physicalDevice; ++i) {
        vkGetPhysicalDeviceProperties(candidates[i], &props);
        if (std::strstr(props.deviceName, deviceName.c_str()))
            physicalDevice = candidates[i];
    }
    if (!physicalDevice) {
        std::fprintf(stderr, "no matching device\n");
        return false;
    }

    UsVkRequiredDeviceFeatures required;
    if (!usvkQueryRequiredDeviceFeaturesVia(testInstanceProcAddr(), instance, physicalDevice, &required))
        return false;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.features = required.core10;
    void **tail = &features.pNext;
    const auto chain = [&tail](auto &node) { node.pNext = nullptr; *tail = &node; tail = &node.pNext; };
    chain(required.vk11);
    chain(required.vk12);
    chain(required.vk13);
    if (required.hasComputeDerivatives) chain(required.computeDerivatives);
    if (required.hasCooperativeMatrix) chain(required.cooperativeMatrix);
    if (required.hasShaderFloat8) chain(required.shaderFloat8);
    if (required.hasCooperativeMatrix2) chain(required.cooperativeMatrix2);
    if (required.hasShaderImageAtomicInt64) chain(required.shaderImageAtomicInt64);

    uint32_t families = 16;
    VkQueueFamilyProperties familyProps[16];
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &families, familyProps);
    while (family < families && !(familyProps[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
        ++family;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = family;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &features;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = required.extensionCount;
    deviceInfo.ppEnabledExtensionNames = required.extensionNames;
    check(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device), "device");
    vkGetDeviceQueue(device, family, 0, &queue);
    UsVkGpuCapabilities hardware;
    usvkQueryDeviceCapabilitiesVia(testInstanceProcAddr(), instance, physicalDevice, &hardware);
    usvkIntersectEnabledCapabilities(&hardware, &deviceInfo, &capabilities);
    return true;
}

} // namespace

#endif /* USVK_QUALITY_COMMON_H */
