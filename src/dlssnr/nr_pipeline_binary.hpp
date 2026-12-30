// SPDX-License-Identifier: MIT
// Copyright (c) 2026 mochizuki0323 (https://gitlab.com/mochizuki0323/DLSSNR-AMD)
// Adapted for UniversalScalers-Vulkan: direct Vulkan compute pipeline creation
// without ACO machine-binary patching or PAL metadata dependencies.
#pragma once

#include <vulkan/vulkan.h>
#include "internal/usvk_vk.h"
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace nr::binary {

struct VkFailure : std::runtime_error {
    VkResult result;
    VkFailure(const std::string& what, VkResult r) : std::runtime_error(what), result(r) {}
};

inline void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        throw VkFailure(std::string(what) + ": " + std::to_string(int(r)), r);
    }
}

struct Features {
    bool active = false;
    void prepare(VkPhysicalDevice, VkDeviceCreateInfo&, std::vector<const char*>&) {}
};

inline std::string directory() { return {}; }
inline std::string disabled_why() { return {}; }
inline void disable(const std::string&) {}
inline bool enabled(VkDevice) { return false; }
inline void mark(VkDevice) {}
inline void forget(VkDevice) {}
inline bool use_rdna3(std::string* why) {
    if (why) *why = "direct SPIR-V compilation";
    return false;
}
inline bool native_shell(const std::string&) { return false; }

inline bool is_arch_dir(const std::string& dir, const char* folder) {
    const size_t cut = dir.find_last_of("/\\");
    return dir.compare(cut == std::string::npos ? 0 : cut + 1, std::string::npos, folder) == 0;
}

inline std::string arch_dir_beside(const std::string& dir, const char* folder) {
    const size_t cut = dir.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : dir.substr(0, cut + 1)) + folder;
}

inline VkResult create_or_default(VkDevice device,
                                  VkPipelineCache cache,
                                  const VkComputePipelineCreateInfo& ci,
                                  const std::string&,
                                  const uint32_t*,
                                  size_t,
                                  VkPipeline* out,
                                  uint32_t) {
    return vkCreateComputePipelines(device, cache, 1, &ci, nullptr, out);
}

}  // namespace nr::binary
