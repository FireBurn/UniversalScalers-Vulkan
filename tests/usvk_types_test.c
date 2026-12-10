/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 */

#include "usvk_types.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        ++failures; \
    } \
} while (0)

int main(void)
{
    CHECK(strcmp(usvkResultToString(USVK_OK), "OK") == 0);
    CHECK(usvkSurfaceFormatToVkFormat(USVK_FORMAT_R16G16B16A16_FLOAT) == VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK(usvkVkFormatToSurfaceFormat(VK_FORMAT_R32_SFLOAT) == USVK_FORMAT_R32_FLOAT);
    CHECK(usvkImageLayoutToVkLayout(USVK_IMAGE_LAYOUT_SHADER_READ) == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    CHECK(usvkVkLayoutToImageLayout(VK_IMAGE_LAYOUT_GENERAL) == USVK_IMAGE_LAYOUT_GENERAL);

    /* Memory selection: skip coherent AMD unless requested; skip protected & lazy */
    VkPhysicalDeviceMemoryProperties mp;
    memset(&mp, 0, sizeof(mp));
    mp.memoryTypeCount = 4u;
    mp.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT;
#ifdef VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD
    mp.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD;
#else
    mp.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT;
#endif
    mp.memoryTypes[2].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
    mp.memoryTypes[3].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    UsVkMemorySelectionInput in = {
        .memoryTypeBits = 0xFu,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        .preferredFlags = 0u,
        .allowDeviceCoherent = VK_FALSE,
        .outSelectedFlags = NULL
    };
    CHECK(usvkSelectMemoryTypeIndex(&mp, &in) == 3u);

#ifdef VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD
    in.memoryTypeBits = 0x2u; /* coherent only */
    CHECK(usvkSelectMemoryTypeIndex(&mp, &in) == UINT32_MAX);
    in.allowDeviceCoherent = VK_TRUE;
    CHECK(usvkSelectMemoryTypeIndex(&mp, &in) == 1u);
#endif

    /* Depth projection params */
    UsVkProjectionDepthParams dp = { .nearZ = 0.1f, .farZ = 100.0f, .inverted = false, .infinite = false };
    float d2v[4] = {0};
    usvkComputeDepthToViewZParams(&dp, d2v);
    CHECK(isfinite(d2v[0]) && isfinite(d2v[1]) && isfinite(d2v[2]) && isfinite(d2v[3]));

    /* Temporal lifecycle */
    UsVkTemporalCameraState camA = { {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1.0f };
    UsVkTemporalCameraState camSame = { {10.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1.0f };
    UsVkTemporalCameraState camJump = { {300.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1.0f };
    UsVkTemporalCameraState camTurn = { {0.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}, 1.0f };
    UsVkTemporalCameraState camZoom = { {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1.4f };

    CHECK(!usvkTemporalCameraCutDetected(&camSame, &camA));
    CHECK(usvkTemporalCameraCutDetected(&camJump, &camA));
    CHECK(usvkTemporalCameraCutDetected(&camTurn, &camA));
    CHECK(usvkTemporalCameraCutDetected(&camZoom, &camA));
    CHECK(usvkTemporalPresentationAvailabilityChanged(false, true));
    CHECK(!usvkTemporalPresentationAvailabilityChanged(true, true));

    return failures == 0 ? 0 : 1;
}
