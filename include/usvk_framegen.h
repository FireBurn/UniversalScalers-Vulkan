/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * AMD FidelityFX Frame Generation 3.1.6 Vulkan API and swapchain
 * pacing / multi-frame presentation planning helpers.
 */

#ifndef USVK_FRAMEGEN_H
#define USVK_FRAMEGEN_H

#include "usvk_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UsVkFrameGenContext UsVkFrameGenContext;

typedef enum UsVkFrameGenTransferFunction {
    USVK_FRAMEGEN_TRANSFER_SRGB = 0,
    USVK_FRAMEGEN_TRANSFER_GAMMA22 = 1,
    USVK_FRAMEGEN_TRANSFER_PQ = 2,
    USVK_FRAMEGEN_TRANSFER_SCRGB = 3
} UsVkFrameGenTransferFunction;

enum {
    USVK_FRAMEGEN_FLAG_ASYNC_WORKLOAD = 1u << 0,
    USVK_FRAMEGEN_FLAG_DEPTH_INVERTED = 1u << 1,
    USVK_FRAMEGEN_FLAG_DISPLAY_RES_MOTION_VECTORS = 1u << 2,
    USVK_FRAMEGEN_FLAG_MV_JITTER_CANCELLATION = 1u << 3,
    /* Colour images hold linear light rather than display-encoded values. Used by the DLSS and XeSS backends. */
    USVK_FRAMEGEN_FLAG_LINEAR_COLOR = 1u << 4,
    /* There is only the finished picture. The library supplies its own in place of depth, motion vectors and
     * camera, and ignores those fields. Prepare then needs commandBuffer, frameIndex, frameTimeMilliseconds, reset,
     * transferFunction and color, and dispatch the same with output and interpolationPhase. A maxLuminance of 0 is 1, or
     * 1000 for the HDR transfer functions. maxRenderWidth and maxRenderHeight are ignored too. */
    USVK_FRAMEGEN_FLAG_COLOR_ONLY = 1u << 5
};

typedef enum UsVkFrameGenBackend {
    USVK_FRAMEGEN_BACKEND_FSR3 = 0,
    USVK_FRAMEGEN_BACKEND_FSR4_ML = 1,
    USVK_FRAMEGEN_BACKEND_DLSS = 2,
    USVK_FRAMEGEN_BACKEND_XESS = 3,
    USVK_FRAMEGEN_BACKEND_COUNT
} UsVkFrameGenBackend;

typedef struct UsVkFrameGenImage {
    VkImage image;
    VkFormat format;
    uint32_t width;
    uint32_t height;
    VkImageLayout layout;
    VkImageUsageFlags usage;
} UsVkFrameGenImage;

typedef struct UsVkFrameGenCreateInfo {
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    uint32_t maxRenderWidth;
    uint32_t maxRenderHeight;
    uint32_t displayWidth;
    uint32_t displayHeight;
    /* That of color and output: see usvkFrameGenAcceptsFormat. */
    VkFormat colorFormat;
    uint32_t flags;
    UsVkFrameGenBackend backend;
    const UsVkAssetLoader *assetLoader;
    /* Optional: the Vulkan to use, with `instance`. Without getInstanceProcAddr, the system loader has the functions of
     * the instance; without either, all of them. A library built with USVK_NO_LOADER needs getInstanceProcAddr. */
    VkInstance instance;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr;
    /* Optional: gets the reason if creation fails. */
    char *errorText;
    uint32_t errorTextSize;
    uint32_t reserved[7];
} UsVkFrameGenCreateInfo;

typedef struct UsVkFrameGenPrepareDesc {
    VkCommandBuffer commandBuffer;
    uint64_t frameIndex;
    uint32_t renderWidth;
    uint32_t renderHeight;
    float jitterOffsetX;
    float jitterOffsetY;
    float motionVectorScaleX;
    float motionVectorScaleY;
    float frameTimeMilliseconds;
    float cameraNear;
    float cameraFar;
    float viewSpaceToMeters;
    float cameraVerticalFovRadians;
    float cameraPosition[3];
    float cameraUp[3];
    float cameraRight[3];
    float cameraForward[3];
    UsVkFrameGenTransferFunction transferFunction;
    float minLuminance;
    float maxLuminance;
    bool reset;
    UsVkFrameGenImage color;
    UsVkFrameGenImage depth;
    UsVkFrameGenImage motionVectors;
    uint32_t reserved[16];
} UsVkFrameGenPrepareDesc;

typedef struct UsVkFrameGenDispatchDesc {
    VkCommandBuffer commandBuffer;
    uint64_t frameIndex;
    uint32_t displayWidth;
    uint32_t displayHeight;
    uint32_t interpolationX;
    uint32_t interpolationY;
    uint32_t interpolationWidth;
    uint32_t interpolationHeight;
    float frameTimeMilliseconds;
    float cameraNear;
    float cameraFar;
    float viewSpaceToMeters;
    float cameraVerticalFovRadians;
    UsVkFrameGenTransferFunction transferFunction;
    float minLuminance;
    float maxLuminance;
    bool reset;
    UsVkFrameGenImage color;
    UsVkFrameGenImage output;
    UsVkFrameGenImage distortionField;
    /* Where between the previous (0) and current (1) frame to generate; 0 means halfway.
     * A backend may be dispatched up to USVK_FRAMEGEN_MAX_SLOTS - 1 times per prepared frame. */
    float interpolationPhase;
    uint32_t reserved[16];
} UsVkFrameGenDispatchDesc;

/* Whether a color format works: RGBA8 and BGRA8, also as sRGB, both 10-bit orders and RGBA16F do.
 *
 * Give color VK_IMAGE_USAGE_SAMPLED_BIT and VK_IMAGE_USAGE_TRANSFER_SRC_BIT, and output VK_IMAGE_USAGE_SAMPLED_BIT,
 * VK_IMAGE_USAGE_STORAGE_BIT and VK_IMAGE_USAGE_TRANSFER_DST_BIT. For sRGB formats the transfer bits are enough: they are
 * copied, and the stored values count as encoded, whatever the flags say. A 10-bit format that the device cannot write
 * from a shader is converted, which needs a graphics queue. */
bool usvkFrameGenAcceptsFormat(UsVkFrameGenBackend backend, VkFormat format);

UsVkResult usvkFrameGenCreate(
    const UsVkFrameGenCreateInfo *info,
    UsVkFrameGenContext **outContext);

/* Once per rendered frame, also when no frame is generated from it: the next one needs it. What later frames need is
 * copied, so color can be any image each time, such as one of a swapchain, and is free again when the GPU has run the
 * dispatches of this frame. It must not be in VK_IMAGE_LAYOUT_PRESENT_SRC_KHR. */
UsVkResult usvkFrameGenPrepare(
    UsVkFrameGenContext *context,
    const UsVkFrameGenPrepareDesc *desc);

UsVkResult usvkFrameGenDispatch(
    UsVkFrameGenContext *context,
    const UsVkFrameGenDispatchDesc *desc);

UsVkResult usvkFrameGenRetireFrame(
    UsVkFrameGenContext *context,
    uint64_t completedFrameIndex);

UsVkResult usvkFrameGenGetMemoryUsage(
    const UsVkFrameGenContext *context,
    uint64_t *outTotalBytes,
    uint64_t *outAliasableBytes);

void usvkFrameGenDestroy(UsVkFrameGenContext *context);

/* Swapchain pacing and presentation planning policy helpers */
#define USVK_FRAMEGEN_MAX_SLOTS 6u

typedef enum UsVkFrameGenSyncPolicy {
    USVK_FRAMEGEN_SYNC_STRICT_FIFO = 0,
    USVK_FRAMEGEN_SYNC_RELAXED_FIFO = 1
} UsVkFrameGenSyncPolicy;

typedef VkResult (*UsVkFrameGenAcquireImageFn)(
    void *userData, VkSemaphore signalSemaphore, uint32_t *outImageIndex);

typedef struct UsVkFrameGenAcquiredPair {
    uint32_t generatedImageIndex;
    uint32_t realImageIndex;
    VkSemaphore generatedAvailableSemaphore;
    VkSemaphore realAvailableSemaphore;
    VkResult generatedAcquireResult;
    VkResult realAcquireResult;
    bool generatedImageAcquired;
    bool realImageAcquired;
    bool paired;
} UsVkFrameGenAcquiredPair;

typedef struct UsVkFrameGenPresentSlot {
    uint32_t imageIndex;
    VkSemaphore imageAvailableSemaphore;
    bool useInterpolatedScene;
} UsVkFrameGenPresentSlot;

typedef struct UsVkFrameGenPresentPlan {
    UsVkFrameGenPresentSlot slots[2];
    uint32_t slotCount;
} UsVkFrameGenPresentPlan;

typedef struct UsVkFrameGenMultiPresentPlan {
    UsVkFrameGenPresentSlot slots[USVK_FRAMEGEN_MAX_SLOTS];
    float interpolationPhases[USVK_FRAMEGEN_MAX_SLOTS];
    uint32_t slotCount;
    uint32_t multiplier;
} UsVkFrameGenMultiPresentPlan;

VkPresentModeKHR usvkFrameGenSelectPresentModeEx(
    bool frameGenerationEnabled,
    bool vsyncEnabled,
    UsVkFrameGenSyncPolicy syncPolicy,
    const VkPresentModeKHR *availableModes,
    uint32_t availableModeCount);

VkPresentModeKHR usvkFrameGenSelectPresentMode(
    bool frameGenerationEnabled,
    bool vsyncEnabled,
    const VkPresentModeKHR *availableModes,
    uint32_t availableModeCount);

/* Most frames shown per rendered frame: all current backends allow 6. */
uint32_t usvkFrameGenMaxMultiplier(UsVkFrameGenBackend backend);
const char *usvkFrameGenGetBackendName(UsVkFrameGenBackend backend);

/* Acquires up to `count` images, one semaphore each, stopping early when no more can be had.
 * Every image counted in outAcquired is held by the caller, whatever the result. */
VkResult usvkFrameGenAcquireImages(
    UsVkFrameGenAcquireImageFn acquireImage,
    void *userData,
    const VkSemaphore *availableSemaphores,
    uint32_t count,
    uint32_t swapchainImageCount,
    uint32_t *outImageIndices,
    uint32_t *outAcquired);

uint32_t usvkFrameGenRequiredImageCount(
    uint32_t minImageCount,
    bool frameGenerationEnabled);

uint32_t usvkFrameGenRequestedImageCount(
    uint32_t minImageCount,
    uint32_t maxImageCount,
    bool frameGenerationEnabled);

bool usvkFrameGenValidateAcquiredPair(
    uint32_t generatedImageIndex,
    uint32_t realImageIndex,
    uint32_t swapchainImageCount);

VkResult usvkFrameGenAcquirePair(
    UsVkFrameGenAcquireImageFn acquireImage,
    void *userData,
    VkSemaphore generatedAvailableSemaphore,
    VkSemaphore realAvailableSemaphore,
    uint32_t swapchainImageCount,
    UsVkFrameGenAcquiredPair *outPair);

bool usvkFrameGenBuildPresentPlan(
    const UsVkFrameGenAcquiredPair *acquiredPair,
    bool interpolationDispatched,
    bool reset,
    UsVkFrameGenPresentPlan *outPlan);

bool usvkFrameGenShouldPresentGenerated(
    bool interpolationDispatched,
    bool reset);

bool usvkFrameGenTransitionNeedsQuiescence(
    bool wasActive,
    bool isActive);

size_t usvkFrameGenRenderFinishedSemaphoreIndex(
    uint32_t imageIndex,
    uint32_t gpuIndex,
    uint32_t deviceCount);

uint32_t usvkFrameGenRequiredImageCountMulti(
    uint32_t minImageCount,
    uint32_t multiplier,
    bool frameGenerationEnabled);

uint32_t usvkFrameGenRequestedImageCountMulti(
    uint32_t minImageCount,
    uint32_t maxImageCount,
    uint32_t multiplier,
    bool frameGenerationEnabled);

bool usvkFrameGenBuildMultiPresentPlan(
    uint32_t multiplier,
    const uint32_t *acquiredImageIndices,
    const VkSemaphore *acquiredSemaphores,
    uint32_t acquiredCount,
    bool interpolationDispatched,
    bool reset,
    UsVkFrameGenMultiPresentPlan *outPlan);

/* ── Pacing ──────────────────────────────────────────────────────────────── */

/* What usvkFrameGenPace remembers from frame to frame. Set it to zero, and keep it. */
typedef struct UsVkFrameGenPacer {
    double lastTime;
    double frameTime;   /* these four are in seconds, and smoothed */
    double heldTime;
    double ownTime;     /* what the game takes when nothing is generated */
    double costTime;    /* what generating adds to that */
    double contentTime; /* when the last rendered frame was due */
    double nextShown;   /* the moment in the game that the next shown frame is of */
    double stepTime;    /* what a frame took before the number shown last changed */
    double doubtTime;   /* how fast costTime is doubted */
    uint32_t frameCount;
    uint32_t shown;
    uint32_t settling;  /* frames until costTime is known again */
    uint32_t shownBefore;
    uint32_t reserved[12];
} UsVkFrameGenPacer;

typedef struct UsVkFrameGenPacingInfo {
    /* When this rendered frame was ready, from usvkFrameGenGetTime. */
    double now;
    /* The time from the last rendered frame to this one. 0: as `now` has it. */
    float frameTimeMilliseconds;
    /* How much of that presenting held the game up: on the game's own thread, its waits to acquire and present; with a
     * thread for presenting, the game's wait for that thread. Not the wait for the GPU. Without this, a game that
     * too many frames slow down looks like a slow game with room for more. */
    float heldMilliseconds;
    /* The most frames a second worth showing, whatever the present mode: with FIFO more would hold the game up, and
     * otherwise nobody would see them. 0: no limit. */
    float displayHz;
    /* From usvkSettingsGetFrameGen. A target tops up the game's frames to that many a second. */
    uint32_t multiplier;
    float targetFps;
    float minFps;
    bool reset;
    uint32_t reserved[16];
} UsVkFrameGenPacingInfo;

typedef struct UsVkFrameGenPacedFrame {
    double presentTime; /* on the clock of usvkFrameGenGetTime */
    float phase;        /* for UsVkFrameGenDispatchDesc::interpolationPhase; 1 is the rendered frame */
    bool generated;
} UsVkFrameGenPacedFrame;

typedef struct UsVkFrameGenPacing {
    /* To show in this order. With a target, the rendered frame itself is not always one of them. */
    UsVkFrameGenPacedFrame frames[USVK_FRAMEGEN_MAX_SLOTS];
    uint32_t frameCount; /* at least 1 */
    uint32_t generatedCount;
    uint32_t reserved[8];
} UsVkFrameGenPacing;

/* Seconds, from a clock that never goes back. */
double usvkFrameGenGetTime(void);

/* Which frames to show for a rendered frame and when, so that no more are shown than the display has refreshes for.
 * Call it once per rendered frame. False if a pointer is NULL. */
bool usvkFrameGenPace(
    UsVkFrameGenPacer *pacer,
    const UsVkFrameGenPacingInfo *info,
    UsVkFrameGenPacing *outPacing);

/* ── Presenting ──────────────────────────────────────────────────────────── */

typedef struct UsVkFrameGenPresenter UsVkFrameGenPresenter;

typedef struct UsVkFrameGenPresenterCreateInfo {
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    /* As for UsVkFrameGenCreateInfo. */
    VkInstance instance;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr;
    /* A graphics queue that can present. */
    VkQueue queue;
    uint32_t queueFamilyIndex;
    /* Its images need VK_IMAGE_USAGE_TRANSFER_DST_BIT. */
    VkSwapchainKHR swapchain;
    VkFormat format;
    uint32_t width;
    uint32_t height;
    /* Optional: called around each use of the queue. */
    void (*lockQueue)(void *userData);
    void (*unlockQueue)(void *userData);
    void *userData;
    /* Optional: gets the reason if creation fails. */
    char *errorText;
    uint32_t errorTextSize;
    uint32_t reserved[16];
} UsVkFrameGenPresenterCreateInfo;

typedef struct UsVkFrameGenPresentFrame {
    /* Copied to the swapchain, and scaled or converted if the size or format differs. Between a format and its sRGB twin
     * the stored values stay as they are, unless it is scaled. Needs VK_IMAGE_USAGE_TRANSFER_SRC_BIT, and keeps its
     * layout. */
    UsVkFrameGenImage image;
    double presentTime; /* 0: at once */
} UsVkFrameGenPresentFrame;

typedef struct UsVkFrameGenPresentDesc {
    const UsVkFrameGenPresentFrame *frames;
    uint32_t frameCount;
    /* Optional: what the first copy waits for. */
    uint32_t waitSemaphoreCount;
    const VkSemaphore *waitSemaphores;
    /* Optional: draws the interface on a frame, after the copy. The image is in
     * VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL and must stay in it, and needs that usage. */
    void (*recordOverlay)(void *userData, VkCommandBuffer commandBuffer, VkImage image, uint32_t imageIndex, uint32_t frame);
    void *userData;
    /* Optional: signalled when the GPU has read every image. Also if the call fails, as the semaphores are waited for,
     * except when the device is lost. */
    VkFence fence;
    uint32_t reserved[16];
} UsVkFrameGenPresentDesc;

UsVkResult usvkFrameGenPresenterCreate(
    const UsVkFrameGenPresenterCreateInfo *info,
    UsVkFrameGenPresenter **outPresenter);

/* Acquires, copies, submits and presents each frame, and waits until each is due. So call it from a thread that only
 * presents, or leave presentTime at 0. Returns what Vulkan does: after VK_ERROR_OUT_OF_DATE_KHR, or when it suits after
 * VK_SUBOPTIMAL_KHR, make a new swapchain and a new presenter. outHeldMilliseconds, optional, gets how long the calls
 * to acquire and present took. */
VkResult usvkFrameGenPresenterPresent(
    UsVkFrameGenPresenter *presenter,
    const UsVkFrameGenPresentDesc *desc,
    float *outHeldMilliseconds);

/* Waits for the queue. The swapchain must still be there. */
void usvkFrameGenPresenterDestroy(UsVkFrameGenPresenter *presenter);

#ifdef __cplusplus
}
#endif

#endif /* USVK_FRAMEGEN_H */
