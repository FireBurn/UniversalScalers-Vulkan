#include "usvk_framegen.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures;

typedef struct acquire_sequence_s {
    VkResult results[3];
    uint32_t indices[3];
    unsigned int calls;
} acquire_sequence_t;

static VkResult acquire_sequence(void *user_data, VkSemaphore semaphore,
    uint32_t *out_image_index)
{
    acquire_sequence_t *sequence = user_data;
    const unsigned int call = sequence->calls++;
    (void)semaphore;
    if (call >= 3u)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (sequence->results[call] == VK_SUCCESS ||
        sequence->results[call] == VK_SUBOPTIMAL_KHR)
        *out_image_index = sequence->indices[call];
    return sequence->results[call];
}

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        ++failures; \
    } \
} while (0)

typedef struct {
    double shownFps, gameFps;
    double worstGap; /* furthest that a gap between shown frames is from the average, in averages */
    uint32_t mostGenerated;
    unsigned changes; /* how often the number of frames changed after the start */
} Played;

static double firstFps;       /* what the game does for its first moments, if not 0 */
static double seconds = 4.0;  /* of which the last two count */

/* A game that alone takes 1 / fps for a frame, give or take `uneven` of that, and `cost` ms more for each
 * generated one. The display holds it up if it shows more than displayHz. */
static Played play(double fps, float displayHz, uint32_t multiplier, float target, float minFps, double cost, double uneven)
{
    UsVkFrameGenPacer pacer = {0};
    UsVkFrameGenPacing out = {0};
    Played r = {0};
    double now = 100.0, free = 0.0, held = 0.0, last = 0.0, gaps = 0.0, times[4096];
    unsigned shown = 0u, frames = 0u;
    uint32_t before = 0u;
    for (unsigned i = 0u; now < 100.0 + seconds; ++i) {
        const double is = firstFps > 0.0 && now < 100.3 ? firstFps : fps;
        const double work = (1.0 + uneven * ((int)(i * 7u % 5u) - 2) * 0.5) / is + out.generatedCount * cost * 1e-3;
        now += work + held;
        UsVkFrameGenPacingInfo info = {0};
        info.now = now;
        info.heldMilliseconds = (float)(held * 1e3);
        info.displayHz = displayHz;
        info.multiplier = multiplier;
        info.targetFps = target;
        info.minFps = minFps;
        CHECK(usvkFrameGenPace(&pacer, &info, &out));
        CHECK(out.frameCount >= 1u && out.frameCount <= USVK_FRAMEGEN_MAX_SLOTS);
        for (uint32_t f = 0u; f < out.frameCount; ++f) {
            CHECK(out.frames[f].phase > 0.0f && out.frames[f].phase <= 1.0f);
            CHECK(out.frames[f].generated || out.frames[f].phase == 1.0f);
            CHECK(!f || out.frames[f].presentTime > out.frames[f - 1u].presentTime);
            if (now > 98.0 + seconds && shown < 4096u)
                times[shown++] = out.frames[f].presentTime;
        }
        held = 0.0;
        if (displayHz > 0.0f) { /* room for three waiting frames */
            const double refresh = 1.0 / displayHz;
            for (uint32_t f = 0u; f < out.frameCount; ++f)
                free = fmax(free, out.frames[f].presentTime) + refresh;
            held = fmax(free - out.frames[out.frameCount - 1u].presentTime - 3.0 * refresh, 0.0);
        }
        if (now > 98.0 + seconds) {
            ++frames;
            r.mostGenerated = out.generatedCount > r.mostGenerated ? out.generatedCount : r.mostGenerated;
            r.changes += before && before != out.frameCount;
        }
        before = out.frameCount;
        last = now;
    }
    r.gameFps = frames / (last - 98.0 - seconds);
    r.shownFps = (shown - 1u) / (times[shown - 1u] - times[0]);
    gaps = 1.0 / r.shownFps;
    for (unsigned i = 1u; i < shown; ++i)
        r.worstGap = fmax(r.worstGap, fabs(times[i] - times[i - 1u] - gaps) / gaps);
    return r;
}

#define NEAR(a, b) (fabs((a) - (b)) < 0.03 * (b))

static void test_pacing(void)
{
    UsVkFrameGenPacer pacer = {0};
    UsVkFrameGenPacingInfo info = {0};
    UsVkFrameGenPacing out;
    Played r;
    unsigned doubted = 0u;
    CHECK(!usvkFrameGenPace(NULL, &info, &out) && !usvkFrameGenPace(&pacer, NULL, &out) && !usvkFrameGenPace(&pacer, &info, NULL));
    const double t = usvkFrameGenGetTime();
    CHECK(usvkFrameGenGetTime() >= t);
    /* The first frame has nothing before it. */
    info.now = 1.0;
    info.multiplier = 4u;
    CHECK(usvkFrameGenPace(&pacer, &info, &out) && out.frameCount == 1u && !out.generatedCount);

    /* A multiplier is the most: what the display has no refresh for is not generated. */
    r = play(30.0, 0.0f, 2u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(NEAR(r.shownFps, 60.0) && r.worstGap < 0.02);
    r = play(30.0, 144.0f, 4u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(NEAR(r.shownFps, 120.0) && NEAR(r.gameFps, 30.0));
    r = play(30.0, 60.0f, 6u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(NEAR(r.shownFps, 60.0) && NEAR(r.gameFps, 30.0) && !r.changes);
    r = play(40.0, 60.0f, 6u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(!r.mostGenerated && NEAR(r.gameFps, 40.0));
    r = play(60.0, 60.0f, 2u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(!r.mostGenerated && NEAR(r.gameFps, 60.0));
    r = play(300.0, 60.0f, 2u, 0.0f, 0.0f, 0.0, 0.0); /* held to 60 by the display, and that is no reason to generate */
    CHECK(!r.mostGenerated);
    r = play(50.0, 144.0f, 1u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(!r.mostGenerated);

    /* What generating costs is not taken for a slower game that has room for more. */
    r = play(65.0, 144.0f, 6u, 0.0f, 0.0f, 3.0, 0.0);
    CHECK(r.mostGenerated == 1u && !r.changes);

    /* A game that slows down just as generating starts makes that look costly. It does not stay so. */
    firstFps = 65.0;
    seconds = 40.0;
    r = play(40.0, 144.0f, 6u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(NEAR(r.shownFps, 120.0) && NEAR(r.gameFps, 40.0));
    firstFps = 0.0;
    /* A real cost is found again each time that it is doubted, and doubted ever less. */
    for (seconds = 4.0; seconds < 200.0; seconds += 2.0) {
        r = play(52.0, 144.0f, 6u, 0.0f, 0.0f, 3.0, 0.0);
        doubted += r.mostGenerated != 1u;
        CHECK(r.mostGenerated <= 2u);
    }
    CHECK(doubted <= 8u);
    seconds = 4.0;

    /* Uneven arrivals are shown evenly. */
    r = play(48.0, 144.0f, 3u, 0.0f, 0.0f, 0.0, 0.0);
    CHECK(NEAR(r.shownFps, 144.0) && !r.changes);
    r = play(44.0, 144.0f, 3u, 0.0f, 0.0f, 0.0, 0.3);
    CHECK(NEAR(r.shownFps, 132.0) && r.worstGap < 0.35);

    /* A target is met whatever the game does, with an even beat. */
    r = play(40.0, 60.0f, 6u, 60.0f, 0.0f, 0.0, 0.0);
    CHECK(NEAR(r.shownFps, 60.0) && NEAR(r.gameFps, 40.0) && r.worstGap < 0.1);
    r = play(45.0, 144.0f, 6u, 120.0f, 0.0f, 0.0, 0.1);
    CHECK(NEAR(r.shownFps, 120.0) && r.worstGap < 0.35);
    r = play(50.0, 60.0f, 6u, 144.0f, 0.0f, 0.0, 0.0); /* no more than the display shows */
    CHECK(NEAR(r.shownFps, 60.0));
    r = play(70.0, 144.0f, 6u, 60.0f, 0.0f, 0.0, 0.0);
    CHECK(!r.mostGenerated && NEAR(r.shownFps, 70.0));

    /* Too slow to generate from. */
    r = play(25.0, 144.0f, 2u, 0.0f, 30.0f, 0.0, 0.0);
    CHECK(!r.mostGenerated);
    r = play(35.0, 144.0f, 2u, 0.0f, 30.0f, 0.0, 0.0);
    CHECK(r.mostGenerated == 1u && !r.changes);
}

static void test_formats(void)
{
    const VkFormat good[] = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2R10G10B10_UNORM_PACK32,
        VK_FORMAT_R16G16B16A16_SFLOAT };
    for (int b = 0; b < USVK_FRAMEGEN_BACKEND_COUNT; ++b) {
        for (unsigned i = 0; i < sizeof(good) / sizeof(good[0]); ++i)
            CHECK(usvkFrameGenAcceptsFormat((UsVkFrameGenBackend)b, good[i]));
        CHECK(!usvkFrameGenAcceptsFormat((UsVkFrameGenBackend)b, VK_FORMAT_R5G6B5_UNORM_PACK16));
        CHECK(!usvkFrameGenAcceptsFormat((UsVkFrameGenBackend)b, VK_FORMAT_UNDEFINED));
    }
    CHECK(!usvkFrameGenAcceptsFormat(USVK_FRAMEGEN_BACKEND_COUNT, VK_FORMAT_R8G8B8A8_UNORM));

    /* Failure says why. */
    char why[96] = "old";
    UsVkFrameGenContext *context = NULL;
    UsVkFrameGenCreateInfo info = {0};
    info.errorText = why;
    info.errorTextSize = sizeof(why);
    CHECK(usvkFrameGenCreate(&info, &context) != USVK_OK && !context && why[0] && strcmp(why, "old"));
}

int main(void)
{
    test_pacing();
    test_formats();
    const VkPresentModeKHR immediate[] = { VK_PRESENT_MODE_FIFO_KHR,
                                           VK_PRESENT_MODE_IMMEDIATE_KHR };
    const VkPresentModeKHR mailbox[] = { VK_PRESENT_MODE_FIFO_KHR,
                                         VK_PRESENT_MODE_MAILBOX_KHR };

    const VkPresentModeKHR relaxed[] = { VK_PRESENT_MODE_FIFO_KHR,
                                          VK_PRESENT_MODE_FIFO_RELAXED_KHR };

    CHECK(usvkFrameGenSelectPresentMode(true, false, immediate, 2) ==
          VK_PRESENT_MODE_FIFO_KHR);
    CHECK(usvkFrameGenSelectPresentMode(false, true, immediate, 2) ==
          VK_PRESENT_MODE_FIFO_KHR);
    CHECK(usvkFrameGenSelectPresentMode(false, false, immediate, 2) ==
          VK_PRESENT_MODE_IMMEDIATE_KHR);
    CHECK(usvkFrameGenSelectPresentMode(false, false, mailbox, 2) ==
          VK_PRESENT_MODE_MAILBOX_KHR);

    /* Relaxed FIFO / VRR policy tests */
    CHECK(usvkFrameGenSelectPresentModeEx(
              true, false, USVK_FRAMEGEN_SYNC_RELAXED_FIFO,
              relaxed, 2) == VK_PRESENT_MODE_FIFO_RELAXED_KHR);
    CHECK(usvkFrameGenSelectPresentModeEx(
              true, true, USVK_FRAMEGEN_SYNC_RELAXED_FIFO,
              relaxed, 2) == VK_PRESENT_MODE_FIFO_KHR);
    CHECK(usvkFrameGenSelectPresentModeEx(
              true, false, USVK_FRAMEGEN_SYNC_RELAXED_FIFO,
              immediate, 2) == VK_PRESENT_MODE_FIFO_KHR);
    CHECK(usvkFrameGenSelectPresentModeEx(
              true, false, USVK_FRAMEGEN_SYNC_STRICT_FIFO,
              relaxed, 2) == VK_PRESENT_MODE_FIFO_KHR);

    CHECK(usvkFrameGenRequiredImageCount(3, true) == 5);
    CHECK(usvkFrameGenRequiredImageCount(3, false) == 3);
    CHECK(usvkFrameGenRequestedImageCount(3, 0, true) == 5);
    CHECK(usvkFrameGenRequestedImageCount(3, 4, true) == 4);
    CHECK(usvkFrameGenRequestedImageCount(1, 0, false) == 2);

    CHECK(usvkFrameGenValidateAcquiredPair(0, 1, 4));
    CHECK(!usvkFrameGenValidateAcquiredPair(0, 0, 4));
    CHECK(!usvkFrameGenValidateAcquiredPair(0, 4, 4));
    CHECK(!usvkFrameGenValidateAcquiredPair(0, 1, 1));

    {
        acquire_sequence_t sequence = {
            .results = { VK_SUCCESS, VK_SUCCESS }, .indices = { 1, 3 },
        };
        UsVkFrameGenAcquiredPair pair;
        UsVkFrameGenPresentPlan plan;
        CHECK(usvkFrameGenAcquirePair(acquire_sequence, &sequence,
            (VkSemaphore)(uintptr_t)1, (VkSemaphore)(uintptr_t)2, 4, &pair) == VK_SUCCESS);
        CHECK(sequence.calls == 2u);
        CHECK(pair.generatedImageAcquired && pair.realImageAcquired && pair.paired);
        CHECK(pair.generatedImageIndex == 1u && pair.realImageIndex == 3u);
        CHECK(usvkFrameGenBuildPresentPlan(&pair, true, false, &plan));
        CHECK(plan.slotCount == 2u);
        CHECK(plan.slots[0].imageIndex == 1u &&
              plan.slots[0].imageAvailableSemaphore == (VkSemaphore)(uintptr_t)1 &&
              plan.slots[0].useInterpolatedScene);
        CHECK(plan.slots[1].imageIndex == 3u &&
              plan.slots[1].imageAvailableSemaphore == (VkSemaphore)(uintptr_t)2 &&
              !plan.slots[1].useInterpolatedScene);
        CHECK(usvkFrameGenBuildPresentPlan(&pair, true, true, &plan));
        CHECK(plan.slotCount == 2u && !plan.slots[0].useInterpolatedScene);
    }
    {
        acquire_sequence_t sequence = {
            .results = { VK_SUBOPTIMAL_KHR, VK_SUCCESS }, .indices = { 0, 2 },
        };
        UsVkFrameGenAcquiredPair pair;
        CHECK(usvkFrameGenAcquirePair(acquire_sequence, &sequence,
            VK_NULL_HANDLE, VK_NULL_HANDLE, 4, &pair) == VK_SUBOPTIMAL_KHR);
        CHECK(pair.generatedImageAcquired && pair.realImageAcquired && pair.paired);
    }
    {
        acquire_sequence_t sequence = {
            .results = { VK_SUCCESS, VK_NOT_READY }, .indices = { 2, 0 },
        };
        UsVkFrameGenAcquiredPair pair;
        UsVkFrameGenPresentPlan plan;
        CHECK(usvkFrameGenAcquirePair(acquire_sequence, &sequence,
            VK_NULL_HANDLE, VK_NULL_HANDLE, 4, &pair) == VK_NOT_READY);
        CHECK(sequence.calls == 2u);
        CHECK(pair.generatedImageAcquired && !pair.realImageAcquired && !pair.paired);
        CHECK(pair.generatedImageIndex == 2u);
        CHECK(usvkFrameGenBuildPresentPlan(&pair, true, false, &plan));
        CHECK(plan.slotCount == 1u && plan.slots[0].imageIndex == 2u &&
              !plan.slots[0].useInterpolatedScene);
    }
    {
        acquire_sequence_t sequence = {
            .results = { VK_ERROR_OUT_OF_DATE_KHR, VK_SUCCESS }, .indices = { 0, 1 },
        };
        UsVkFrameGenAcquiredPair pair;
        CHECK(usvkFrameGenAcquirePair(acquire_sequence, &sequence,
            VK_NULL_HANDLE, VK_NULL_HANDLE, 4, &pair) == VK_ERROR_OUT_OF_DATE_KHR);
        CHECK(sequence.calls == 1u && !pair.generatedImageAcquired);
    }
    {
        acquire_sequence_t sequence = {
            .results = { VK_SUCCESS, VK_SUCCESS }, .indices = { 1, 1 },
        };
        UsVkFrameGenAcquiredPair pair;
        CHECK(usvkFrameGenAcquirePair(acquire_sequence, &sequence,
            VK_NULL_HANDLE, VK_NULL_HANDLE, 4, &pair) == VK_ERROR_INITIALIZATION_FAILED);
        CHECK(pair.generatedImageAcquired && pair.realImageAcquired && !pair.paired);
        CHECK(!usvkFrameGenBuildPresentPlan(&pair, true, false, NULL));
    }

    CHECK(usvkFrameGenShouldPresentGenerated(true, false));
    CHECK(!usvkFrameGenShouldPresentGenerated(true, true));
    CHECK(!usvkFrameGenShouldPresentGenerated(false, false));

    CHECK(usvkFrameGenTransitionNeedsQuiescence(true, false));
    CHECK(usvkFrameGenTransitionNeedsQuiescence(false, true));
    CHECK(!usvkFrameGenTransitionNeedsQuiescence(true, true));
    CHECK(!usvkFrameGenTransitionNeedsQuiescence(false, false));

    CHECK(usvkFrameGenRenderFinishedSemaphoreIndex(3, 0, 2) == 6u);
    CHECK(usvkFrameGenRenderFinishedSemaphoreIndex(3, 1, 2) == 7u);
    CHECK(usvkFrameGenRenderFinishedSemaphoreIndex(0, 1, 0) == SIZE_MAX);
    CHECK(usvkFrameGenRenderFinishedSemaphoreIndex(0, 2, 2) == SIZE_MAX);

    /* Multi-frame generation (3x, 4x) tests */
    CHECK(usvkFrameGenRequiredImageCountMulti(3, 2, true) == 5);
    CHECK(usvkFrameGenRequiredImageCountMulti(3, 3, true) == 6);
    CHECK(usvkFrameGenRequiredImageCountMulti(3, 4, true) == 7);
    CHECK(usvkFrameGenRequiredImageCountMulti(3, 3, false) == 3);

    CHECK(usvkFrameGenRequestedImageCountMulti(3, 0, 3, true) == 6);
    CHECK(usvkFrameGenRequestedImageCountMulti(3, 5, 3, true) == 5);

    {
        /* More than two images: all, then one refused, then a repeated index. */
        const VkSemaphore semaphores[4] = { (VkSemaphore)(uintptr_t)1, (VkSemaphore)(uintptr_t)2,
                                            (VkSemaphore)(uintptr_t)3, (VkSemaphore)(uintptr_t)4 };
        uint32_t indices[4], acquired = 0;
        acquire_sequence_t all = { .results = { VK_SUCCESS, VK_SUCCESS, VK_SUCCESS }, .indices = { 2, 0, 1 } };
        CHECK(usvkFrameGenAcquireImages(acquire_sequence, &all, semaphores, 3, 5, indices, &acquired) == VK_SUCCESS);
        CHECK(acquired == 3 && indices[0] == 2 && indices[1] == 0 && indices[2] == 1);
        acquire_sequence_t refused = { .results = { VK_SUCCESS, VK_SUCCESS, VK_NOT_READY }, .indices = { 2, 0, 1 } };
        CHECK(usvkFrameGenAcquireImages(acquire_sequence, &refused, semaphores, 3, 5, indices, &acquired) == VK_NOT_READY);
        CHECK(acquired == 2);
        acquire_sequence_t repeated = { .results = { VK_SUCCESS, VK_SUCCESS }, .indices = { 2, 2 } };
        CHECK(usvkFrameGenAcquireImages(acquire_sequence, &repeated, semaphores, 2, 5, indices, &acquired) ==
              VK_ERROR_INITIALIZATION_FAILED);
        CHECK(acquired == 2);
    }

    {
        /* Test 3x plan: 2 generated slots (t=0.333, t=0.667) + 1 real slot (t=1.0) */
        const uint32_t indices3x[] = { 1, 2, 3 };
        const VkSemaphore sems3x[] = { (VkSemaphore)(uintptr_t)10, (VkSemaphore)(uintptr_t)20, (VkSemaphore)(uintptr_t)30 };
        UsVkFrameGenMultiPresentPlan plan3x;

        CHECK(usvkFrameGenBuildMultiPresentPlan(3, indices3x, sems3x, 3, true, false, &plan3x));
        CHECK(plan3x.slotCount == 3);
        CHECK(plan3x.multiplier == 3);
        CHECK(plan3x.slots[0].imageIndex == 1 && plan3x.slots[0].useInterpolatedScene);
        CHECK(plan3x.slots[1].imageIndex == 2 && plan3x.slots[1].useInterpolatedScene);
        CHECK(plan3x.slots[2].imageIndex == 3 && !plan3x.slots[2].useInterpolatedScene);
        CHECK(plan3x.interpolationPhases[0] > 0.33f && plan3x.interpolationPhases[0] < 0.34f);
        CHECK(plan3x.interpolationPhases[1] > 0.66f && plan3x.interpolationPhases[1] < 0.67f);
        CHECK(plan3x.interpolationPhases[2] == 1.0f);

        /* Test 4x plan: 3 generated slots (t=0.25, 0.5, 0.75) + 1 real slot */
        const uint32_t indices4x[] = { 0, 1, 2, 3 };
        const VkSemaphore sems4x[] = { (VkSemaphore)(uintptr_t)1, (VkSemaphore)(uintptr_t)2,
                                       (VkSemaphore)(uintptr_t)3, (VkSemaphore)(uintptr_t)4 };
        UsVkFrameGenMultiPresentPlan plan4x;

        CHECK(usvkFrameGenBuildMultiPresentPlan(4, indices4x, sems4x, 4, true, false, &plan4x));
        CHECK(plan4x.slotCount == 4);
        CHECK(plan4x.multiplier == 4);
        CHECK(plan4x.slots[0].imageIndex == 0 && plan4x.slots[0].useInterpolatedScene);
        CHECK(plan4x.slots[1].imageIndex == 1 && plan4x.slots[1].useInterpolatedScene);
        CHECK(plan4x.slots[2].imageIndex == 2 && plan4x.slots[2].useInterpolatedScene);
        CHECK(plan4x.slots[3].imageIndex == 3 && !plan4x.slots[3].useInterpolatedScene);
        CHECK(plan4x.interpolationPhases[0] == 0.25f);
        CHECK(plan4x.interpolationPhases[1] == 0.50f);
        CHECK(plan4x.interpolationPhases[2] == 0.75f);
        CHECK(plan4x.interpolationPhases[3] == 1.0f);

        /* Test 5x and 6x multi-frame plans (DLSS 4.5 / XeSS 3.0 cadence) */
        const uint32_t indices6x[] = { 0, 1, 2, 3, 4, 5 };
        const VkSemaphore sems6x[] = {
            (VkSemaphore)(uintptr_t)1, (VkSemaphore)(uintptr_t)2, (VkSemaphore)(uintptr_t)3,
            (VkSemaphore)(uintptr_t)4, (VkSemaphore)(uintptr_t)5, (VkSemaphore)(uintptr_t)6
        };
        UsVkFrameGenMultiPresentPlan plan6x;
        CHECK(usvkFrameGenRequiredImageCountMulti(3, 6, true) == 9);
        CHECK(usvkFrameGenBuildMultiPresentPlan(5, indices6x, sems6x, 5, true, false, &plan6x));
        CHECK(plan6x.slotCount == 5 && plan6x.multiplier == 5);
        CHECK(plan6x.slots[3].useInterpolatedScene && !plan6x.slots[4].useInterpolatedScene);
        CHECK(usvkFrameGenBuildMultiPresentPlan(6, indices6x, sems6x, 6, true, false, &plan6x));
        CHECK(plan6x.slotCount == 6 && plan6x.multiplier == 6);
        CHECK(plan6x.slots[4].useInterpolatedScene && !plan6x.slots[5].useInterpolatedScene);
        CHECK(plan6x.interpolationPhases[5] == 1.0f);

        /* Test duplicate index rejection */
        const uint32_t dupIndices[] = { 1, 2, 1 };
        CHECK(!usvkFrameGenBuildMultiPresentPlan(3, dupIndices, sems3x, 3, true, false, &plan3x));

        /* Test insufficient acquire fallback */
        CHECK(usvkFrameGenBuildMultiPresentPlan(3, indices3x, sems3x, 2, true, false, &plan3x));
        CHECK(plan3x.slotCount == 1);
        CHECK(plan3x.multiplier == 1);
        CHECK(!plan3x.slots[0].useInterpolatedScene);
    }

    return failures ? 1 : 0;
}
