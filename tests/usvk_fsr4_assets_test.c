/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 */

#include "usvk_fsr4.h"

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
    CHECK(strcmp(usvkFsr4GetVariantDirName(USVK_FSR4_VARIANT_412_NAVI2), "412_i8_2") == 0);
    CHECK(strcmp(usvkFsr4GetVariantDirName(USVK_FSR4_VARIANT_412_LITE), "412_lite_i8") == 0);
    CHECK(strcmp(usvkFsr4GetVariantDirName(USVK_FSR4_VARIANT_412_RDNA3), "412_i8") == 0);
    CHECK(strcmp(usvkFsr4GetVariantDirName(USVK_FSR4_VARIANT_412_FP8), "412_fp8") == 0);

    CHECK(usvkFsr4GetPassCount(USVK_FSR4_VARIANT_412_NAVI2) == 29u);
    CHECK(usvkFsr4GetPassCount(USVK_FSR4_VARIANT_412_LITE) == 12u);
    CHECK(usvkFsr4GetPassCount(USVK_FSR4_VARIANT_412_RDNA3) == 29u);
    CHECK(usvkFsr4GetPassCount(USVK_FSR4_VARIANT_412_FP8) == 29u);

    CHECK(usvkFsr4GetInitializerByteSize(USVK_FSR4_VARIANT_412_LITE) == USVK_FSR4_LITE_INITIALIZER_BYTES);
    CHECK(usvkFsr4GetInitializerByteSize(USVK_FSR4_VARIANT_412_FP8) == USVK_FSR4_412_INITIALIZER_BYTES);

    CHECK(strcmp(usvkFsr4SelectAssetTier(1920u, 1080u), "1080") == 0);
    CHECK(strcmp(usvkFsr4SelectAssetTier(2560u, 1440u), "2160") == 0);
    CHECK(strcmp(usvkFsr4SelectAssetTier(7680u, 4320u), "4320") == 0);
    CHECK(usvkFsr4SelectAssetTier(0u, 1080u) == NULL);

    UsVkFsr4AssetSet set;
    CHECK(usvkFsr4BuildAssetSet(USVK_FSR4_VARIANT_412_FP8, USVK_QUALITY_QUALITY, 3840u, 2160u, &set));
    CHECK(strcmp(set.tier, "2160") == 0);
    CHECK(strcmp(set.pre, "fsr4_model_412_fp8_quality_2160_pre.spv") == 0);
    CHECK(strcmp(set.post, "fsr4_model_412_fp8_quality_2160_post.spv") == 0);
    CHECK(strcmp(set.initializer, "fsr4_model_412_fp8_quality_initializers.bin") == 0);
    CHECK(strcmp(set.rcas, "rcas_412.spv") == 0);
    CHECK(strcmp(set.spdAutoExposure, "spd_auto_exposure_412.spv") == 0);

    UsVkFsr4Schedule sched;
    CHECK(usvkFsr4BuildSchedule(USVK_FSR4_VARIANT_412_FP8, 1920u, 1080u, 1920u, 1080u, &sched));
    CHECK(sched.modelPassCount == 25u);
    CHECK(sched.tensorCount == 17u);
    CHECK(sched.pre.x > 0u && sched.post.x > 0u && sched.rcas.x > 0u);

    CHECK(usvkFsr4BuildSchedule(USVK_FSR4_VARIANT_412_LITE, 1920u, 1080u, 1920u, 1080u, &sched));
    CHECK(sched.modelPassCount == 8u);
    CHECK(sched.tensorCount == 9u);

    UsVkFsr4SpdSchedule spd;
    CHECK(usvkFsr4BuildSpdSchedule(1280u, 720u, &spd));
    CHECK(spd.workgroupCount > 0u && spd.mipCount > 0u);

    CHECK(usvkFsr4GetScratchSize(USVK_FSR4_VARIANT_412_NAVI2, 1920u, 1080u) > 0u);
    CHECK(usvkFsr4GetScratchSize(USVK_FSR4_VARIANT_412_LITE, 1920u, 1080u) > 0u);

    return failures == 0 ? 0 : 1;
}
