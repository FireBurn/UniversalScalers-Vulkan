/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * XeSS Frame Generation's grids, against sizes recorded from Intel's library.
 */

#include "internal/usvk_xefg.h"

#include <cstdio>

static int failures;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)

static bool is(UsVkExtent2D size, uint32_t width, uint32_t height)
{
    return size.width == width && size.height == height;
}

int main()
{
    UsVkXefgLayout l;
    CHECK(usvkXefgGetLayout(1280, 720, &l));
    CHECK(is(l.flow, 640, 360) && l.padding[0] == 0 && l.padding[1] == 0);
    CHECK(is(l.fine[2], 80, 45) && is(l.coarse[0], 40, 24) && is(l.coarse[1], 20, 12));
    CHECK(l.coarsePadding[0] == 0 && l.coarsePadding[1] == 1);
    CHECK(is(l.blend[0], 640, 360) && is(l.blend[4], 40, 23));

    CHECK(usvkXefgGetLayout(1366, 768, &l));
    CHECK(is(l.flow, 688, 384) && l.padding[0] == 5 && l.padding[1] == 0);
    CHECK(is(l.fine[0], 344, 192) && is(l.coarse[0], 44, 24) && l.coarsePadding[0] == 1);
    CHECK(is(l.blend[0], 683, 384) && is(l.blend[2], 171, 96));

    CHECK(usvkXefgGetLayout(1920, 1080, &l));
    CHECK(is(l.flow, 960, 544) && l.padding[1] == 4 && is(l.coarse[1], 30, 17));

    CHECK(usvkXefgGetLayout(3840, 2160, &l));
    CHECK(is(l.fine[2], 240, 135) && is(l.coarse[0], 120, 68) && l.coarsePadding[1] == 0);
    CHECK(!usvkXefgGetLayout(128, 128, &l) && !usvkXefgGetLayout(1280, 720, nullptr));

    if (!failures)
        std::puts("XeSS frame generation layout: OK");
    return failures != 0;
}
