/* Copyright (c) 2026 Q2RTX FSR Vulkan contributors SPDX-License-Identifier: MIT */
/* Checks the embedded FSR 3 modules and writes them to the folder given, for spirv-val. */
#include "internal/usvk_fsr3_bundle.h"
#include "shaders/fsr3_framegen_spv.h"
#include <stdio.h>

static int save(const char* folder, const char* name, const uint32_t* words, size_t wordCount)
{
    char path[1024];
    FILE* file;
    size_t written;
    const int length = snprintf(path, sizeof(path), "%s/%s", folder, name);
    if (!words || wordCount < 5u || words[0] != 0x07230203u || length < 0 || (size_t)length >= sizeof(path))
        return 0;
    file = fopen(path, "wb");
    if (!file)
        return 0;
    written = fwrite(words, sizeof(*words), wordCount, file);
    return (fclose(file) == 0) & (written == wordCount);
}

int main(int argc, char** argv)
{
    if (argc != 2)
        return 2;
    for (uint32_t pass = 0; pass <= 10u; ++pass) {
        const uint32_t permutation = pass == 7u ? 39u : 7u;
        const uint32_t* words;
        size_t wordCount;
        FfxVkFsr3_3_1_5Module module;
        if (ffxVkFsr3_3_1_5GetModule(pass, permutation, &module) != FFX_VK_PORTABLE_OK ||
            ffxVkFsr3_3_1_5GetEmbeddedModule(pass, permutation, &words, &wordCount) != FFX_VK_PORTABLE_OK ||
            !save(argv[1], module.filename, words, wordCount))
            return 1;
    }
    for (size_t i = 0; i < FFX_VK_FSR3_3_1_6_FRAMEGEN_EMBEDDED_SPIRV_COUNT; ++i) {
        const FfxVkFsr3_3_1_6FramegenEmbeddedSpirv* module = &FFX_VK_FSR3_3_1_6_FRAMEGEN_EMBEDDED_SPIRV[i];
        if (!save(argv[1], module->filename, module->words, module->wordCount))
            return 1;
    }
    return 0;
}
