// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Compiles the shaders made from NVIDIA's kernels, with the glslang in `upstream`.
#include "setup.hpp"

#include "usvk_glslang_names.h"
#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <SPIRV/GlslangToSpv.h>

#include <algorithm>

namespace usvk::setup {

Words compileGlsl(const std::string &text)
{
    struct Process {
        Process() { glslang::InitializeProcess(); }
        ~Process() { glslang::FinalizeProcess(); }
    };
    static const Process process;
    const auto messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
    const char *const source = text.c_str();
    // The program has to go before the shader.
    glslang::TShader shader(EShLangCompute);
    glslang::TProgram program;
    shader.setStrings(&source, 1);
    shader.setEnvInput(glslang::EShSourceGlsl, EShLangCompute, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);
    if (!shader.parse(GetDefaultResources(), 100, false, messages))
        throw Error(shader.getInfoLog());
    program.addShader(&shader);
    if (!program.link(messages) || !program.mapIO())
        throw Error(program.getInfoLog());
    Words words;
    glslang::GlslangToSpv(*program.getIntermediate(EShLangCompute), words);
    // Without the names and other notes for debuggers.
    Words out(words.begin(), words.begin() + ptrdiff_t(std::min<size_t>(5, words.size())));
    for (size_t at = 5; at < words.size();) {
        const uint32_t operation = words[at] & 0xFFFF, length = words[at] >> 16;
        if (!length || length > words.size() - at)
            throw Error("damaged SPIR-V");
        if (operation < 2 || (operation > 8 && operation != 330)) // OpSource to OpLine, OpModuleProcessed
            out.insert(out.end(), words.begin() + ptrdiff_t(at), words.begin() + ptrdiff_t(at + length));
        at += length;
    }
    if (out.size() < 6)
        throw Error("no SPIR-V was made");
    return out;
}

} // namespace usvk::setup
