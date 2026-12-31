// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Turns the PTX compute shaders inside NVIDIA's DLSS DLLs into Vulkan GLSL.
#pragma once

#include "setup.hpp"

#include <map>
#include <unordered_map>

namespace usvk::setup::ptx {

struct Instruction {
    std::string op;
    std::vector<std::string> args;
    std::string pred; // empty: always
    bool neg = false;
    std::string label;
};

struct Entry {
    std::string name, param;
    std::unordered_map<std::string, std::string> regs;
    std::vector<std::pair<std::string, uint32_t>> shared;
    std::vector<Instruction> code;
};

// The PTX texts in a DLL.
std::vector<std::string> modules(const Bytes &dll);
// The name of a text's first entry point, or nothing.
std::string firstEntry(const std::string &text);
bool hasTarget(const std::string &text, const std::string &target);
Entry parse(const std::string &text);

// `width` threads make a row of the launch. `formats` gives the Vulkan format of the texture or image whose handle is
// at an argument offset; without it they are floats. Bindings follow the offsets, textures first.
std::string imageShader(const Entry &entry, uint32_t width = 16, uint32_t threads = 256, const std::map<int, int> &formats = {});

// PTX rounds after every operation, so mark each one NoContraction.
void exactFloats(Words &spirv);

} // namespace usvk::setup::ptx
