// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Converts a DXIL compute shader with dxil-spirv, using the settings of its own command line.
#include "setup.hpp"

#include "usvk_dxil_names.h"
#include "dxil_spirv_c.h"

namespace usvk::setup {
namespace {
struct Constants {
    uint32_t index, words;
};

void place(dxil_spv_vulkan_binding &to, const dxil_spv_d3d_binding &from)
{
    to.set = from.register_space;
    to.binding = from.register_index;
}
void placeBuffer(dxil_spv_vulkan_binding &to, const dxil_spv_d3d_binding &from)
{
    place(to, from);
    if (from.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER || from.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER)
        to.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
}
dxil_spv_bool mapSrv(void *, const dxil_spv_d3d_binding *from, dxil_spv_srv_vulkan_binding *to)
{
    *to = {};
    placeBuffer(to->buffer_binding, *from);
    to->offset_binding.set = 15;
    return DXIL_SPV_TRUE;
}
dxil_spv_bool mapUav(void *, const dxil_spv_uav_d3d_binding *from, dxil_spv_uav_vulkan_binding *to)
{
    *to = {};
    placeBuffer(to->buffer_binding, from->d3d_binding);
    to->offset_binding.set = 15;
    return DXIL_SPV_TRUE;
}
dxil_spv_bool mapSampler(void *, const dxil_spv_d3d_binding *from, dxil_spv_vulkan_binding *to)
{
    *to = {};
    place(*to, *from);
    return DXIL_SPV_TRUE;
}
dxil_spv_bool mapCbv(void *user, const dxil_spv_d3d_binding *from, dxil_spv_cbv_vulkan_binding *to)
{
    const Constants &constants = *static_cast<const Constants *>(user);
    *to = {};
    if (constants.words && !from->register_space && constants.index == from->register_index) {
        to->push_constant = DXIL_SPV_TRUE;
    } else {
        place(to->vulkan.uniform_binding, *from);
    }
    return DXIL_SPV_TRUE;
}
} // namespace

Words dxilToSpirv(const Bytes &shader, uint32_t constantRegister, uint32_t constantWords)
{
    Constants constants = {constantRegister, constantWords};
    dxil_spv_parsed_blob blob = nullptr;
    dxil_spv_converter converter = nullptr;
    dxil_spv_compiled_spirv spirv = {};
    if (dxil_spv_parse_dxil_blob(shader.data(), shader.size(), &blob) != DXIL_SPV_SUCCESS)
        throw Error("a shader is not readable");
    if (dxil_spv_create_converter(blob, &converter) != DXIL_SPV_SUCCESS) {
        dxil_spv_parsed_blob_free(blob);
        throw Error("a shader is not readable");
    }
    dxil_spv_converter_set_srv_remapper(converter, mapSrv, nullptr);
    dxil_spv_converter_set_uav_remapper(converter, mapUav, nullptr);
    dxil_spv_converter_set_sampler_remapper(converter, mapSampler, nullptr);
    dxil_spv_converter_set_cbv_remapper(converter, mapCbv, &constants);
    dxil_spv_converter_set_root_constant_word_count(converter, constants.words);

    const dxil_spv_option_shader_i8_dot dot = {{DXIL_SPV_OPTION_SHADER_I8_DOT}, DXIL_SPV_TRUE};
    const dxil_spv_option_ssbo_alignment alignment = {{DXIL_SPV_OPTION_SSBO_ALIGNMENT}, 1};
    const dxil_spv_option_typed_uav_read_without_format reads = {{DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT}, DXIL_SPV_TRUE};
    const dxil_spv_option_scalar_block_layout scalar = {{DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT}, DXIL_SPV_TRUE, DXIL_SPV_TRUE};
    const dxil_spv_options_float_controls_2 floats = {{DXIL_SPV_OPTION_FLOAT_CONTROLS_2}, DXIL_SPV_TRUE};
    for (const dxil_spv_option_base *option : {&dot.base, &alignment.base, &reads.base, &scalar.base, &floats.base})
        dxil_spv_converter_add_option(converter, option);

    const bool done = dxil_spv_converter_run(converter) == DXIL_SPV_SUCCESS &&
                      dxil_spv_converter_get_compiled_spirv(converter, &spirv) == DXIL_SPV_SUCCESS;
    Words words;
    if (done)
        words = toWords(static_cast<const uint8_t *>(spirv.data), spirv.size);
    dxil_spv_converter_free(converter);
    dxil_spv_parsed_blob_free(blob);
    if (!done)
        throw Error("a shader cannot be converted");
    return words;
}

} // namespace usvk::setup
