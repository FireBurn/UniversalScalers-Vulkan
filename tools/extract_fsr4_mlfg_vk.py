#!/usr/bin/env python3
"""
Extract and normalize Vulkan SPIR-V shaders and the FP8 initializer weight blob
from AMD's official FidelityFX Frame Generation Vulkan DLL
(amd_fidelityfx_framegeneration_vk.dll from FidelityFX SDK v2.4.0,
SHA-256 d002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4).

Extracts:
  - mlfg_initializers.bin  : 10,657,152-byte shared FP8 weight blob
  - dilate_00.spv          : CsDilate (render-res MV, no jitter cancellation)
  - dilate_01.spv          : CsDilate (display-res MV)
  - dilate_10.spv          : CsDilate (render-res MV + jitter cancellation)
  - splatting64.spv        : CsAMDSplatting64Constants (R64ui atomic splatting)
  - compute_fwd_mv.spv     : CsComputeFwdMVUsingMatConstants
  - mlfi_4k_pass000..190.spv : 191 neural optical-flow + frame-synthesis passes (<= 4K)
  - mlfi_8k_pass000..190.spv : 191 neural optical-flow + frame-synthesis passes (> 4K)
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil
import struct
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

EXPECTED_DLL_SIZE = 36806928
EXPECTED_DLL_SHA256 = "d002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4"

# PE .rdata bounds (raw_off=0x118400, raw_sz=0x21d5000)
RDATA_RAW_START = 0x118400
RDATA_RAW_END = 0x118400 + 0x21D5000

# InitializerBuffer weight blob shared by both 4K and 8K models
INIT_RAW_OFFSET = 0xDF74B0
INIT_BYTE_SIZE = 0xA29D80  # 10,657,152 bytes

# Helper SPIR-V shaders (exact raw offsets and sizes in amd_fidelityfx_framegeneration_vk.dll)
HELPER_SHADERS: Dict[str, Tuple[int, int]] = {
    "dilate_00.spv": (0x21B8B00, 9008),
    "dilate_01.spv": (0x21BBBC0, 4232),
    "dilate_10.spv": (0x21BF0F0, 9064),
    "compute_fwd_mv.spv": (0x21BCCA0, 5004),
    "splatting64.spv": (0x21BE070, 4204),
}

SPV_MAGIC = 0x07230203
SPV_OP_NAME = 5
SPV_OP_EXTENSION = 10
SPV_OP_ENTRY_POINT = 15
SPV_OP_CAPABILITY = 17
SPV_OP_TYPE_INT = 21
SPV_OP_TYPE_FLOAT = 22
SPV_OP_TYPE_VECTOR = 23
SPV_OP_TYPE_IMAGE = 25
SPV_OP_TYPE_SAMPLER = 26
SPV_OP_TYPE_SAMPLED_IMAGE = 27
SPV_OP_TYPE_POINTER = 32
SPV_OP_TYPE_FUNCTION = 33
SPV_OP_CONSTANT = 43
SPV_OP_FUNCTION = 54
SPV_OP_FUNCTION_END = 56
SPV_OP_VARIABLE = 59
SPV_OP_LOAD = 61
SPV_OP_DECORATE = 71
SPV_OP_COMPOSITE_EXTRACT = 81
SPV_OP_SAMPLED_IMAGE = 86
SPV_OP_IMAGE_SAMPLE_IMPLICIT_LOD = 87
SPV_OP_IMAGE_FETCH = 95
SPV_OP_IMAGE_READ = 98
SPV_OP_IMAGE_WRITE = 99
SPV_OP_UCONVERT = 113
SPV_OP_FCONVERT = 115
SPV_OP_SHIFT_LEFT_LOGICAL = 196
SPV_OP_BITWISE_OR = 197

SPV_STORAGE_CLASS_UNIFORM_CONSTANT = 0
SPV_DEC_BINDING = 33
SPV_DEC_DESCRIPTOR_SET = 34
SPV_CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT = 56
SPV_CAP_INT64_IMAGE_EXT = 5016

NO_RESULT_TYPE = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    48, 55, 56, 60, 62, 63, 71, 72, 73, 74, 75, 99, 224, 225, 245, 246, 247, 248, 249, 250, 252, 253, 254, 255,
}


def parse_spirv_instructions(spv_bytes: bytes) -> Tuple[List[int], List[List[int]]]:
    if len(spv_bytes) < 20 or len(spv_bytes) % 4 != 0:
        raise ValueError("Invalid SPIR-V byte length")
    words = list(struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes))
    if words[0] != SPV_MAGIC:
        raise ValueError("Invalid SPIR-V magic")
    insts: List[List[int]] = []
    off = 5
    while off < len(words):
        cnt = words[off] >> 16
        if cnt == 0 or off + cnt > len(words):
            raise ValueError("Truncated SPIR-V instruction")
        insts.append(words[off : off + cnt])
        off += cnt
    return words[:5], insts


def strip_storage_image_formats(spv_bytes: bytes) -> bytes:
    """
    Rewrite storage OpTypeImage (%float/%half, Sampled=2, known format != Unknown)
    to Unknown and ensure OpCapability StorageImageWriteWithoutFormat is present
    so pass190 can write to R16G16B16A16_SFLOAT or any swapchain-compatible format.
    """
    header, insts = parse_spirv_instructions(spv_bytes)
    needs_cap = False
    for ins in insts:
        op = ins[0] & 0xFFFF
        # OpTypeImage: [word0, result_id, sampled_type, dim, depth, arrayed, ms, sampled, format, ...]
        if op == SPV_OP_TYPE_IMAGE and len(ins) >= 9 and ins[7] == 2 and ins[8] != 0:
            # Keep R64ui (format 40?) untouched? In SPIR-V ImageFormat:
            # 1=Rgba32f, 2=Rgba16f, 12=Rg16f, 34=R64ui? Check actual:
            # Only strip float formats (1=Rgba32f, 2=Rgba16f, 4=Rgba8, etc.), never R64ui atomics!
            if ins[8] in (1, 2, 4, 12):
                ins[8] = 0
                needs_cap = True
    if not needs_cap:
        return spv_bytes

    has_cap = any(
        (ins[0] & 0xFFFF) == SPV_OP_CAPABILITY and len(ins) >= 2 and ins[1] == SPV_CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT
        for ins in insts
    )
    out = list(header)
    cap_inserted = False
    for ins in insts:
        op = ins[0] & 0xFFFF
        out.extend(ins)
        if not has_cap and not cap_inserted and op == SPV_OP_CAPABILITY:
            out.extend([(2 << 16) | SPV_OP_CAPABILITY, SPV_CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT])
            cap_inserted = True
    return struct.pack(f"<{len(out)}I", *out)


def normalize_half_image_io(spv_bytes: bytes) -> bytes:
    header, insts = parse_spirv_instructions(spv_bytes)

    half_types = set()
    float_type = 0
    for ins in insts:
        if (ins[0] & 0xFFFF) == SPV_OP_TYPE_FLOAT and len(ins) == 3:
            if ins[2] == 16:
                half_types.add(ins[1])
            elif ins[2] == 32:
                float_type = ins[1]

    has_half_img = any(
        (ins[0] & 0xFFFF) == SPV_OP_TYPE_IMAGE and len(ins) >= 9 and ins[2] in half_types
        for ins in insts
    )
    if not has_half_img or float_type == 0:
        return spv_bytes

    next_id = header[3]
    decls: List[List[int]] = []
    promoted_types = {ht: float_type for ht in half_types}
    float_vec_types: Dict[int, int] = {}
    for ins in insts:
        if (ins[0] & 0xFFFF) == SPV_OP_TYPE_VECTOR and len(ins) == 4 and ins[2] == float_type:
            float_vec_types.setdefault(ins[3], ins[1])
    for ins in insts:
        if (ins[0] & 0xFFFF) == SPV_OP_TYPE_VECTOR and len(ins) == 4 and ins[2] in half_types:
            if ins[3] in float_vec_types:
                promoted = float_vec_types[ins[3]]
            else:
                promoted = next_id
                next_id += 1
                decls.append([(4 << 16) | SPV_OP_TYPE_VECTOR, promoted, float_type, ins[3]])
                float_vec_types[ins[3]] = promoted
            promoted_types[ins[1]] = promoted

    half_value_types: Dict[int, int] = {}
    for ins in insts:
        op = ins[0] & 0xFFFF
        if op not in NO_RESULT_TYPE and len(ins) >= 3 and ins[1] in promoted_types:
            half_value_types[ins[2]] = ins[1]

    aliases: Dict[int, int] = {}
    canonical: List[List[int]] = []

    def resolve(tid: int) -> int:
        return aliases.get(tid, tid)

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_TYPE_IMAGE and len(ins) >= 9:
            if ins[2] in half_types:
                ins[2] = float_type
        elif op == SPV_OP_TYPE_SAMPLED_IMAGE and len(ins) == 3:
            ins[2] = resolve(ins[2])
        elif op == SPV_OP_TYPE_POINTER and len(ins) == 4:
            ins[3] = resolve(ins[3])
        else:
            continue
        found = None
        for cand in canonical:
            if cand[0] == ins[0] and cand[2:] == ins[2:]:
                found = cand[1]
                break
        if found is not None:
            aliases[ins[1]] = found
        else:
            canonical.append(ins)

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op not in NO_RESULT_TYPE and len(ins) >= 3:
            ins[1] = resolve(ins[1])
        if op in (SPV_OP_NAME, SPV_OP_DECORATE) and len(ins) >= 3:
            ins[1] = resolve(ins[1])
        if op == SPV_OP_TYPE_FUNCTION:
            for i in range(2, len(ins)):
                ins[i] = resolve(ins[i])

    out = list(header)
    decls_added = False
    for ins in insts:
        op = ins[0] & 0xFFFF
        if op in (SPV_OP_TYPE_IMAGE, SPV_OP_TYPE_SAMPLED_IMAGE, SPV_OP_TYPE_POINTER) and len(ins) >= 2 and ins[1] in aliases:
            continue
        if op == SPV_OP_FUNCTION and not decls_added:
            for d in decls:
                out.extend(d)
            decls_added = True
        if SPV_OP_IMAGE_SAMPLE_IMPLICIT_LOD <= op <= SPV_OP_IMAGE_READ and len(ins) >= 4 and ins[1] in promoted_types:
            tmp = next_id
            next_id += 1
            new_ins = list(ins)
            new_ins[1] = promoted_types[ins[1]]
            new_ins[2] = tmp
            out.extend(new_ins)
            out.extend([(4 << 16) | SPV_OP_FCONVERT, ins[1], ins[2], tmp])
            continue
        if op == SPV_OP_IMAGE_WRITE and len(ins) >= 4 and ins[3] in half_value_types:
            tmp = next_id
            next_id += 1
            ht = half_value_types[ins[3]]
            out.extend([(4 << 16) | SPV_OP_FCONVERT, promoted_types[ht], tmp, ins[3]])
            new_ins = list(ins)
            new_ins[3] = tmp
            out.extend(new_ins)
            continue
        out.extend(ins)
    out[3] = next_id
    return struct.pack(f"<{len(out)}I", *out)


def rewrite_sampled_uint64_image_to_uvec2(spv_bytes: bytes) -> bytes:
    """
    Vulkan does not allow VK_FORMAT_R64_UINT to be bound as SAMPLED_IMAGE.
    Rewrite any sampled uint64 OpTypeImage (Sampled=1) + OpImageFetch to sample
    R32G32_UINT (%v4uint) and reconstruct the 64-bit word (uint64(word1) << 32 | word0).
    """
    header, insts = parse_spirv_instructions(spv_bytes)
    uint32_id: Optional[int] = None
    uint64_id: Optional[int] = None
    v4uint_id: Optional[int] = None
    ulong32_id: Optional[int] = None

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_TYPE_INT and len(ins) >= 4:
            if ins[2] == 32 and ins[3] == 0 and uint32_id is None:
                uint32_id = ins[1]
            elif ins[2] == 64 and ins[3] == 0 and uint64_id is None:
                uint64_id = ins[1]

    if uint32_id is None or uint64_id is None:
        return spv_bytes

    sampled_u64_img_types = set()
    remaining_u64_img_types = set()
    ptr_types_to_sampled_u64 = set()
    var_sampled_u64 = set()
    loaded_sampled_u64 = set()

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_TYPE_IMAGE and len(ins) >= 9 and ins[2] == uint64_id:
            if ins[7] == 1:  # Sampled == 1 -> SAMPLED_IMAGE
                sampled_u64_img_types.add(ins[1])
            else:
                remaining_u64_img_types.add(ins[1])
        elif op == SPV_OP_TYPE_VECTOR and len(ins) >= 4:
            if ins[2] == uint32_id and ins[3] == 4 and v4uint_id is None:
                v4uint_id = ins[1]
        elif op == SPV_OP_CONSTANT and len(ins) >= 5:
            if ins[1] == uint64_id and ins[3] == 32 and ins[4] == 0 and ulong32_id is None:
                ulong32_id = ins[2]

    if not sampled_u64_img_types:
        return spv_bytes

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_TYPE_POINTER and len(ins) >= 4 and ins[3] in sampled_u64_img_types:
            ptr_types_to_sampled_u64.add(ins[1])
        elif op == SPV_OP_VARIABLE and len(ins) >= 4 and ins[1] in ptr_types_to_sampled_u64:
            var_sampled_u64.add(ins[2])
        elif op == SPV_OP_LOAD and len(ins) >= 4 and ins[3] in var_sampled_u64:
            loaded_sampled_u64.add(ins[2])

    next_id = header[3]
    decls: List[List[int]] = []
    if v4uint_id is None:
        v4uint_id = next_id
        next_id += 1
        decls.append([(4 << 16) | SPV_OP_TYPE_VECTOR, v4uint_id, uint32_id, 4])
    if ulong32_id is None:
        ulong32_id = next_id
        next_id += 1
        decls.append([(5 << 16) | SPV_OP_CONSTANT, uint64_id, ulong32_id, 32, 0])

    strip_int64_image_ext = (len(remaining_u64_img_types) == 0)
    out = list(header)
    decls_inserted = False
    i = 0
    while i < len(insts):
        ins = insts[i]
        op = ins[0] & 0xFFFF

        if strip_int64_image_ext:
            if op == SPV_OP_CAPABILITY and len(ins) >= 2 and ins[1] == SPV_CAP_INT64_IMAGE_EXT:
                i += 1
                continue
            if op == SPV_OP_EXTENSION:
                ext_bytes = struct.pack(f"<{len(ins) - 1}I", *ins[1:]).split(b"\x00", 1)[0]
                if ext_bytes == b"SPV_EXT_shader_image_int64":
                    i += 1
                    continue

        if op == SPV_OP_TYPE_IMAGE and ins[1] in sampled_u64_img_types:
            new_ins = list(ins)
            new_ins[2] = uint32_id
            out.extend(new_ins)
            i += 1
            continue

        if op == SPV_OP_FUNCTION and not decls_inserted:
            for d in decls:
                out.extend(d)
            decls_inserted = True

        if (
            op == SPV_OP_IMAGE_FETCH
            and len(ins) >= 5
            and ins[3] in loaded_sampled_u64
            and i + 1 < len(insts)
            and (insts[i + 1][0] & 0xFFFF) == SPV_OP_COMPOSITE_EXTRACT
            and len(insts[i + 1]) == 5
            and insts[i + 1][3] == ins[2]
            and insts[i + 1][4] == 0
        ):
            orig_u64_id = insts[i + 1][2]
            fetch_u4 = next_id
            lo_u32 = next_id + 1
            hi_u32 = next_id + 2
            lo_u64 = next_id + 3
            hi_u64 = next_id + 4
            hi_shl = next_id + 5
            next_id += 6

            new_fetch = list(ins)
            new_fetch[1] = v4uint_id
            new_fetch[2] = fetch_u4
            out.extend(new_fetch)
            out.extend([(5 << 16) | SPV_OP_COMPOSITE_EXTRACT, uint32_id, lo_u32, fetch_u4, 0])
            out.extend([(5 << 16) | SPV_OP_COMPOSITE_EXTRACT, uint32_id, hi_u32, fetch_u4, 1])
            out.extend([(4 << 16) | SPV_OP_UCONVERT, uint64_id, lo_u64, lo_u32])
            out.extend([(4 << 16) | SPV_OP_UCONVERT, uint64_id, hi_u64, hi_u32])
            out.extend([(5 << 16) | SPV_OP_SHIFT_LEFT_LOGICAL, uint64_id, hi_shl, hi_u64, ulong32_id])
            out.extend([(5 << 16) | SPV_OP_BITWISE_OR, uint64_id, orig_u64_id, lo_u64, hi_shl])
            i += 2
            continue

        out.extend(ins)
        i += 1

    out[3] = next_id
    return struct.pack(f"<{len(out)}I", *out)


def rewrite_uint_gather_nearest_sampler(spv_bytes: bytes) -> bytes:
    """
    mlfi pass152/190 perform OpImageGather on R32G32_UINT bindings 5/6 using
    %g_sampler_linear (VK_FILTER_LINEAR, binding 320), which violates Vulkan
    VUID-vkCmdDispatch-magFilter-04553 for integer sampled images.
    Add a nearest sampler at DescriptorSet 0 Binding 321 and route all integer
    OpSampledImage operations to it.
    """
    header, insts = parse_spirv_instructions(spv_bytes)
    uint32_id: Optional[int] = None
    sampler_type_id: Optional[int] = None
    ptr_sampler_type_id: Optional[int] = None

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_TYPE_INT and len(ins) >= 4 and ins[2] == 32 and ins[3] == 0 and uint32_id is None:
            uint32_id = ins[1]
        elif op == SPV_OP_TYPE_SAMPLER and len(ins) >= 2 and sampler_type_id is None:
            sampler_type_id = ins[1]

    if uint32_id is None or sampler_type_id is None:
        return spv_bytes

    uint_img_types = set()
    uint_sampled_img_types = set()
    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_TYPE_IMAGE and len(ins) >= 9 and ins[2] == uint32_id and ins[7] == 1:
            uint_img_types.add(ins[1])
        elif op == SPV_OP_TYPE_POINTER and len(ins) >= 4 and ins[2] == SPV_STORAGE_CLASS_UNIFORM_CONSTANT and ins[3] == sampler_type_id:
            ptr_sampler_type_id = ins[1]

    if not uint_img_types or ptr_sampler_type_id is None:
        return spv_bytes

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_TYPE_SAMPLED_IMAGE and len(ins) >= 3 and ins[2] in uint_img_types:
            uint_sampled_img_types.add(ins[1])

    if not uint_sampled_img_types:
        return spv_bytes

    has_uint_sampled_op = any(
        (ins[0] & 0xFFFF) == SPV_OP_SAMPLED_IMAGE and len(ins) >= 5 and ins[1] in uint_sampled_img_types
        for ins in insts
    )
    if not has_uint_sampled_op:
        return spv_bytes

    linear_sampler_var: Optional[int] = None
    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_VARIABLE and len(ins) >= 4 and ins[1] == ptr_sampler_type_id and ins[3] == SPV_STORAGE_CLASS_UNIFORM_CONSTANT:
            linear_sampler_var = ins[2]
            break

    if linear_sampler_var is None:
        return spv_bytes

    next_id = header[3]
    nearest_var_id = next_id
    next_id += 1

    out = list(header)
    decor_emitted = False
    var_emitted = False

    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_ENTRY_POINT and len(ins) >= 4:
            new_ins = list(ins) + [nearest_var_id]
            new_ins[0] = (len(new_ins) << 16) | SPV_OP_ENTRY_POINT
            out.extend(new_ins)
            continue

        if op == SPV_OP_SAMPLED_IMAGE and len(ins) >= 5 and ins[1] in uint_sampled_img_types:
            tmp_s = next_id
            next_id += 1
            out.extend([(4 << 16) | SPV_OP_LOAD, sampler_type_id, tmp_s, nearest_var_id])
            new_ins = list(ins)
            new_ins[4] = tmp_s
            out.extend(new_ins)
            continue

        out.extend(ins)

        if (
            not decor_emitted
            and op == SPV_OP_DECORATE
            and len(ins) >= 4
            and ins[1] == linear_sampler_var
            and ins[2] == SPV_DEC_BINDING
        ):
            out.extend([(4 << 16) | SPV_OP_DECORATE, nearest_var_id, SPV_DEC_DESCRIPTOR_SET, 0])
            out.extend([(4 << 16) | SPV_OP_DECORATE, nearest_var_id, SPV_DEC_BINDING, 321])
            decor_emitted = True
        elif not var_emitted and op == SPV_OP_VARIABLE and len(ins) >= 4 and ins[2] == linear_sampler_var:
            out.extend([(4 << 16) | SPV_OP_VARIABLE, ptr_sampler_type_id, nearest_var_id, SPV_STORAGE_CLASS_UNIFORM_CONSTANT])
            var_emitted = True

    out[3] = next_id
    return struct.pack(f"<{len(out)}I", *out)


def normalize_entry_point(spv_bytes: bytes) -> bytes:
    header, insts = parse_spirv_instructions(spv_bytes)
    out = list(header)
    for ins in insts:
        op = ins[0] & 0xFFFF
        if op == SPV_OP_ENTRY_POINT and len(ins) >= 4:
            str_end = 3
            while str_end < len(ins):
                w = ins[str_end]
                str_end += 1
                if (w & 0xFF) == 0 or (w & 0xFF00) == 0 or (w & 0xFF0000) == 0 or (w & 0xFF000000) == 0:
                    break
            interface_ids = ins[str_end:]
            main_words = [0x6E69616D, 0x00000000]  # "main\0\0\0\0"
            new_ins = [0, ins[1], ins[2]] + main_words + interface_ids
            new_ins[0] = (len(new_ins) << 16) | SPV_OP_ENTRY_POINT
            out.extend(new_ins)
            continue
        out.extend(ins)
    return struct.pack(f"<{len(out)}I", *out)


def scan_mlfi_passes(dll_bytes: bytes) -> Tuple[Dict[int, bytes], Dict[int, bytes]]:
    passes_4k: Dict[int, bytes] = {}
    passes_8k: Dict[int, bytes] = {}
    magic = struct.pack("<I", SPV_MAGIC)
    idx = RDATA_RAW_START
    while True:
        idx = dll_bytes.find(magic, idx, RDATA_RAW_END)
        if idx == -1:
            break
        if idx % 4 == 0:
            ver = struct.unpack_from("<I", dll_bytes, idx + 4)[0]
            if 0x00010000 <= ver <= 0x00010600:
                pos = idx + 20
                ep = None
                valid_end = None
                while pos + 4 <= RDATA_RAW_END:
                    w = struct.unpack_from("<I", dll_bytes, pos)[0]
                    wc, op = w >> 16, w & 0xFFFF
                    if wc == 0 or pos + wc * 4 > RDATA_RAW_END or (w == SPV_MAGIC and pos > idx + 20):
                        break
                    if op == SPV_OP_ENTRY_POINT and wc >= 4:
                        ep = dll_bytes[pos + 12 : pos + wc * 4].split(b"\x00", 1)[0].decode(errors="ignore")
                    elif op == SPV_OP_FUNCTION_END:
                        nxt = struct.unpack_from("<I", dll_bytes, pos + wc * 4)[0] if pos + wc * 4 + 4 <= RDATA_RAW_END else 0
                        if (nxt & 0xFFFF) != SPV_OP_FUNCTION:
                            valid_end = pos + wc * 4
                            break
                    pos += wc * 4
                if valid_end and ep:
                    if ep.startswith("mlfi_4k_pass"):
                        pid = int(ep[len("mlfi_4k_pass") :])
                        passes_4k[pid] = dll_bytes[idx:valid_end]
                    elif ep.startswith("mlfi_8k_pass"):
                        pid = int(ep[len("mlfi_8k_pass") :])
                        passes_8k[pid] = dll_bytes[idx:valid_end]
        idx += 4

    if len(passes_4k) != 191 or set(passes_4k.keys()) != set(range(191)):
        raise RuntimeError(f"Expected 191 mlfi_4k_pass* shaders, found {len(passes_4k)}")
    if len(passes_8k) != 191 or set(passes_8k.keys()) != set(range(191)):
        raise RuntimeError(f"Expected 191 mlfi_8k_pass* shaders, found {len(passes_8k)}")
    return passes_4k, passes_8k


def uses_coopmat2_fconvert(spv_bytes: bytes) -> bool:
    """Detect SPV_NV_cooperative_matrix2 MatrixB->Acc OpFConvert modules."""
    return b"SPV_NV_cooperative_matrix2" in spv_bytes and b"spirvIntrinsicType" in spv_bytes


def extract_fsr4_mlfg_bundle(
    dll_path: pathlib.Path,
    out_dir: pathlib.Path,
    tiers: Sequence[str] = ("4k", "8k"),
    validate: bool = True,
) -> Dict[str, int]:
    dll_bytes = dll_path.read_bytes()
    if len(dll_bytes) != EXPECTED_DLL_SIZE:
        raise ValueError(f"Unexpected DLL size {len(dll_bytes)} (expected {EXPECTED_DLL_SIZE})")
    digest = hashlib.sha256(dll_bytes).hexdigest()
    if digest != EXPECTED_DLL_SHA256:
        raise ValueError(f"Unexpected DLL SHA-256 {digest} (expected {EXPECTED_DLL_SHA256})")

    out_dir.mkdir(parents=True, exist_ok=True)
    spirv_val = shutil.which("spirv-val") if validate else None

    stats = {"shaders": 0, "initializers": 0, "validated": 0}

    def normalize_and_maybe_validate(raw_spv: bytes, name: str, allow_cm2_skip: bool) -> bytes:
        spv = normalize_entry_point(raw_spv)
        spv = strip_storage_image_formats(spv)
        spv = normalize_half_image_io(spv)
        spv = rewrite_sampled_uint64_image_to_uvec2(spv)
        spv = rewrite_uint_gather_nearest_sampler(spv)
        should_val = bool(spirv_val) and not (allow_cm2_skip and uses_coopmat2_fconvert(spv))
        if should_val and spirv_val:
            proc = subprocess.run(
                [spirv_val, "--target-env", "vulkan1.3", "-"],
                input=spv,
                capture_output=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"spirv-val failed for {name}:\n{proc.stderr.decode()}")
            stats["validated"] += 1
        return spv

    # 1. Shared FP8 initializer weight blob (10,657,152 bytes)
    init_blob = dll_bytes[INIT_RAW_OFFSET : INIT_RAW_OFFSET + INIT_BYTE_SIZE]
    if len(init_blob) != INIT_BYTE_SIZE:
        raise RuntimeError("Truncated InitializerBuffer weight blob")
    (out_dir / "mlfg_initializers.bin").write_bytes(init_blob)
    stats["initializers"] += 1

    # 2. Helper compute shaders
    for fname, (off, size) in HELPER_SHADERS.items():
        norm = normalize_and_maybe_validate(dll_bytes[off : off + size], fname, False)
        (out_dir / fname).write_bytes(norm)
        stats["shaders"] += 1

    # 3. 191 neural MLFI passes (4K and/or 8K)
    passes_4k, passes_8k = scan_mlfi_passes(dll_bytes)
    tier_map = {"4k": passes_4k, "8k": passes_8k}
    for tier in tiers:
        tpasses = tier_map[tier]
        for pid in range(191):
            fname = f"mlfi_{tier}_pass{pid:03d}.spv"
            norm = normalize_and_maybe_validate(tpasses[pid], fname, True)
            (out_dir / fname).write_bytes(norm)
            stats["shaders"] += 1

    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dll",
        type=pathlib.Path,
        required=True,
        help="Path to amd_fidelityfx_framegeneration_vk.dll (FidelityFX SDK v2.4.0)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("baseq2/fsr4_mlfg_shaders"),
        help="Output directory for extracted SPIR-V and initializer assets",
    )
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=("4k", "8k"),
        default=["4k", "8k"],
        help="Resolution shader tiers to extract",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip spirv-val --target-env vulkan1.3 validation",
    )
    args = parser.parse_args(argv)
    stats = extract_fsr4_mlfg_bundle(
        args.dll,
        args.out,
        tiers=args.tiers,
        validate=not args.no_validate,
    )
    print(
        f"Extracted {stats['shaders']} SPIR-V files and {stats['initializers']} "
        f"initializer blob ({INIT_BYTE_SIZE} bytes) into {args.out} "
        f"({stats['validated']} SPIR-V modules validated with spirv-val --target-env vulkan1.3)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
