#!/usr/bin/env python3
# Copyright (C) 2026 Q2RTX contributors
# SPDX-License-Identifier: MIT
"""
Turns captures of Intel's frame generator into the files the library loads.

pack_xefg.py DXIL_SPIRV DEST MAIN INVERTED FULL_MOTION FULL_MOTION_INVERTED

The last four are directories written by capture.exe (see README.md). MAIN must hold saved
buffers; the others only add shader variants and may be captured with NOSAVE=1.
"""
import os
import re
import struct
import subprocess
import sys

# Passes in the order the library runs them; repeated names share a shader.
PASSES = (
    ["luminance", "coarse_down1", "coarse_down2", "coarse_a", "coarse_b"] + ["coarse_a"] * 4
    + ["coarse_up", "coarse_resize", "coarse_expand", "features", "fine_down1", "fine_down2", "fine_a"]
    + ["fine_b"] * 4 + ["fine_a", "fine_up", "flow", "splat", "warp"]
    + ["blend_down1", "blend_down2", "blend_down3", "blend_down4", "blend_middle", "blend_up4", "blend_mix4",
       "blend_up3", "blend_mix3", "blend_up", "blend_mix2", "blend_up", "output"])
VARIANTS = {"splat": ("", "_inverted", "", "_inverted"),
            "warp": ("", "_inverted", "_full", "_full_inverted")}
BINDING_UAV, BINDING_CBV, BINDING_SAMPLER = 16, 32, 48


def read_trace(directory):
    passes = []
    with open(os.path.join(directory, "trace.txt")) as trace:
        for line in trace:
            match = re.match(r"dispatch \d+ pso=(\w+)", line)
            if match:
                passes.append((match[1], []))
            elif passes and re.match(r"  [tb]\d+,0 [sc][rb]v r\d+", line):
                words = line.split()
                size = re.search(r"size=(\d+)", line)
                extent = re.search(r" n=(\d+) stride=(\d+)", line)
                bytes_ = int(size[1]) if size else int(extent[1]) * int(extent[2])
                passes[-1][1].append((words[0].split(",")[0], int(re.match(r"r(\d+)", words[2])[1]), bytes_, "fmt=61" in line))
    if [p for p in range(len(passes))] != list(range(len(PASSES))):
        sys.exit(f"{directory}: {len(passes)} passes captured, expected {len(PASSES)}")
    return passes


def rebind(words):
    """Gives textures and read-only buffers bindings 0-15, outputs 16+, constants 32+ and samplers 48+."""
    types, readonly, variables, at = {}, set(), {}, 5
    instructions = []
    while at < len(words):
        count, op = words[at] >> 16, words[at] & 0xFFFF
        w = words[at:at + count]
        instructions.append((at, op, w))
        if op in (25, 26, 32):              # image, sampler, pointer
            types[w[1]] = (op, w)
        elif op == 71 and w[2] == 24:       # NonWritable
            readonly.add(w[1])
        elif op == 59:
            variables[w[2]] = (types[w[1]][1][3], w[3])
        at += count
    for at, op, w in instructions:
        if op != 71 or w[2] != 33 or w[1] not in variables:
            continue
        pointee, storage = variables[w[1]]
        if storage == 2:
            words[at + 3] += BINDING_CBV
        elif storage == 12:
            words[at + 3] += 0 if w[1] in readonly else BINDING_UAV
        elif types[pointee][0] == 26:
            words[at + 3] += BINDING_SAMPLER
        elif types[pointee][1][7] == 2:
            words[at + 3] += BINDING_UAV
    return words


def convert(tool, source, target):
    subprocess.run([tool, source, "--output", target, "--enable-shader-i8-dot", "--ssbo-srv", "--ssbo-uav",
                    "--typed-uav-read-without-format"], check=True, stdout=subprocess.DEVNULL)
    data = open(target, "rb").read()
    words = rebind(list(struct.unpack(f"<{len(data) // 4}I", data)))
    with open(target, "wb") as out:
        out.write(struct.pack(f"<{len(words)}I", *words))


def main():
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    tool, target, *captures = sys.argv[1:]
    os.makedirs(target, exist_ok=True)
    traces = [read_trace(c) for c in captures]
    done = {}
    for index, name in enumerate(PASSES):
        for capture, trace, suffix in zip(captures, traces, VARIANTS.get(name, ("",) * 4)):
            shader, file = trace[index][0], name + suffix + ".spv"
            if done.setdefault(file, shader) != shader:
                sys.exit(f"{file}: pass {index} of {capture} uses a different shader")
            if not os.path.exists(os.path.join(target, file)) or done[file] is shader:
                convert(tool, os.path.join(capture, f"cs-{shader}.dxil"), os.path.join(target, file))

    # Every fixed table, 256-byte aligned, in pass and binding order.
    saved = {int(m[1]): f for f in os.listdir(captures[0]) if (m := re.match(r"pre\d+-r(\d+)\.bin", f))}
    written = {int(m[1]) for f in os.listdir(captures[0]) if (m := re.match(r"post\d+-r(\d+)\.bin", f))}
    weights = bytearray()
    for index, (_, tables) in enumerate(traces[0]):
        for register, resource, size, noise in sorted(tables, key=lambda t: (t[0][0], int(t[0][1:]))):
            if resource in written or (not size and not noise) or (index == 24 and register == "b1"):
                continue
            data = open(os.path.join(captures[0], saved[resource]), "rb").read()
            if noise:
                data = b"".join(data[y * 256:y * 256 + 32] for y in range(32))
                size = len(data)
            print(f"{PASSES[index]:14} {register:4} {size:7} bytes at {len(weights)}")
            weights += data[:size].ljust(size, b"\0")
            weights += b"\0" * (-len(weights) % 256)
    with open(os.path.join(target, "weights.bin"), "wb") as out:
        out.write(weights)
    print(f"{len(done)} shaders, {len(weights)} bytes of weights")


if __name__ == "__main__":
    main()
