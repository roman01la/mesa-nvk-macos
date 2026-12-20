#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Host-only checks for an existing NVK macOS build. No broker or device needed.

From the checkout root, run
    python3 src/nouveau/vulkan/tests/run_flow_latency_test.py build-macos
Use --shader to also require glslangValidator and spirv-val.
"""

import argparse
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def check_shader(tmp):
    # Validate both the checked-in bytecode and a fresh build. Different
    # glslang releases need not produce bit-for-bit identical modules.
    header = (HERE.parent / "nvk_optical_flow_spv.h").read_text()
    words = [int(w, 16) for w in re.findall(r"0x[0-9a-fA-F]+", header)]
    binary = tmp / "checked-in.spv"
    binary.write_bytes(struct.pack(f"<{len(words)}I", *words))
    fresh = tmp / "rebuilt.spv"
    subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.2",
                    HERE.parent / "nvk_optical_flow.comp", "-o", fresh], check=True)
    for module in [binary, fresh]:
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", module], check=True)
    if binary.read_bytes() != fresh.read_bytes():
        print("Both shaders validate but differ. Check the source and compiler version.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--shader", action="store_true")
    args = parser.parse_args()
    commands = json.loads((args.build / "compile_commands.json").read_text())
    obj = next((c for c in commands if Path(c["file"]).name == "nvk_low_latency.c"), None)
    if obj is None:
        parser.error("This build does not include NVK low latency support.")

    # Use the existing Meson ABI flags and generated headers, without invoking
    # Ninja or writing to its object or dependency files.
    cmd = obj.get("arguments") or shlex.split(obj["command"])
    flags = []
    tokens = iter(cmd)
    for token in tokens:
        if token in ("-o", "-MF", "-MQ", "-MT"):
            next(tokens)
        elif token not in ("-MD", "-MMD", "-c", obj["file"]):
            flags.append(token)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        test = tmp / "flow_latency"
        subprocess.run(flags + [
            "-Os", "-fvisibility=hidden", "-ffunction-sections", "-Wl,-dead_strip",
            "-Wno-unused-command-line-argument", "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all", HERE / "nvk_flow_latency_test.c",
            "src/util/libmesa_util.a", "src/c11/impl/libmesa_util_c11.a", "-o", test,
        ], cwd=obj["directory"], check=True)
        subprocess.run([test], check=True)
        if args.shader:
            check_shader(tmp)


if __name__ == "__main__":
    main()
