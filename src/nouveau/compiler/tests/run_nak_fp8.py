#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run the CPU-only NAK FP8 and matrix tile checks on a built macOS Mesa tree.

    python3 src/nouveau/compiler/tests/run_nak_fp8.py build-macos
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Meson build directory")
    args = parser.parse_args()
    db = json.loads((args.build / "compile_commands.json").read_text())
    entry = next(item for item in db if item["file"].endswith("/nak_nir.c"))
    command = shlex.split(entry["command"])
    # Keep Meson's compiler, architecture, include paths and preprocessor
    # definitions. Discard the flags that would rewrite the driver's object.
    flags = command[:command.index("-MD")]
    source = Path(__file__).resolve().with_name("nak_fp8_offline.c")
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / "nak_fp8_offline"
        subprocess.run([
            *flags, "-O1", str(source), "-Wl,-dead_strip",
            "src/compiler/nir/libnir.a", "src/compiler/libcompiler.a",
            "src/util/libmesa_util.a", "src/util/libmesa_util_simd.a",
            "src/c11/impl/libmesa_util_c11.a", "-lc++", "-lz", "-o", str(exe),
        ], cwd=entry["directory"], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
