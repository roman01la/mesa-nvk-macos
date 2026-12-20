#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run host-only command recording tests using a configured Meson build."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    commands = json.loads((args.build / "compile_commands.json").read_text())
    entry = next(c for c in commands if Path(c["file"]).name == "nvk_cmd_video.c")
    tokens = iter(entry.get("arguments") or shlex.split(entry["command"]))
    flags = []
    for token in tokens:
        if token in ("-o", "-MF", "-MQ", "-MT"):
            next(tokens)
        elif token not in ("-MD", "-MMD", "-c", entry["file"]):
            flags.append(token)
    source = Path(__file__).resolve().with_name("nvk_video_record_test.c")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "video_record"
        subprocess.run(flags + [
            "-Os", "-fvisibility=hidden", "-ffunction-sections", "-Wl,-dead_strip",
            "-Wno-unused-command-line-argument", "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all", source, "-o", binary,
        ], cwd=entry["directory"], check=True)
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
