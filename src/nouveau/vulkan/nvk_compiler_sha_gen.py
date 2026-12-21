#!/usr/bin/env python3
"""Generate a deterministic SHA-256 header covering only NVK shader-compiler inputs."""

import argparse
import hashlib
import os
import pathlib
import sys


DIR_EXTS = {
    "src/nouveau/compiler": {".rs", ".c", ".h", ".py"},
    "src/compiler/nir": {".c", ".h", ".py"},
    "src/compiler/spirv": {".c", ".h", ".py"},
}

EXPLICIT_FILES = [
    "src/nouveau/vulkan/nvk_shader.c",
    "src/nouveau/vulkan/nvk_shader.h",
    "src/nouveau/vulkan/nvk_rt_pipeline.c",
    "src/nouveau/vulkan/nvk_descriptor_set_layout.c",
    "src/nouveau/vulkan/nvk_descriptor_set_layout.h",
    "src/nouveau/vulkan/nvk_ttu_nir.h",
    "src/nouveau/vulkan/nvk_ttu_build.h",
    "src/nouveau/vulkan/bvh/nvk_bvh_defines.h",
    "src/nouveau/vulkan/bvh/ttu.comp",
]


def collect_files(src_root: pathlib.Path) -> list[pathlib.Path]:
    found: set[pathlib.Path] = set()

    for rel_dir, exts in DIR_EXTS.items():
        base = src_root / rel_dir
        if not base.is_dir():
            continue
        for root, dirs, files in os.walk(base):
            dirs.sort()
            root_path = pathlib.Path(root)
            for name in files:
                p = root_path / name
                if p.suffix in exts:
                    found.add(p)

    nvk_dir = src_root / "src/nouveau/vulkan"
    if nvk_dir.is_dir():
        for p in nvk_dir.iterdir():
            if p.is_file() and p.name.startswith("nvk_nir_") and p.suffix in {".c", ".h"}:
                found.add(p)

    for rel_file in EXPLICIT_FILES:
        p = src_root / rel_file
        if p.is_file():
            found.add(p)

    return sorted(found, key=lambda p: p.relative_to(src_root).as_posix())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    src_root = pathlib.Path(args.src_root).resolve()
    out_path = pathlib.Path(args.output)

    h = hashlib.sha256()
    for p in collect_files(src_root):
        rel = p.relative_to(src_root).as_posix().encode("utf-8")
        h.update(rel)
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")

    content = f'#define NVK_COMPILER_SHA "{h.hexdigest()}"\n'
    if out_path.is_file() and out_path.read_text(encoding="utf-8") == content:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
