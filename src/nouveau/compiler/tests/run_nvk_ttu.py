# SPDX-License-Identifier: MIT
"""Compile a ray query through the macOS NVK and NAK code paths without a GPU."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

src = Path(__file__).resolve().with_name('nvk_ttu_offline.c')
build = Path(sys.argv[1] if len(sys.argv) > 1 else 'build-macos').resolve()
target = 'src/nouveau/vulkan/libvulkan_nouveau.dylib'
entry = next(c for c in json.loads((build / 'compile_commands.json').read_text())
             if c['file'].endswith('/nvk_nir_lower_ray_queries.c'))
cc = shlex.split(entry['command'])
commands = subprocess.check_output(['ninja', '-t', 'commands', target], cwd=build, text=True)
link = shlex.split(commands.splitlines()[-1])
with tempfile.TemporaryDirectory() as tmp:
    exe = str(Path(tmp) / 'test')
    obj = exe + '.o'
    subprocess.run(cc[:cc.index('-MD')] + ['-Isrc/nouveau/vulkan', '-I../src/nouveau/vulkan',
                   '-c', str(src), '-o', obj], cwd=build, check=True)
    subprocess.run([link[0], '-o', exe, obj, '-Wl,-dead_strip'] +
                   link[link.index('src/nouveau/vulkan/libnvk.a'):], cwd=build, check=True)
    subprocess.run([exe], cwd=build, check=True)
