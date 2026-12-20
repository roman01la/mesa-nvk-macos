# Copyright © 2026 Antigravity / NVGPU-macOS Contributors
# SPDX-License-Identifier: MIT

nvk_bvh_include_dir = dir_source_root + '/src/nouveau/vulkan/bvh'

nvk_bvh_encode_spv = custom_target(
  'nvk_bvh_encode.spv.h',
  input : 'encode.comp',
  output : 'encode.spv.h',
  command : [
    prog_glslang, '-V',
    '-I' + vk_bvh_include_dir,
    '-I' + nvk_bvh_include_dir,
    '-I' + spirv_include_dir,
    '--target-env', 'spirv1.5',
    '-x', '-o', '@OUTPUT@', '@INPUT@',
  ] + (with_mesa_debug ? ['-g'] : []) + glslang_quiet + vk_glsl_shader_preamble,
  depend_files : [files('nvk_bvh_defines.h')] + vk_bvh_includes,
)
