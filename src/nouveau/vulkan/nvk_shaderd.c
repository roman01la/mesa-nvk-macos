/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Native arm64 multi-threaded NVK shader compiler daemon (nvk-shaderd).
 * Offloads NIR optimization and Rust NAK Blackwell SASS compilation from
 * Rosetta 2 (x86_64) Wine/DXVK/VKD3D-Proton processes over AF_UNIX sockets.
 */
#include "nvk_shader_offload.h"

#include "nvk_cmd_buffer.h"
#include "nvk_compiler_sha.h"
#include "nvk_descriptor_set_layout.h"
#include "nvk_physical_device.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "nir_xfb_info.h"
#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "clb097.h"
#include "util/blob.h"
#include "vk_pipeline.h"

#include <errno.h>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

const struct nak_constant_offset_info nak_const_offsets_base = {
   .sample_info_cb = 0,
   .sample_locations_offset = nvk_root_descriptor_offset(draw.sample_locations),
   .sample_masks_offset = nvk_root_descriptor_offset(draw.sample_masks),
   .printf_cb = 0,
   .printf_buffer_offset = nvk_root_descriptor_offset(printf_buffer_addr),
};

const struct nak_constant_offset_info nak_const_offsets_turing_graphics = {
   .sample_info_cb = NVK_HW_ROOT_TABLE_FIRST_CB +
                     nvk_hw_root_table_index(draw.sample_locations),
   .sample_locations_offset = nvk_hw_root_table_offset(draw.sample_locations),
   .sample_masks_offset = nvk_hw_root_table_offset(draw.sample_masks),
   .printf_cb = NVK_HW_ROOT_TABLE_FIRST_CB +
                nvk_hw_root_table_index(printf_buffer_addr),
   .printf_buffer_offset = nvk_hw_root_table_offset(printf_buffer_addr),
};

static volatile sig_atomic_t g_stop = 0;
static int g_listen_fd = -1;

static void
on_signal(int sig)
{
   (void)sig;
   g_stop = 1;
   if (g_listen_fd >= 0)
      close(g_listen_fd);
   g_listen_fd = -1;
}

/* Cached nak_compiler handles keyed by (sm, max_warps_per_mp). */
struct nak_cache_entry {
   uint8_t sm;
   uint8_t max_warps_per_mp;
   struct nak_compiler *nak;
   struct nak_cache_entry *next;
};

static pthread_mutex_t g_nak_lock = PTHREAD_MUTEX_INITIALIZER;
static struct nak_cache_entry *g_nak_cache = NULL;

static const struct nak_compiler *
get_nak_compiler(const struct nv_device_info *dev)
{
   pthread_mutex_lock(&g_nak_lock);
   for (struct nak_cache_entry *e = g_nak_cache; e; e = e->next) {
      if (e->sm == dev->sm && e->max_warps_per_mp == dev->max_warps_per_mp) {
         const struct nak_compiler *res = e->nak;
         pthread_mutex_unlock(&g_nak_lock);
         return res;
      }
   }

   struct nak_compiler *nak = nak_compiler_create(dev);
   if (nak) {
      struct nak_cache_entry *e = calloc(1, sizeof(*e));
      if (e) {
         e->sm = dev->sm;
         e->max_warps_per_mp = dev->max_warps_per_mp;
         e->nak = nak;
         e->next = g_nak_cache;
         g_nak_cache = e;
      }
   }
   pthread_mutex_unlock(&g_nak_lock);
   return nak;
}

/* Must match nvk_shader.c:nir_opts() exactly. */
static void
nir_opts(nir_shader *nir, void *data)
{
   (void)data;
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);

      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);

      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  .limit = 8,
                  .discard_ok = true,
               });

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static int
send_reply(int fd, uint32_t op, int32_t status, const void *payload, uint32_t len)
{
   struct nvk_sd_hdr hdr = {
      .magic = NVK_SD_MAGIC,
      .op = op,
      .payload_len = len,
      .status = status,
   };
   struct iovec iov[2];
   int iovcnt = 0;
   iov[iovcnt++] = (struct iovec){ .iov_base = &hdr, .iov_len = sizeof(hdr) };
   if (len > 0 && payload)
      iov[iovcnt++] = (struct iovec){ .iov_base = (void *)payload, .iov_len = len };
   return nvk_sd_writev_all(fd, iov, iovcnt);
}

static int
handle_preprocess(int fd, const uint8_t *payload, uint32_t len)
{
   if (len < sizeof(struct nvk_sd_preprocess_req))
      return send_reply(fd, NVK_SD_OP_PREPROCESS, -EINVAL, NULL, 0);

   struct nvk_sd_preprocess_req req;
   memcpy(&req, payload, sizeof(req));
   if (req.nir_len == 0 || sizeof(req) + req.nir_len != len)
      return send_reply(fd, NVK_SD_OP_PREPROCESS, -EINVAL, NULL, 0);

   const struct nak_compiler *nak = get_nak_compiler(&req.dev_info);
   if (!nak)
      return send_reply(fd, NVK_SD_OP_PREPROCESS, -ENODEV, NULL, 0);

   struct blob_reader reader;
   blob_reader_init(&reader, payload + sizeof(req), req.nir_len);
   nir_shader *nir = nir_deserialize(NULL, nak_nir_options(nak), &reader);
   if (!nir)
      return send_reply(fd, NVK_SD_OP_PREPROCESS, -EPROTO, NULL, 0);

   nak_preprocess_nir(nir, nak);

   struct blob out;
   blob_init(&out);
   uint32_t dummy = 0;
   blob_write_uint32(&out, dummy);
   nir_serialize(&out, nir, false);
   ralloc_free(nir);

   if (out.out_of_memory || out.size < 4 || out.size > NVK_SD_MAX_PAYLOAD) {
      blob_finish(&out);
      return send_reply(fd, NVK_SD_OP_PREPROCESS, -ENOMEM, NULL, 0);
   }
   uint32_t out_nir_len = (uint32_t)(out.size - 4);
   memcpy(out.data, &out_nir_len, 4);

   int rc = send_reply(fd, NVK_SD_OP_PREPROCESS, 0, out.data, (uint32_t)out.size);
   blob_finish(&out);
   return rc;
}

static int
handle_opt_varyings(int fd, const uint8_t *payload, uint32_t len)
{
   if (len < sizeof(struct nvk_sd_opt_varyings_req))
      return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -EINVAL, NULL, 0);

   struct nvk_sd_opt_varyings_req req;
   memcpy(&req, payload, sizeof(req));
   if (req.shader_count == 0 || req.shader_count > 16)
      return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -EINVAL, NULL, 0);

   size_t hdr_bytes = sizeof(req) + (size_t)req.shader_count * sizeof(uint32_t);
   if (len < hdr_bytes)
      return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -EINVAL, NULL, 0);

   const uint32_t *lens = (const uint32_t *)(payload + sizeof(req));
   size_t total = hdr_bytes;
   for (uint32_t i = 0; i < req.shader_count; i++) {
      if (lens[i] == 0 || lens[i] > len - total)
         return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -EINVAL, NULL, 0);
      total += lens[i];
   }
   if (total != len)
      return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -EINVAL, NULL, 0);

   const struct nak_compiler *nak = get_nak_compiler(&req.dev_info);
   if (!nak)
      return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -ENODEV, NULL, 0);

   nir_shader *shaders[16] = {0};
   size_t off = hdr_bytes;
   for (uint32_t i = 0; i < req.shader_count; i++) {
      struct blob_reader reader;
      blob_reader_init(&reader, payload + off, lens[i]);
      shaders[i] = nir_deserialize(NULL, nak_nir_options(nak), &reader);
      if (!shaders[i]) {
         for (uint32_t j = 0; j < i; j++)
            ralloc_free(shaders[j]);
         return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -EPROTO, NULL, 0);
      }
      off += lens[i];
   }

   nir_opt_varyings_bulk(shaders, req.shader_count, true, UINT32_MAX, UINT32_MAX,
                         nir_opts, NULL, NULL);

   struct blob out;
   blob_init(&out);
   blob_write_uint32(&out, req.shader_count);
   size_t lens_off = out.size;
   uint32_t out_lens[16] = {0};
   blob_write_bytes(&out, out_lens, req.shader_count * sizeof(uint32_t));

   for (uint32_t i = 0; i < req.shader_count; i++) {
      size_t start = out.size;
      nir_serialize(&out, shaders[i], false);
      out_lens[i] = (uint32_t)(out.size - start);
      ralloc_free(shaders[i]);
   }

   if (out.out_of_memory || out.size > NVK_SD_MAX_PAYLOAD) {
      blob_finish(&out);
      return send_reply(fd, NVK_SD_OP_OPT_VARYINGS, -ENOMEM, NULL, 0);
   }
   memcpy(out.data + lens_off, out_lens, req.shader_count * sizeof(uint32_t));

   int rc = send_reply(fd, NVK_SD_OP_OPT_VARYINGS, 0, out.data, (uint32_t)out.size);
   blob_finish(&out);
   return rc;
}

static pthread_mutex_t g_sh_diag_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_sh_dump_vs80, g_sh_dump_vsgt80, g_sh_dump_cs_bigslm, g_sh_dump_cs_g72, g_sh_dump_fs;

static const char *
sd_diag_shaders_path(void)
{
   static int init = -1;
   static const char *path = NULL;
   if (init < 0) {
      const char *v = getenv("NVK_DIAG_SHADERS");
      path = (v && v[0] != '\0') ? v : NULL;
      init = 1;
   }
   return path;
}

static void
sd_diag_shader_report(const nir_shader *nir, const struct nak_shader_info *info,
                      uint32_t code_size, const char *asm_str)
{
   const char *path = sd_diag_shaders_path();
   if (!path)
      return;
   if (info->slm_size > 0 || info->num_spills_to_mem > 0 ||
       info->num_spills_to_reg > 0 || info->num_gprs >= 64) {
      fprintf(stderr,
              "[sh-diag] stage=%s slm=%u crs=%u spills_mem=%u spills_reg=%u "
              "gpr=%u instrs=%u cycles=%llu max_warps=%u code=%u smem=%u local=%ux%ux%u\n",
              _mesa_shader_stage_to_string(info->stage),
              info->slm_size, info->crs_size,
              info->num_spills_to_mem, info->num_spills_to_reg,
              (unsigned)info->num_gprs, info->num_instrs,
              (unsigned long long)info->num_static_cycles,
              info->max_warps_per_sm, code_size,
              info->stage == MESA_SHADER_COMPUTE ? info->cs.smem_size : 0u,
              info->stage == MESA_SHADER_COMPUTE ? info->cs.local_size[0] : 0u,
              info->stage == MESA_SHADER_COMPUTE ? info->cs.local_size[1] : 0u,
              info->stage == MESA_SHADER_COMPUTE ? info->cs.local_size[2] : 0u);
      fflush(stderr);
   }
   bool want_dump = false;
   pthread_mutex_lock(&g_sh_diag_mtx);
   if (info->stage == MESA_SHADER_VERTEX) {
      if (info->slm_size == 80 && g_sh_dump_vs80 < 3) {
         g_sh_dump_vs80++;
         want_dump = true;
      } else if (info->slm_size > 80 && g_sh_dump_vsgt80 < 2) {
         g_sh_dump_vsgt80++;
         want_dump = true;
      }
   } else if (info->stage == MESA_SHADER_COMPUTE) {
      if (info->slm_size >= 256 && g_sh_dump_cs_bigslm < 2) {
         g_sh_dump_cs_bigslm++;
         want_dump = true;
      } else if (info->slm_size == 0 && info->num_gprs >= 72 && code_size >= 16000 && g_sh_dump_cs_g72 < 3) {
         g_sh_dump_cs_g72++;
         want_dump = true;
      }
   } else if (info->stage == MESA_SHADER_FRAGMENT) {
      if ((info->num_spills_to_mem > 0 || info->slm_size > 0) && g_sh_dump_fs < 2) {
         g_sh_dump_fs++;
         want_dump = true;
      }
   }
   if (want_dump) {
      FILE *fp = fopen(path, "a");
      if (fp) {
         fprintf(fp,
                 "\n================================================================\n"
                 "[sh-dump] src=shaderd stage=%s slm=%u crs=%u spills_mem=%u spills_reg=%u "
                 "gpr=%u instrs=%u cycles=%llu max_warps=%u code=%u smem=%u local=%ux%ux%u\n"
                 "================================================================\n",
                 _mesa_shader_stage_to_string(info->stage),
                 info->slm_size, info->crs_size,
                 info->num_spills_to_mem, info->num_spills_to_reg,
                 (unsigned)info->num_gprs, info->num_instrs,
                 (unsigned long long)info->num_static_cycles,
                 info->max_warps_per_sm, code_size,
                 info->stage == MESA_SHADER_COMPUTE ? info->cs.smem_size : 0u,
                 info->stage == MESA_SHADER_COMPUTE ? info->cs.local_size[0] : 0u,
                 info->stage == MESA_SHADER_COMPUTE ? info->cs.local_size[1] : 0u,
                 info->stage == MESA_SHADER_COMPUTE ? info->cs.local_size[2] : 0u);
         nir_print_shader((nir_shader *)nir, fp);
         fprintf(fp, "\n--- NAK ASM ---\n%s\n", asm_str ? asm_str : "(none)");
         fclose(fp);
      }
   }
   pthread_mutex_unlock(&g_sh_diag_mtx);
}

static int
handle_compile(int fd, const uint8_t *payload, uint32_t len)
{
   if (len < sizeof(struct nvk_sd_compile_req))
      return send_reply(fd, NVK_SD_OP_COMPILE, -EINVAL, NULL, 0);

   struct nvk_sd_compile_req req;
   memcpy(&req, payload, sizeof(req));
   if (req.nir_len == 0 || sizeof(req) + req.nir_len != len)
      return send_reply(fd, NVK_SD_OP_COMPILE, -EINVAL, NULL, 0);

   const struct nak_compiler *nak = get_nak_compiler(&req.dev_info);
   if (!nak)
      return send_reply(fd, NVK_SD_OP_COMPILE, -ENODEV, NULL, 0);

   struct blob_reader reader;
   blob_reader_init(&reader, payload + sizeof(req), req.nir_len);
   nir_shader *nir = nir_deserialize(NULL, nak_nir_options(nak), &reader);
   if (!nir)
      return send_reply(fd, NVK_SD_OP_COMPILE, -EPROTO, NULL, 0);

   bool dump_asm = req.dump_asm != 0;
   if (sd_diag_shaders_path() &&
       (nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_COMPUTE ||
        nir->info.stage == MESA_SHADER_FRAGMENT)) {
      dump_asm = true;
   }
   struct nak_shader_bin *bin = nak_compile_shader(
      nir, dump_asm, nak,
      (nir_variable_mode)req.robust2_modes,
      req.has_fs_key ? &req.fs_key : NULL,
      req.has_task_shader != 0);
   if (!bin) {
      ralloc_free(nir);
      return send_reply(fd, NVK_SD_OP_COMPILE, -EIO, NULL, 0);
   }
   sd_diag_shader_report(nir, &bin->info, bin->code_size, bin->asm_str);

   uint32_t asm_len = (req.dump_asm && bin->asm_str && bin->asm_str[0])
                      ? (uint32_t)(strlen(bin->asm_str) + 1) : 0;
   struct nvk_sd_compile_resp resp;
   memset(&resp, 0, sizeof(resp));
   resp.info = bin->info;
   resp.code_size = bin->code_size;
   resp.constant_data_size = nir->constant_data_size;
   resp.asm_len = asm_len;

   size_t total = sizeof(resp) + resp.code_size + resp.constant_data_size + asm_len;
   if (total > NVK_SD_MAX_PAYLOAD) {
      nak_shader_bin_destroy(bin);
      ralloc_free(nir);
      return send_reply(fd, NVK_SD_OP_COMPILE, -ENOMEM, NULL, 0);
   }

   struct nvk_sd_hdr hdr = {
      .magic = NVK_SD_MAGIC,
      .op = NVK_SD_OP_COMPILE,
      .payload_len = (uint32_t)total,
      .status = 0,
   };

   struct iovec iov[5];
   int iovcnt = 0;
   iov[iovcnt++] = (struct iovec){ .iov_base = &hdr, .iov_len = sizeof(hdr) };
   iov[iovcnt++] = (struct iovec){ .iov_base = &resp, .iov_len = sizeof(resp) };
   if (resp.code_size > 0)
      iov[iovcnt++] = (struct iovec){ .iov_base = (void *)bin->code, .iov_len = resp.code_size };
   if (resp.constant_data_size > 0)
      iov[iovcnt++] = (struct iovec){ .iov_base = (void *)nir->constant_data, .iov_len = resp.constant_data_size };
   if (asm_len > 0)
      iov[iovcnt++] = (struct iovec){ .iov_base = (void *)bin->asm_str, .iov_len = asm_len };
   int rc = nvk_sd_writev_all(fd, iov, iovcnt);

   nak_shader_bin_destroy(bin);
   ralloc_free(nir);
   return rc;
}

/* Needed by nvk_nir_lower_descriptors.c (must match nvk_shader.c exactly). */
nir_address_format
nvk_ubo_addr_format(const struct nvk_physical_device *pdev,
                    const struct vk_pipeline_robustness_state *rs)
{
   if (nvk_use_bindless_cbuf(&pdev->info)) {
      return nir_address_format_vec2_index_32bit_offset;
   } else if (rs->null_uniform_buffer_descriptor) {
      return nir_address_format_64bit_bounded_global;
   } else {
      switch (rs->uniform_buffers) {
      case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
         return nir_address_format_64bit_global_32bit_offset;
      case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
      case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
         return nir_address_format_64bit_bounded_global;
      default:
         UNREACHABLE("Invalid robust buffer access behavior");
      }
   }
}

nir_address_format
nvk_ssbo_addr_format(const struct nvk_physical_device *pdev,
                     const struct vk_pipeline_robustness_state *rs)
{
   if (rs->null_storage_buffer_descriptor) {
      return nir_address_format_64bit_bounded_global;
   } else {
      switch (rs->storage_buffers) {
      case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
         return nir_address_format_64bit_global_32bit_offset;
      case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
      case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
         return nir_address_format_64bit_bounded_global;
      default:
         UNREACHABLE("Invalid robust buffer access behavior");
      }
   }
}

static void
sd_shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   uint32_t comp_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

static bool
sd_is_not_xfb_output(nir_variable *var, void *data)
{
   (void)data;
   if (var->data.mode != nir_var_shader_out)
      return true;
   if (!var->data.explicit_xfb_buffer)
      return true;

   bool is_array_block = var->interface_type != NULL &&
      glsl_type_is_array(var->type) &&
      glsl_without_array(var->type) == var->interface_type;

   if (!is_array_block) {
      return !var->data.explicit_offset;
   } else {
      unsigned aoa_size = glsl_get_aoa_size(var->type);
      const struct glsl_type *itype = var->interface_type;
      unsigned nfields = glsl_get_length(itype);
      for (unsigned b = 0; b < aoa_size; b++) {
         for (unsigned f = 0; f < nfields; f++) {
            if (glsl_get_struct_field_offset(itype, f) >= 0)
               return false;
         }
      }
      return true;
   }
}

static bool
sd_lower_input_attachment_load_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   (void)cb_data;
   nir_deref_instr *deref;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
      if (intrin->intrinsic != nir_intrinsic_image_deref_load)
         return false;
      deref = nir_src_as_deref(intrin->src[0]);
   } else if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      const int texture_src_idx =
         nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      if (texture_src_idx < 0)
         return false;
      deref = nir_src_as_deref(tex->src[texture_src_idx].src);
   } else {
      return false;
   }

   enum glsl_sampler_dim image_dim = glsl_get_sampler_dim(deref->type);
   if (image_dim != GLSL_SAMPLER_DIM_SUBPASS &&
       image_dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
      return false;

   b->cursor = nir_before_instr(instr);

   nir_def *index;
   nir_variable *var;
   unsigned range = 1;
   if (deref->deref_type == nir_deref_type_array) {
      nir_deref_instr *parent = nir_deref_instr_parent(deref);
      var = parent->var;
      index = deref->arr.index.ssa;
      range = glsl_array_size(parent->type);
   } else {
      var = deref->var;
      index = nir_imm_int(b, 0);
   }

   bool is_stencil =
      var->data.index == NIR_VARIABLE_NO_INDEX &&
      glsl_base_type_is_integer(glsl_get_sampler_result_type(var->type));
   bool is_depth =
      var->data.index == NIR_VARIABLE_NO_INDEX &&
      !glsl_base_type_is_integer(glsl_get_sampler_result_type(var->type));

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
      nir_def *new_def;
      nir_def *offset = nir_trim_vector(b, intrin->src[1].ssa, 2);
      nir_def *sample = intrin->src[2].ssa;
      if (is_stencil) {
         new_def = nir_image_deref_stencil_input_attachment_load(
            b, intrin->def.num_components, intrin->def.bit_size,
            intrin->src[0].ssa, offset, sample,
            .image_dim = nir_intrinsic_image_dim(intrin),
            .image_array = nir_intrinsic_image_array(intrin),
            .access = nir_intrinsic_access(intrin),
            .dest_type = nir_intrinsic_dest_type(intrin));
      } else if (is_depth) {
         new_def = nir_image_deref_depth_input_attachment_load(
            b, intrin->def.num_components, intrin->def.bit_size,
            intrin->src[0].ssa, offset, sample,
            .image_dim = nir_intrinsic_image_dim(intrin),
            .image_array = nir_intrinsic_image_array(intrin),
            .access = nir_intrinsic_access(intrin),
            .dest_type = nir_intrinsic_dest_type(intrin));
      } else {
         new_def = nir_image_deref_input_attachment_load(
            b, intrin->def.num_components, intrin->def.bit_size,
            intrin->src[0].ssa, offset, sample, index,
            .image_dim = nir_intrinsic_image_dim(intrin),
            .image_array = nir_intrinsic_image_array(intrin),
            .access = nir_intrinsic_access(intrin),
            .dest_type = nir_intrinsic_dest_type(intrin),
            .base = var->data.index,
            .range = range);
      }
      nir_def_rewrite_uses(&intrin->def, new_def);
      nir_instr_remove(instr);
   } else {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      tex->input_attachment_depth = is_depth;
      tex->input_attachment_stencil = is_stencil;
      tex->input_attachment_index = !is_depth && !is_stencil;
      if (tex->input_attachment_index) {
         tex->texture_index = var->index;
         if (deref->deref_type == nir_deref_type_array) {
            tex->texture_array_size = range;
            nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, index);
         }
      }
   }
   return true;
}

static bool
sd_lower_input_attachment_loads(nir_shader *shader)
{
   return nir_shader_instructions_pass(shader, sd_lower_input_attachment_load_instr,
                                       nir_metadata_control_flow, NULL);
}

static bool
sd_lower_load_intrinsic(nir_builder *b, nir_intrinsic_instr *load, void *data)
{
   const struct nvk_physical_device *pdev = data;

   switch (load->intrinsic) {
   case nir_intrinsic_load_ubo: {
      b->cursor = nir_before_instr(&load->instr);
      nir_def *index = load->src[0].ssa;
      nir_def *offset = load->src[1].ssa;
      const enum gl_access_qualifier access = nir_intrinsic_access(load);
      const uint32_t align_mul = nir_intrinsic_align_mul(load);
      const uint32_t align_offset = nir_intrinsic_align_offset(load);

      nir_def *val;
      if (load->src[0].ssa->num_components == 1) {
         val = nir_ldc_nv(b, load->num_components, load->def.bit_size,
                          index, offset, .access = access,
                          .align_mul = align_mul,
                          .align_offset = align_offset);
      } else if (load->src[0].ssa->num_components == 2) {
         nir_def *handle = nir_pack_64_2x32(b, load->src[0].ssa);
         val = nir_ldcx_nv(b, load->num_components, load->def.bit_size,
                           handle, offset, .access = access,
                           .align_mul = align_mul,
                           .align_offset = align_offset);
      } else {
         UNREACHABLE("Invalid UBO index");
      }
      nir_def_rewrite_uses(&load->def, val);
      return true;
   }

   case nir_intrinsic_load_global_constant_bounded:
      if (pdev->info.sm >= 73)
         return false;
      FALLTHROUGH;
   case nir_intrinsic_load_global_constant_offset: {
      b->cursor = nir_before_instr(&load->instr);
      nir_def *base_addr = load->src[0].ssa;
      nir_def *offset = load->src[1].ssa;
      nir_def *zero = NULL;
      if (load->intrinsic == nir_intrinsic_load_global_constant_bounded) {
         nir_def *bound = load->src[2].ssa;
         unsigned bit_size = load->def.bit_size;
         unsigned byte_size = bit_size / 8;
         zero = nir_imm_zero(b, load->num_components, bit_size);
         unsigned load_size = byte_size * load->num_components;
         nir_def *sat_offset =
            nir_umin(b, offset, nir_imm_int(b, UINT32_MAX - (load_size - 1)));
         nir_def *in_bounds =
            nir_ult(b, nir_iadd_imm(b, sat_offset, load_size - 1), bound);
         nir_push_if(b, in_bounds);
      }
      nir_def *val = nir_load_global_constant(
         b, load->def.num_components, load->def.bit_size,
         nir_iadd(b, base_addr, nir_u2u64(b, offset)),
         .align_mul = nir_intrinsic_align_mul(load),
         .align_offset = nir_intrinsic_align_offset(load));
      if (load->intrinsic == nir_intrinsic_load_global_constant_bounded) {
         nir_pop_if(b, NULL);
         val = nir_if_phi(b, val, zero);
      }
      nir_def_rewrite_uses(&load->def, val);
      return true;
   }

   default:
      return false;
   }
}

static void
sd_lower_nir(const struct nvk_physical_device *pdev, nir_shader *nir,
             VkShaderCreateFlagsEXT shader_flags,
             VkShaderCreateFlagsMESA internal_flags,
             const struct vk_pipeline_robustness_state *rs,
             uint32_t set_layout_count,
             struct vk_descriptor_set_layout * const *set_layouts,
             struct nvk_cbuf_map *cbuf_map_out)
{
   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      NIR_PASS(_, nir, nir_lower_patch_vertices,
               nir->info.tess.tcs_vertices_out, NULL);
   }

   nir_lower_compute_system_values_options csv_options = {
      .has_base_workgroup_id = mesa_shader_stage_is_compute(nir->info.stage),
      .lower_local_invocation_index = mesa_shader_stage_is_compute(nir->info.stage),
      .lower_workgroup_id_to_index = mesa_shader_stage_is_mesh(nir->info.stage),
      .lower_cs_local_id_to_index = mesa_shader_stage_is_mesh(nir->info.stage),
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   struct nvk_cbuf_map *cbuf_map = NULL;
   if (!(pdev->debug_flags & NVK_DEBUG_NO_CBUF)) {
      cbuf_map = cbuf_map_out;
      NIR_PASS(_, nir, nir_opt_large_constants, NULL, 32);
   } else {
      *cbuf_map_out = (struct nvk_cbuf_map) {
         .cbuf_count = 1,
         .cbufs = {
            { .type = NVK_CBUF_TYPE_ROOT_DESC },
         }
      };
   }

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);

   nir_opt_access_options opt_access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &opt_access_options);

   if (pdev->info.cls_eng3d < MAXWELL_A)
      NIR_PASS(_, nir, nak_nir_lower_image_addrs, pdev->nak);

   NIR_PASS(_, nir, nvk_nir_lower_descriptors, pdev, shader_flags, internal_flags, rs,
            set_layout_count, set_layouts, cbuf_map);

   NIR_PASS(_, nir, nir_opt_ray_queries);
   NIR_PASS(_, nir, nir_opt_ray_query_ranges);
   NIR_PASS(_, nir, nvk_nir_lower_ray_queries, pdev->gb205_ttu);

   if (nvk_use_bindless_cbuf(&pdev->info)) {
      if (nir_has_non_uniform_access(nir, nir_lower_non_uniform_ubo_access))
         NIR_PASS(_, nir, nir_opt_non_uniform_access);
   }

   if (pdev->info.cls_eng3d < TURING_A) {
      struct nir_lower_non_uniform_access_options opts = {
         .types = nir_lower_non_uniform_texture_access |
                  nir_lower_non_uniform_texture_query |
                  nir_lower_non_uniform_image_access |
                  nir_lower_non_uniform_image_query,
         .callback = NULL,
      };
      if (nir_has_non_uniform_access(nir, opts.types)) {
         NIR_PASS(_, nir, nir_opt_non_uniform_access);
         NIR_PASS(_, nir, nir_lower_non_uniform_access, &opts);
      }
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            nvk_ssbo_addr_format(pdev, rs));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            nvk_ubo_addr_format(pdev, rs));
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            sd_lower_load_intrinsic, nir_metadata_none, (void *)pdev);

   if (mesa_shader_stage_uses_workgroup(nir->info.stage)) {
      nir_variable_mode var_modes = nir_var_mem_shared;
      if (mesa_shader_stage_is_mesh(nir->info.stage))
         var_modes |= nir_var_mem_task_payload;
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, var_modes,
               sd_shared_var_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, var_modes,
               nir_address_format_32bit_offset);
   }

   nak_lower_nir_before_linking(nir, pdev->nak);
   nir->info.io_lowered = true;
}

static void
sd_lower_nir_late(nir_shader *nir, VkShaderCreateFlagsEXT shader_flags)
{
   if (mesa_shader_stage_uses_workgroup(nir->info.stage)) {
      if (nir->info.stage == MESA_SHADER_TASK)
         NIR_PASS(_, nir, nvk_nir_lower_task_shader);
      else if (nir->info.stage == MESA_SHADER_MESH)
         NIR_PASS(_, nir, nvk_nir_lower_mesh_shader, shader_flags);

      if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
         uint32_t alignment = mesa_shader_stage_is_mesh(nir->info.stage) ? 128 : 16;
         uint32_t chunk_size = mesa_shader_stage_is_mesh(nir->info.stage) ? 4 : 16;
         nir->info.shared_size = align(nir->info.shared_size, alignment);
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory,
                  nir->info.shared_size, chunk_size);
         nir_lower_compute_system_values_options csv_options = {
            .lower_local_invocation_index = mesa_shader_stage_is_compute(nir->info.stage),
         };
         NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
      }
   }
}

static int
handle_compile_spirv_pipeline(int fd, const uint8_t *payload, uint32_t len)
{
   if (len < sizeof(struct nvk_sd_spirv_pipe_req))
      return send_reply(fd, NVK_SD_OP_COMPILE_SPIRV_PIPELINE, -EINVAL, NULL, 0);

   struct nvk_sd_spirv_pipe_req req;
   memcpy(&req, payload, sizeof(req));
   if (req.stage_count == 0 || req.stage_count > NVK_SD_MAX_STAGES ||
       req.set_layout_count > NVK_MAX_SETS ||
       req.caps_len != sizeof(struct spirv_capabilities))
      return send_reply(fd, NVK_SD_OP_COMPILE_SPIRV_PIPELINE, -EINVAL, NULL, 0);

   size_t off = sizeof(req);
   if (req.caps_len > len - off)
      return send_reply(fd, NVK_SD_OP_COMPILE_SPIRV_PIPELINE, -EINVAL, NULL, 0);

   struct spirv_capabilities spirv_caps;
   memcpy(&spirv_caps, payload + off, sizeof(spirv_caps));
   off += req.caps_len;

   const struct nak_compiler *nak = get_nak_compiler(&req.dev_info);
   if (!nak)
      return send_reply(fd, NVK_SD_OP_COMPILE_SPIRV_PIPELINE, -ENODEV, NULL, 0);

   struct nvk_physical_device fake_pdev;
   memset(&fake_pdev, 0, sizeof(fake_pdev));
   fake_pdev.info = req.dev_info;
   fake_pdev.debug_flags = req.debug_flags;
   fake_pdev.gb205_ttu = req.gb205_ttu != 0;
   fake_pdev.nak = (struct nak_compiler *)nak;

   struct nvk_descriptor_set_layout *desc_layouts[NVK_MAX_SETS] = {0};
   struct vk_descriptor_set_layout *vk_layouts[NVK_MAX_SETS] = {0};
   int rc = 0;

   for (uint32_t s = 0; s < req.set_layout_count; s++) {
      if (sizeof(struct nvk_sd_desc_set_wire) > len - off) {
         rc = -EINVAL;
         goto out_cleanup_layouts;
      }
      struct nvk_sd_desc_set_wire ds;
      memcpy(&ds, payload + off, sizeof(ds));
      off += sizeof(ds);
      if (!ds.present)
         continue;
      if (ds.binding_count > 65536 ||
          (size_t)ds.binding_count * sizeof(struct nvk_sd_desc_binding_wire) > len - off) {
         rc = -EINVAL;
         goto out_cleanup_layouts;
      }
      size_t sz = sizeof(struct nvk_descriptor_set_layout) +
                  (size_t)ds.binding_count * sizeof(struct nvk_descriptor_set_binding_layout);
      struct nvk_descriptor_set_layout *dl = calloc(1, sz);
      if (!dl) {
         rc = -ENOMEM;
         goto out_cleanup_layouts;
      }
      dl->vk.dynamic_descriptor_count = ds.dynamic_descriptor_count;
      dl->flags = (VkDescriptorSetLayoutCreateFlagBits)ds.flags;
      dl->non_variable_descriptor_buffer_size = ds.non_variable_descriptor_buffer_size;
      dl->max_buffer_size = ds.max_buffer_size;
      dl->binding_count = ds.binding_count;
      dl->embedded_samplers_addr = ds.embedded_samplers_addr;
      dl->dynamic_ubos[0] = ds.dynamic_ubos[0];
      dl->dynamic_ubos[1] = ds.dynamic_ubos[1];
      for (uint32_t b = 0; b < ds.binding_count; b++) {
         struct nvk_sd_desc_binding_wire bw;
         memcpy(&bw, payload + off, sizeof(bw));
         off += sizeof(bw);
         dl->binding[b].type = (VkDescriptorType)bw.type;
         dl->binding[b].flags = (VkDescriptorBindingFlags)bw.flags;
         dl->binding[b].array_size = bw.array_size;
         dl->binding[b].offset = bw.offset;
         dl->binding[b].stride = bw.stride;
         dl->binding[b].dynamic_buffer_index = bw.dynamic_buffer_index;
         dl->binding[b].immutable_samplers = NULL;
      }
      desc_layouts[s] = dl;
      vk_layouts[s] = &dl->vk;
   }

   struct nvk_sd_spirv_stage_wire st_wire[NVK_SD_MAX_STAGES];
   struct vk_pipeline_robustness_state st_rs[NVK_SD_MAX_STAGES];
   nir_shader *nirs[NVK_SD_MAX_STAGES] = {0};
   struct nvk_cbuf_map cbuf_maps[NVK_SD_MAX_STAGES];
   memset(cbuf_maps, 0, sizeof(cbuf_maps));

   for (uint32_t i = 0; i < req.stage_count; i++) {
      if (sizeof(struct nvk_sd_spirv_stage_wire) > len - off) {
         rc = -EINVAL;
         goto out_cleanup_nirs;
      }
      memcpy(&st_wire[i], payload + off, sizeof(st_wire[i]));
      off += sizeof(st_wire[i]);

      if (st_wire[i].name_len == 0 || st_wire[i].name_len > len - off) {
         rc = -EINVAL;
         goto out_cleanup_nirs;
      }
      const char *entry_name = (const char *)(payload + off);
      if (entry_name[st_wire[i].name_len - 1] != '\0') {
         rc = -EINVAL;
         goto out_cleanup_nirs;
      }
      off += st_wire[i].name_len;

      size_t spec_entries_bytes = (size_t)st_wire[i].spec_entry_count * sizeof(struct nvk_sd_spec_entry_wire);
      if (st_wire[i].spec_entry_count > 65536 || spec_entries_bytes > len - off) {
         rc = -EINVAL;
         goto out_cleanup_nirs;
      }
      const uint8_t *spec_entries_ptr = payload + off;
      off += spec_entries_bytes;

      if (st_wire[i].spec_data_size > len - off) {
         rc = -EINVAL;
         goto out_cleanup_nirs;
      }
      const uint8_t *spec_data_ptr = payload + off;
      off += st_wire[i].spec_data_size;

      if (st_wire[i].spirv_size < 8 || (st_wire[i].spirv_size & 3U) != 0 ||
          st_wire[i].spirv_size > len - off) {
         rc = -EINVAL;
         goto out_cleanup_nirs;
      }
      const uint32_t *spirv_words = (const uint32_t *)(payload + off);
      uint32_t spirv_word_count = st_wire[i].spirv_size / 4;
      off += st_wire[i].spirv_size;

      memset(&st_rs[i], 0, sizeof(st_rs[i]));
      st_rs[i].uniform_buffers = (VkPipelineRobustnessBufferBehaviorEXT)st_wire[i].ubo_behavior;
      st_rs[i].storage_buffers = (VkPipelineRobustnessBufferBehaviorEXT)st_wire[i].ssbo_behavior;
      st_rs[i].images = (VkPipelineRobustnessImageBehaviorEXT)st_wire[i].img_behavior;
      st_rs[i].null_uniform_buffer_descriptor = st_wire[i].null_ubo != 0;
      st_rs[i].null_storage_buffer_descriptor = st_wire[i].null_ssbo != 0;

      struct spirv_to_nir_options spirv_opts = {
         .ssbo_addr_format = nvk_ssbo_addr_format(&fake_pdev, &st_rs[i]),
         .phys_ssbo_addr_format = nir_address_format_64bit_global,
         .ubo_addr_format = nvk_ubo_addr_format(&fake_pdev, &st_rs[i]),
         .shared_addr_format = nir_address_format_32bit_offset,
         .min_ssbo_alignment = req.min_ssbo_alignment,
         .min_ubo_alignment = req.min_ubo_alignment,
         .capabilities = &spirv_caps,
         .sampler_descriptor_size = req.sampler_desc_size,
         .sampler_descriptor_alignment = req.sampler_desc_align,
         .image_descriptor_size = req.image_desc_size,
         .image_descriptor_alignment = req.image_desc_align,
         .buffer_descriptor_size = req.buffer_desc_size,
         .buffer_descriptor_alignment = req.buffer_desc_align,
      };

      struct nir_spirv_specialization *spec = NULL;
      if (st_wire[i].spec_entry_count > 0) {
         spec = vtn_alloc_specialization(st_wire[i].spec_entry_count);
         if (!spec) {
            rc = -ENOMEM;
            goto out_cleanup_nirs;
         }
         for (uint32_t e = 0; e < st_wire[i].spec_entry_count; e++) {
            struct nvk_sd_spec_entry_wire se;
            memcpy(&se, spec_entries_ptr + e * sizeof(se), sizeof(se));
            if (se.offset > st_wire[i].spec_data_size ||
                se.size > st_wire[i].spec_data_size - se.offset ||
                !vtn_add_specialization_entry(spec, e, se.constant_id,
                                              se.size, spec_data_ptr + se.offset, false)) {
               vtn_free_specialization(spec);
               rc = -EINVAL;
               goto out_cleanup_nirs;
            }
         }
      }

      /* Copy SPIR-V to 4-byte aligned buffer if payload offset wasn't aligned */
      uint32_t *aligned_spv = NULL;
      const uint32_t *spv_use = spirv_words;
      if (((uintptr_t)spirv_words & 3U) != 0) {
         aligned_spv = malloc(st_wire[i].spirv_size);
         if (!aligned_spv) {
            vtn_free_specialization(spec);
            rc = -ENOMEM;
            goto out_cleanup_nirs;
         }
         memcpy(aligned_spv, spirv_words, st_wire[i].spirv_size);
         spv_use = aligned_spv;
      }

      uint32_t spirv_ver = spv_use[1];
      nir_shader *nir = spirv_to_nir(spv_use, spirv_word_count, spec,
                                     (mesa_shader_stage)st_wire[i].stage,
                                     entry_name, &spirv_opts, nak_nir_options(nak));
      vtn_free_specialization(spec);
      free(aligned_spv);
      if (!nir) {
         rc = -EPROTO;
         goto out_cleanup_nirs;
      }

      /* Post-spirv_to_nir passes matching vk_spirv_to_nir() exactly */
      nir->info.internal = (st_wire[i].internal_flags & VK_SHADER_CREATE_DRIVER_INTERNAL_BIT_MESA) != 0;
      NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
      NIR_PASS(_, nir, nir_lower_returns);
      NIR_PASS(_, nir, nir_inline_functions);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_deref);
      nir_remove_non_cmat_call_entrypoints(nir);

      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, nir, sd_lower_input_attachment_loads);

      NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
      NIR_PASS(_, nir, nir_split_per_member_structs);

      nir_remove_dead_variables_options dead_vars_opts = {
         .can_remove_var = sd_is_not_xfb_output,
      };
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_shader_in | nir_var_shader_out | nir_var_system_value |
               nir_var_shader_call_data_in | nir_var_ray_hit_attrib,
               &dead_vars_opts);

      nir_gather_clip_cull_distance_sizes_from_vars(nir);
      NIR_PASS(_, nir, nir_merge_clip_cull_distance_vars);

      if (nir->info.stage == MESA_SHADER_VERTEX ||
          nir->info.stage == MESA_SHADER_TESS_EVAL ||
          nir->info.stage == MESA_SHADER_GEOMETRY)
         nir_shader_gather_xfb_info(nir);

      NIR_PASS(_, nir, nir_propagate_invariant, false);

      /* Subgroup size matching vk_set_subgroup_size() */
      if (st_wire[i].req_subgroup_size) {
         nir->info.api_subgroup_size = st_wire[i].req_subgroup_size;
         nir->info.max_subgroup_size = st_wire[i].req_subgroup_size;
         nir->info.min_subgroup_size = st_wire[i].req_subgroup_size;
      } else if (st_wire[i].allow_varying_sg || spirv_ver >= 0x10600) {
         /* Varying subgroup size */
      } else if (req.subgroup_size) {
         nir->info.api_subgroup_size = req.subgroup_size;
         nir->info.max_subgroup_size = req.subgroup_size;
         if (st_wire[i].require_full_sg)
            nir->info.min_subgroup_size = req.subgroup_size;
      }
      if (req.max_subgroup_size) {
         nir->info.max_subgroup_size = MIN2(nir->info.max_subgroup_size, req.max_subgroup_size);
         nir->info.min_subgroup_size = MAX2(nir->info.min_subgroup_size, req.min_subgroup_size);
      }

      /* nvk_preprocess_nir() */
      struct nir_lower_sysvals_to_varyings_options sysvals_opts = {
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      nir_lower_sysvals_to_varyings(nir, &sysvals_opts);
      nak_preprocess_nir(nir, nak);
      if (nir->info.stage == MESA_SHADER_FRAGMENT) {
         nir_input_attachment_options ia_opts = {
            .use_ia_coord_intrin = true,
         };
         NIR_PASS(_, nir, nir_lower_input_attachments, &ia_opts);
      }

      nirs[i] = nir;
   }

   if (off != len) {
      rc = -EINVAL;
      goto out_cleanup_nirs;
   }

   /* Merge tessellation info if both TCS and TES are present */
   nir_shader *tcs_nir = NULL, *tes_nir = NULL;
   for (uint32_t i = 0; i < req.stage_count; i++) {
      if (nirs[i]->info.stage == MESA_SHADER_TESS_CTRL)
         tcs_nir = nirs[i];
      else if (nirs[i]->info.stage == MESA_SHADER_TESS_EVAL)
         tes_nir = nirs[i];
   }
   if (tcs_nir && tes_nir) {
      uint8_t tcs_verts = tcs_nir->info.tess.tcs_vertices_out | tes_nir->info.tess.tcs_vertices_out;
      uint16_t prim_mode = tcs_nir->info.tess._primitive_mode | tes_nir->info.tess._primitive_mode;
      uint8_t spacing = tcs_nir->info.tess.spacing | tes_nir->info.tess.spacing;
      bool ccw = tcs_nir->info.tess.ccw | tes_nir->info.tess.ccw;
      bool point_mode = tcs_nir->info.tess.point_mode | tes_nir->info.tess.point_mode;
      tcs_nir->info.tess.tcs_vertices_out = tes_nir->info.tess.tcs_vertices_out = tcs_verts;
      tcs_nir->info.tess._primitive_mode = tes_nir->info.tess._primitive_mode = prim_mode;
      tcs_nir->info.tess.spacing = tes_nir->info.tess.spacing = spacing;
      tcs_nir->info.tess.ccw = tes_nir->info.tess.ccw = ccw;
      tcs_nir->info.tess.point_mode = tes_nir->info.tess.point_mode = point_mode;
   }

   /* Lower NIR (matching nvk_compile_shaders()) */
   nir_shader *mesh_shader = NULL;
   for (uint32_t i = 0; i < req.stage_count; i++) {
      nir_shader *nir = nirs[i];
      if (nir->info.stage == MESA_SHADER_MESH)
         mesh_shader = nir;
      if (nir->info.stage == MESA_SHADER_FRAGMENT && mesh_shader) {
         nir_foreach_shader_in_variable(var, nir) {
            if (var->data.location == VARYING_SLOT_PRIMITIVE_ID ||
                var->data.location == VARYING_SLOT_VIEWPORT ||
                var->data.location == VARYING_SLOT_LAYER)
               var->data.per_primitive = true;
         }
      }
      sd_lower_nir(&fake_pdev, nir,
                   (VkShaderCreateFlagsEXT)st_wire[i].shader_flags,
                   (VkShaderCreateFlagsMESA)st_wire[i].internal_flags,
                   &st_rs[i], req.set_layout_count, vk_layouts, &cbuf_maps[i]);
      if (nir->xfb_info) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         nir_io_add_intrinsic_xfb_info(nir);
      }
   }

   nir_opt_varyings_bulk(nirs, req.stage_count, true, UINT32_MAX, UINT32_MAX,
                         nir_opts, NULL, NULL);

   struct nak_shader_bin *bins[NVK_SD_MAX_STAGES] = {0};
   struct nvk_sd_pipe_stage_resp resps[NVK_SD_MAX_STAGES];
   size_t total_payload = 0;

   for (uint32_t i = 0; i < req.stage_count; i++) {
      sd_lower_nir_late(nirs[i], (VkShaderCreateFlagsEXT)st_wire[i].shader_flags);

      bool req_dump_asm = (st_wire[i].internal_flags &
                           VK_SHADER_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_MESA) != 0;
      bool dump_asm = req_dump_asm;
      if (sd_diag_shaders_path() &&
          (nirs[i]->info.stage == MESA_SHADER_VERTEX ||
           nirs[i]->info.stage == MESA_SHADER_COMPUTE ||
           nirs[i]->info.stage == MESA_SHADER_FRAGMENT)) {
         dump_asm = true;
      }
      bool has_task_shader = (st_wire[i].shader_flags &
                              VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT) == 0;
      nir_variable_mode robust2_modes = 0;
      if (st_rs[i].uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
         robust2_modes |= nir_var_mem_ubo;
      if (st_rs[i].storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
         robust2_modes |= nir_var_mem_ssbo;
      const struct nak_fs_key *fs_key =
         (nirs[i]->info.stage == MESA_SHADER_FRAGMENT && req.has_fs_key) ? &req.fs_key : NULL;

      bins[i] = nak_compile_shader(nirs[i], dump_asm, nak,
                                   robust2_modes, fs_key, has_task_shader);
      if (!bins[i]) {
         rc = -EIO;
         goto out_cleanup_bins;
      }
      sd_diag_shader_report(nirs[i], &bins[i]->info, bins[i]->code_size, bins[i]->asm_str);

      uint32_t asm_len = (req_dump_asm && bins[i]->asm_str && bins[i]->asm_str[0])
                         ? (uint32_t)(strlen(bins[i]->asm_str) + 1) : 0;
      memset(&resps[i], 0, sizeof(resps[i]));
      resps[i].info = bins[i]->info;
      resps[i].cbuf_map = cbuf_maps[i];
      resps[i].code_size = bins[i]->code_size;
      resps[i].constant_data_size = nirs[i]->constant_data_size;
      resps[i].asm_len = asm_len;
      total_payload += sizeof(resps[i]) + resps[i].code_size +
                       resps[i].constant_data_size + asm_len;
   }

   if (total_payload > NVK_SD_MAX_PAYLOAD) {
      rc = -ENOMEM;
      goto out_cleanup_bins;
   }

   struct nvk_sd_hdr hdr = {
      .magic = NVK_SD_MAGIC,
      .op = NVK_SD_OP_COMPILE_SPIRV_PIPELINE,
      .payload_len = (uint32_t)total_payload,
      .status = 0,
   };
   struct iovec iov[1 + NVK_SD_MAX_STAGES * 4];
   int iovcnt = 0;
   iov[iovcnt++] = (struct iovec){ .iov_base = &hdr, .iov_len = sizeof(hdr) };
   for (uint32_t i = 0; i < req.stage_count; i++) {
      iov[iovcnt++] = (struct iovec){ .iov_base = &resps[i], .iov_len = sizeof(resps[i]) };
      if (resps[i].code_size > 0)
         iov[iovcnt++] = (struct iovec){ .iov_base = (void *)bins[i]->code, .iov_len = resps[i].code_size };
      if (resps[i].constant_data_size > 0)
         iov[iovcnt++] = (struct iovec){ .iov_base = (void *)nirs[i]->constant_data, .iov_len = resps[i].constant_data_size };
      if (resps[i].asm_len > 0)
         iov[iovcnt++] = (struct iovec){ .iov_base = (void *)bins[i]->asm_str, .iov_len = resps[i].asm_len };
   }
   int wrc = nvk_sd_writev_all(fd, iov, iovcnt);

out_cleanup_bins:
   for (uint32_t i = 0; i < req.stage_count; i++) {
      if (bins[i])
         nak_shader_bin_destroy(bins[i]);
   }
out_cleanup_nirs:
   for (uint32_t i = 0; i < req.stage_count; i++) {
      if (nirs[i])
         ralloc_free(nirs[i]);
   }
out_cleanup_layouts:
   for (uint32_t s = 0; s < req.set_layout_count; s++)
      free(desc_layouts[s]);

   if (rc != 0)
      return send_reply(fd, NVK_SD_OP_COMPILE_SPIRV_PIPELINE, rc, NULL, 0);
   return wrc;
}

static void *
client_thread(void *arg)
{
   int fd = (int)(intptr_t)arg;
#ifdef __APPLE__
   /* Keep shader compilation workers on Apple Silicon P-cores. */
   pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
   nvk_sd_tune_sock(fd);

   uint8_t *buf = NULL;
   size_t buf_cap = 0;

   for (;;) {
      struct nvk_sd_hdr hdr;
      if (nvk_sd_read_all(fd, &hdr, sizeof(hdr)) != 0)
         break;
      if (hdr.magic != NVK_SD_MAGIC || hdr.payload_len > NVK_SD_MAX_PAYLOAD)
         break;

      if (hdr.payload_len > buf_cap) {
         uint8_t *nb = realloc(buf, hdr.payload_len);
         if (!nb)
            break;
         buf = nb;
         buf_cap = hdr.payload_len;
      }
      if (hdr.payload_len > 0 && nvk_sd_read_all(fd, buf, hdr.payload_len) != 0)
         break;

      int rc = 0;
      switch (hdr.op) {
      case NVK_SD_OP_PING:
         rc = send_reply(fd, NVK_SD_OP_PING, 0, NVK_COMPILER_SHA, NVK_SD_SHA_LEN);
         break;
      case NVK_SD_OP_PREPROCESS:
         rc = handle_preprocess(fd, buf, hdr.payload_len);
         break;
      case NVK_SD_OP_OPT_VARYINGS:
         rc = handle_opt_varyings(fd, buf, hdr.payload_len);
         break;
      case NVK_SD_OP_COMPILE:
         rc = handle_compile(fd, buf, hdr.payload_len);
         break;
      case NVK_SD_OP_COMPILE_SPIRV_PIPELINE:
         rc = handle_compile_spirv_pipeline(fd, buf, hdr.payload_len);
         break;
      default:
         rc = send_reply(fd, hdr.op, -ENOSYS, NULL, 0);
         break;
      }
      if (rc != 0)
         break;
   }

   free(buf);
   close(fd);
   return NULL;
}

int
main(int argc, char **argv)
{
   const char *sock_path = NULL;
   if (argc > 1 && argv[1] && argv[1][0] != '\0')
      sock_path = argv[1];
   else
      sock_path = getenv("NVK_SHADERD_SOCK");
   if (!sock_path || sock_path[0] == '\0')
      sock_path = NVK_SD_DEFAULT_SOCK;

   signal(SIGPIPE, SIG_IGN);
#ifdef __APPLE__
   /* Keep accept/dispatch thread on Apple Silicon P-cores. */
   pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
   struct sigaction sa;
   memset(&sa, 0, sizeof(sa));
   sa.sa_handler = on_signal;
   sigaction(SIGINT, &sa, NULL);
   sigaction(SIGTERM, &sa, NULL);

   /* Must initialize GLSL types once before spawning worker threads. */
   glsl_type_singleton_init_or_ref();

   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   if (strlen(sock_path) >= sizeof(addr.sun_path)) {
      fprintf(stderr, "[nvk-shaderd] socket path too long: %s\n", sock_path);
      return 1;
   }
   addr.sun_family = AF_UNIX;
   strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);

   unlink(sock_path);
   int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
   if (lfd < 0) {
      perror("[nvk-shaderd] socket");
      return 1;
   }
   if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
      perror("[nvk-shaderd] bind");
      close(lfd);
      return 1;
   }
   chmod(sock_path, 0600);
   if (listen(lfd, 64) != 0) {
      perror("[nvk-shaderd] listen");
      close(lfd);
      unlink(sock_path);
      return 1;
   }
   g_listen_fd = lfd;

   fprintf(stderr, "[nvk-shaderd] READY on %s (pid=%d, sha=%.16s)\n",
           sock_path, (int)getpid(), NVK_COMPILER_SHA);
   fflush(stderr);

   pthread_attr_t attr;
   pthread_attr_init(&attr);
   pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
#ifdef __APPLE__
   pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
#endif
   /* macOS default secondary thread stack is 512 KB; deep NIR/NAK needs 8 MB. */
   pthread_attr_setstacksize(&attr, 8 * 1024 * 1024);

   while (!g_stop) {
      int cfd = accept(lfd, NULL, NULL);
      if (cfd < 0) {
         if (errno == EINTR && !g_stop)
            continue;
         break;
      }
      pthread_t tid;
      if (pthread_create(&tid, &attr, client_thread, (void *)(intptr_t)cfd) != 0) {
         close(cfd);
      }
   }

   pthread_attr_destroy(&attr);
   if (g_listen_fd >= 0)
      close(g_listen_fd);
   unlink(sock_path);
   fprintf(stderr, "[nvk-shaderd] Exited cleanly.\n");
   return 0;
}
