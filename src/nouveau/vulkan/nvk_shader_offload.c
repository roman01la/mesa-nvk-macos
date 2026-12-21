/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Rosetta 2 (x86_64) client that offloads NVK NIR optimization and Rust NAK
 * compilation to the native arm64 nvk-shaderd daemon over persistent per-thread
 * AF_UNIX sockets, with transparent in-process fallback.
 */
#include "nvk_shader_offload.h"

#if defined(__APPLE__) && defined(__x86_64__)

#include "nvk_compiler_sha.h"
#include "nvk_descriptor_set_layout.h"
#include "nvk_device.h"
#include "nvk_instance.h"
#include "nvk_physical_device.h"
#include "nvk_sampler.h"
#include "compiler/spirv/spirv_info.h"
#include "nir_serialize.h"
#include "util/blob.h"
#include "vk_nir.h"
#include "vk_pipeline.h"
#include "vk_shader_module.h"
#include "vk_ycbcr_conversion.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static pthread_once_t g_key_once = PTHREAD_ONCE_INIT;
static pthread_key_t  g_fd_key;
static __thread int   tls_fd = -1;
static __thread uint64_t tls_retry_after_ns = 0;

static _Atomic uint64_t g_stat_spirv_pipe = 0;
static _Atomic uint64_t g_stat_spirv_stages = 0;
static _Atomic uint64_t g_stat_preproc = 0;
static _Atomic uint64_t g_stat_varyings = 0;
static _Atomic uint64_t g_stat_compile = 0;
static _Atomic uint64_t g_stat_fallback = 0;
static _Atomic uint64_t g_stat_total_us = 0;
static int g_stats_enabled = -1;
static int g_offload_disabled = -1;

static inline uint64_t
now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void
close_tls_fd(void *p)
{
   int fd = (int)(intptr_t)p;
   if (fd >= 0)
      close(fd);
}

static void
stats_atexit(void)
{
   if (g_stats_enabled == 1) {
      fprintf(stderr,
              "[nvk-shader-offload] spirv_pipe=%llu (%llu stages) preprocess=%llu "
              "opt_varyings=%llu compile=%llu fallback=%llu total_ms=%.2f\n",
              (unsigned long long)atomic_load(&g_stat_spirv_pipe),
              (unsigned long long)atomic_load(&g_stat_spirv_stages),
              (unsigned long long)atomic_load(&g_stat_preproc),
              (unsigned long long)atomic_load(&g_stat_varyings),
              (unsigned long long)atomic_load(&g_stat_compile),
              (unsigned long long)atomic_load(&g_stat_fallback),
              atomic_load(&g_stat_total_us) / 1000.0);
      fflush(stderr);
   }
}

static void
init_keys(void)
{
   pthread_key_create(&g_fd_key, close_tls_fd);
   const char *d = getenv("NVK_NO_SHADER_OFFLOAD");
   g_offload_disabled = (d && d[0] == '1') ? 1 : 0;
   const char *s = getenv("NVK_SHADER_OFFLOAD_STATS");
   g_stats_enabled = (s && s[0] == '1') ? 1 : 0;
   if (g_stats_enabled)
      atexit(stats_atexit);
}

static int
get_conn(void)
{
   pthread_once(&g_key_once, init_keys);
   if (g_offload_disabled)
      return -1;
   if (tls_fd >= 0)
      return tls_fd;

   uint64_t t = now_ns();
   if (t < tls_retry_after_ns)
      return -1;

   const char *path = getenv("NVK_SHADERD_SOCK");
   if (!path || path[0] == '\0')
      path = NVK_SD_DEFAULT_SOCK;

   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   if (strlen(path) >= sizeof(addr.sun_path)) {
      tls_retry_after_ns = t + 2000000000ULL;
      return -1;
   }
   addr.sun_family = AF_UNIX;
   strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);

   int fd = socket(AF_UNIX, SOCK_STREAM, 0);
   if (fd < 0) {
      tls_retry_after_ns = t + 2000000000ULL;
      return -1;
   }
   nvk_sd_tune_sock(fd);

   if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
      close(fd);
      tls_retry_after_ns = t + 2000000000ULL;
      return -1;
   }

   /* Verify matching NVK_COMPILER_SHA before trusting this daemon. */
   struct nvk_sd_hdr ping = {
      .magic = NVK_SD_MAGIC,
      .op = NVK_SD_OP_PING,
      .payload_len = 0,
      .status = 0,
   };
   struct nvk_sd_hdr pong;
   char remote_sha[NVK_SD_SHA_LEN];
   if (nvk_sd_write_all(fd, &ping, sizeof(ping)) != 0 ||
       nvk_sd_read_all(fd, &pong, sizeof(pong)) != 0 ||
       pong.magic != NVK_SD_MAGIC || pong.op != NVK_SD_OP_PING ||
       pong.status != 0 || pong.payload_len != NVK_SD_SHA_LEN ||
       nvk_sd_read_all(fd, remote_sha, NVK_SD_SHA_LEN) != 0 ||
       memcmp(remote_sha, NVK_COMPILER_SHA, NVK_SD_SHA_LEN) != 0) {
      close(fd);
      tls_retry_after_ns = t + 2000000000ULL;
      return -1;
   }

   tls_fd = fd;
   pthread_setspecific(g_fd_key, (void *)(intptr_t)fd);
   return fd;
}

static void
drop_conn(void)
{
   if (tls_fd >= 0) {
      close(tls_fd);
      tls_fd = -1;
      pthread_setspecific(g_fd_key, (void *)(intptr_t)-1);
   }
   tls_retry_after_ns = now_ns() + 2000000000ULL;
}

bool
nvk_shader_offload_preprocess(const struct nv_device_info *dev_info,
                              nir_shader *nir)
{
   int fd = get_conn();
   if (fd < 0) {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }

   uint64_t t0 = g_stats_enabled ? now_ns() : 0;
   struct blob b;
   blob_init(&b);
   struct nvk_sd_preprocess_req req;
   memset(&req, 0, sizeof(req));
   req.dev_info = *dev_info;
   blob_write_bytes(&b, &req, sizeof(req));
   size_t nir_start = b.size;
   nir_serialize(&b, nir, false);
   uint32_t nir_len = (uint32_t)(b.size - nir_start);
   if (b.out_of_memory || b.size > NVK_SD_MAX_PAYLOAD) {
      blob_finish(&b);
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }
   memcpy(b.data + offsetof(struct nvk_sd_preprocess_req, nir_len), &nir_len, 4);

   struct nvk_sd_hdr hdr = {
      .magic = NVK_SD_MAGIC,
      .op = NVK_SD_OP_PREPROCESS,
      .payload_len = (uint32_t)b.size,
      .status = 0,
   };
   struct nvk_sd_hdr resp;
   uint8_t *rbuf = NULL;
   bool ok = false;

   struct iovec iov[2] = {
      { .iov_base = &hdr, .iov_len = sizeof(hdr) },
      { .iov_base = b.data, .iov_len = b.size },
   };
   if (nvk_sd_writev_all(fd, iov, 2) == 0 &&
       nvk_sd_read_all(fd, &resp, sizeof(resp)) == 0 &&
       resp.magic == NVK_SD_MAGIC && resp.op == NVK_SD_OP_PREPROCESS &&
       resp.payload_len <= NVK_SD_MAX_PAYLOAD) {
      if (resp.payload_len > 0) {
         rbuf = malloc(resp.payload_len);
         if (rbuf && nvk_sd_read_all(fd, rbuf, resp.payload_len) == 0 &&
             resp.status == 0 && resp.payload_len > 4) {
            uint32_t out_len = 0;
            memcpy(&out_len, rbuf, 4);
            if (out_len > 0 && 4U + out_len == resp.payload_len) {
               const struct nir_shader_compiler_options *opts = nir->options;
               struct blob_reader reader;
               blob_reader_init(&reader, rbuf + 4, out_len);
               void *ctx = ralloc_context(NULL);
               nir_shader *out_nir = nir_deserialize(ctx, opts, &reader);
               if (out_nir) {
                  nir_shader_replace(nir, out_nir);
                  ok = true;
               }
               ralloc_free(ctx);
            }
         }
      }
   } else {
      drop_conn();
   }

   free(rbuf);
   blob_finish(&b);
   if (ok) {
      atomic_fetch_add_explicit(&g_stat_preproc, 1, memory_order_relaxed);
      if (g_stats_enabled)
         atomic_fetch_add_explicit(&g_stat_total_us, (now_ns() - t0) / 1000ULL, memory_order_relaxed);
   } else {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
   }
   return ok;
}

bool
nvk_shader_offload_opt_varyings(const struct nv_device_info *dev_info,
                                nir_shader **shaders,
                                uint32_t shader_count)
{
   if (shader_count == 0 || shader_count > 16)
      return false;

   int fd = get_conn();
   if (fd < 0) {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }

   uint64_t t0 = g_stats_enabled ? now_ns() : 0;
   struct blob b;
   blob_init(&b);
   struct nvk_sd_opt_varyings_req req;
   memset(&req, 0, sizeof(req));
   req.dev_info = *dev_info;
   req.shader_count = shader_count;
   blob_write_bytes(&b, &req, sizeof(req));
   size_t lens_off = b.size;
   uint32_t lens[16] = {0};
   blob_write_bytes(&b, lens, shader_count * sizeof(uint32_t));
   for (uint32_t i = 0; i < shader_count; i++) {
      size_t start = b.size;
      nir_serialize(&b, shaders[i], false);
      lens[i] = (uint32_t)(b.size - start);
   }
   if (b.out_of_memory || b.size > NVK_SD_MAX_PAYLOAD) {
      blob_finish(&b);
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }
   memcpy(b.data + lens_off, lens, shader_count * sizeof(uint32_t));

   struct nvk_sd_hdr hdr = {
      .magic = NVK_SD_MAGIC,
      .op = NVK_SD_OP_OPT_VARYINGS,
      .payload_len = (uint32_t)b.size,
      .status = 0,
   };
   struct nvk_sd_hdr resp;
   uint8_t *rbuf = NULL;
   bool ok = false;

   struct iovec iov[2] = {
      { .iov_base = &hdr, .iov_len = sizeof(hdr) },
      { .iov_base = b.data, .iov_len = b.size },
   };
   if (nvk_sd_writev_all(fd, iov, 2) == 0 &&
       nvk_sd_read_all(fd, &resp, sizeof(resp)) == 0 &&
       resp.magic == NVK_SD_MAGIC && resp.op == NVK_SD_OP_OPT_VARYINGS &&
       resp.payload_len <= NVK_SD_MAX_PAYLOAD) {
      if (resp.payload_len > 0) {
         rbuf = malloc(resp.payload_len);
         if (rbuf && nvk_sd_read_all(fd, rbuf, resp.payload_len) == 0 &&
             resp.status == 0 &&
             resp.payload_len >= 4U + shader_count * 4U) {
            uint32_t rc_cnt = 0;
            memcpy(&rc_cnt, rbuf, 4);
            const uint32_t *out_lens = (const uint32_t *)(rbuf + 4);
            size_t off = 4U + (size_t)shader_count * 4U;
            bool valid = (rc_cnt == shader_count);
            for (uint32_t i = 0; valid && i < shader_count; i++) {
               if (out_lens[i] == 0 || out_lens[i] > resp.payload_len - off)
                  valid = false;
               else
                  off += out_lens[i];
            }
            if (valid && off == resp.payload_len) {
               void *ctx = ralloc_context(NULL);
               nir_shader *out_nirs[16] = {0};
               off = 4U + (size_t)shader_count * 4U;
               bool all_ok = true;
               for (uint32_t i = 0; i < shader_count; i++) {
                  struct blob_reader reader;
                  blob_reader_init(&reader, rbuf + off, out_lens[i]);
                  out_nirs[i] = nir_deserialize(ctx, shaders[i]->options, &reader);
                  if (!out_nirs[i]) {
                     all_ok = false;
                     break;
                  }
                  off += out_lens[i];
               }
               if (all_ok) {
                  for (uint32_t i = 0; i < shader_count; i++)
                     nir_shader_replace(shaders[i], out_nirs[i]);
                  ok = true;
               }
               ralloc_free(ctx);
            }
         }
      }
   } else {
      drop_conn();
   }

   free(rbuf);
   blob_finish(&b);
   if (ok) {
      atomic_fetch_add_explicit(&g_stat_varyings, 1, memory_order_relaxed);
      if (g_stats_enabled)
         atomic_fetch_add_explicit(&g_stat_total_us, (now_ns() - t0) / 1000ULL, memory_order_relaxed);
   } else {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
   }
   return ok;
}

bool
nvk_shader_offload_compile(const struct nv_device_info *dev_info,
                           nir_shader *nir, bool dump_asm,
                           nir_variable_mode robust2_modes,
                           const struct nak_fs_key *fs_key,
                           bool has_task_shader,
                           struct nak_shader_info *out_info,
                           void **out_code, uint32_t *out_code_size,
                           void **out_const_data, uint32_t *out_const_size,
                           char **out_asm_str)
{
   *out_code = NULL;
   *out_code_size = 0;
   *out_const_data = NULL;
   *out_const_size = 0;
   *out_asm_str = NULL;

   int fd = get_conn();
   if (fd < 0) {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }

   uint64_t t0 = g_stats_enabled ? now_ns() : 0;
   struct blob b;
   blob_init(&b);
   struct nvk_sd_compile_req req;
   memset(&req, 0, sizeof(req));
   req.dev_info = *dev_info;
   req.robust2_modes = (uint32_t)robust2_modes;
   if (fs_key) {
      req.fs_key = *fs_key;
      req.has_fs_key = 1;
   }
   req.has_task_shader = has_task_shader ? 1 : 0;
   req.dump_asm = dump_asm ? 1 : 0;
   blob_write_bytes(&b, &req, sizeof(req));
   size_t nir_start = b.size;
   nir_serialize(&b, nir, false);
   uint32_t nir_len = (uint32_t)(b.size - nir_start);
   if (b.out_of_memory || b.size > NVK_SD_MAX_PAYLOAD) {
      blob_finish(&b);
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }
   memcpy(b.data + offsetof(struct nvk_sd_compile_req, nir_len), &nir_len, 4);

   struct nvk_sd_hdr hdr = {
      .magic = NVK_SD_MAGIC,
      .op = NVK_SD_OP_COMPILE,
      .payload_len = (uint32_t)b.size,
      .status = 0,
   };
   struct nvk_sd_hdr resp_hdr;
   uint8_t *rbuf = NULL;
   bool ok = false;

   struct iovec iov[2] = {
      { .iov_base = &hdr, .iov_len = sizeof(hdr) },
      { .iov_base = b.data, .iov_len = b.size },
   };
   if (nvk_sd_writev_all(fd, iov, 2) == 0 &&
       nvk_sd_read_all(fd, &resp_hdr, sizeof(resp_hdr)) == 0 &&
       resp_hdr.magic == NVK_SD_MAGIC && resp_hdr.op == NVK_SD_OP_COMPILE &&
       resp_hdr.payload_len <= NVK_SD_MAX_PAYLOAD) {
      if (resp_hdr.payload_len > 0) {
         rbuf = malloc(resp_hdr.payload_len);
         if (rbuf && nvk_sd_read_all(fd, rbuf, resp_hdr.payload_len) == 0 &&
             resp_hdr.status == 0 &&
             resp_hdr.payload_len >= sizeof(struct nvk_sd_compile_resp)) {
            struct nvk_sd_compile_resp resp;
            memcpy(&resp, rbuf, sizeof(resp));
            size_t expected = sizeof(resp) + (size_t)resp.code_size +
                              (size_t)resp.constant_data_size + (size_t)resp.asm_len;
            if (expected == resp_hdr.payload_len && resp.code_size > 0) {
               const uint8_t *p = rbuf + sizeof(resp);
               void *code = malloc(resp.code_size);
               void *cdata = resp.constant_data_size ? malloc(resp.constant_data_size) : NULL;
               char *astr = resp.asm_len ? malloc(resp.asm_len) : NULL;
               if (code &&
                   (!resp.constant_data_size || cdata) &&
                   (!resp.asm_len || astr)) {
                  memcpy(code, p, resp.code_size);
                  p += resp.code_size;
                  if (resp.constant_data_size) {
                     memcpy(cdata, p, resp.constant_data_size);
                     p += resp.constant_data_size;
                  }
                  if (resp.asm_len) {
                     memcpy(astr, p, resp.asm_len);
                     astr[resp.asm_len - 1] = '\0';
                  }
                  *out_info = resp.info;
                  *out_code = code;
                  *out_code_size = resp.code_size;
                  *out_const_data = cdata;
                  *out_const_size = resp.constant_data_size;
                  *out_asm_str = astr;
                  ok = true;
               } else {
                  free(code);
                  free(cdata);
                  free(astr);
               }
            }
         }
      }
   } else {
      drop_conn();
   }

   free(rbuf);
   blob_finish(&b);
   if (ok) {
      atomic_fetch_add_explicit(&g_stat_compile, 1, memory_order_relaxed);
      if (g_stats_enabled)
         atomic_fetch_add_explicit(&g_stat_total_us, (now_ns() - t0) / 1000ULL, memory_order_relaxed);
   } else {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
   }
   return ok;
}

bool
nvk_shader_offload_compile_spirv_pipeline(
   struct nvk_device *dev,
   uint32_t stage_count,
   const mesa_shader_stage *stages,
   const VkShaderCreateFlagsEXT *shader_flags,
   const VkShaderCreateFlagsMESA *internal_flags,
   const VkPipelineShaderStageCreateInfo * const *stage_infos,
   const struct vk_pipeline_robustness_state *robustness,
   uint32_t set_layout_count,
   struct vk_descriptor_set_layout * const *set_layouts,
   const struct nak_fs_key *fs_key,
   struct nvk_sd_compiled_stage *out_stages)
{
   memset(out_stages, 0, stage_count * sizeof(*out_stages));
   if (stage_count == 0 || stage_count > NVK_SD_MAX_STAGES ||
       set_layout_count > NVK_MAX_SETS)
      return false;

   /* Fall back if NIR dump is requested (daemon doesn't return NIR text). */
   for (uint32_t i = 0; i < stage_count; i++) {
      if (internal_flags[i] & VK_SHADER_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_MESA)
         return false;
   }

   /* Fall back if any immutable sampler has YCbCr conversion. */
   for (uint32_t s = 0; s < set_layout_count; s++) {
      if (set_layouts[s] == NULL)
         continue;
      const struct nvk_descriptor_set_layout *dl =
         vk_to_nvk_descriptor_set_layout(set_layouts[s]);
      for (uint32_t b = 0; b < dl->binding_count; b++) {
         if (dl->binding[b].immutable_samplers == NULL)
            continue;
         for (uint32_t a = 0; a < dl->binding[b].array_size; a++) {
            const struct nvk_sampler *samp = dl->binding[b].immutable_samplers[a];
            if (samp && samp->vk.ycbcr_conversion != NULL)
               return false;
         }
      }
   }

   int fd = get_conn();
   if (fd < 0) {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }

   uint64_t t0 = g_stats_enabled ? now_ns() : 0;
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const struct nvk_instance *instance = nvk_physical_device_instance(pdev);
   const struct vk_properties *props = &pdev->vk.properties;
   const struct spirv_capabilities spirv_caps =
      vk_physical_device_get_spirv_capabilities(&pdev->vk);

   struct blob b;
   blob_init(&b);

   struct nvk_sd_spirv_pipe_req req;
   memset(&req, 0, sizeof(req));
   req.dev_info = pdev->info;
   req.debug_flags = (uint32_t)pdev->debug_flags;
   req.min_ssbo_alignment = nvk_min_ssbo_alignment(instance);
   req.min_ubo_alignment = nvk_min_cbuf_alignment(&pdev->info);
   req.subgroup_size = props->subgroupSize;
   req.min_subgroup_size = props->minSubgroupSize;
   req.max_subgroup_size = props->maxSubgroupSize;
   req.sampler_desc_size = props->samplerDescriptorSize;
   req.sampler_desc_align = props->samplerDescriptorAlignment;
   req.image_desc_size = props->imageDescriptorSize;
   req.image_desc_align = props->imageDescriptorAlignment;
   req.buffer_desc_size = props->bufferDescriptorSize;
   req.buffer_desc_align = props->bufferDescriptorAlignment;
   if (fs_key) {
      req.fs_key = *fs_key;
      req.has_fs_key = 1;
   }
   req.gb205_ttu = pdev->gb205_ttu ? 1 : 0;
   req.stage_count = (uint8_t)stage_count;
   req.set_layout_count = (uint8_t)set_layout_count;
   req.caps_len = (uint32_t)sizeof(spirv_caps);

   blob_write_bytes(&b, &req, sizeof(req));
   blob_write_bytes(&b, &spirv_caps, sizeof(spirv_caps));

   for (uint32_t s = 0; s < set_layout_count; s++) {
      struct nvk_sd_desc_set_wire ds;
      memset(&ds, 0, sizeof(ds));
      if (set_layouts[s] != NULL) {
         const struct nvk_descriptor_set_layout *dl =
            vk_to_nvk_descriptor_set_layout(set_layouts[s]);
         ds.present = 1;
         ds.flags = (uint32_t)dl->flags;
         ds.non_variable_descriptor_buffer_size = dl->non_variable_descriptor_buffer_size;
         ds.max_buffer_size = dl->max_buffer_size;
         ds.dynamic_descriptor_count = dl->vk.dynamic_descriptor_count;
         ds.binding_count = dl->binding_count;
         ds.dynamic_ubos[0] = dl->dynamic_ubos[0];
         ds.dynamic_ubos[1] = dl->dynamic_ubos[1];
         ds.embedded_samplers_addr = dl->embedded_samplers_addr;
         blob_write_bytes(&b, &ds, sizeof(ds));
         for (uint32_t bi = 0; bi < dl->binding_count; bi++) {
            struct nvk_sd_desc_binding_wire bw;
            memset(&bw, 0, sizeof(bw));
            bw.type = (uint32_t)dl->binding[bi].type;
            bw.flags = (uint32_t)dl->binding[bi].flags;
            bw.array_size = dl->binding[bi].array_size;
            bw.offset = dl->binding[bi].offset;
            bw.stride = dl->binding[bi].stride;
            bw.dynamic_buffer_index = dl->binding[bi].dynamic_buffer_index;
            blob_write_bytes(&b, &bw, sizeof(bw));
         }
      } else {
         blob_write_bytes(&b, &ds, sizeof(ds));
      }
   }

   for (uint32_t i = 0; i < stage_count; i++) {
      const VkPipelineShaderStageCreateInfo *si = stage_infos[i];
      VK_FROM_HANDLE(vk_shader_module, module, si->module);
      const uint32_t *spirv_data = NULL;
      uint32_t spirv_size = 0;
      if (module != NULL) {
         spirv_data = (const uint32_t *)module->data;
         spirv_size = (uint32_t)module->size;
      } else {
         const VkShaderModuleCreateInfo *minfo =
            vk_find_struct_const(si->pNext, SHADER_MODULE_CREATE_INFO);
         if (minfo == NULL) {
            blob_finish(&b);
            return false;
         }
         spirv_data = minfo->pCode;
         spirv_size = (uint32_t)minfo->codeSize;
      }
      if (!spirv_data || spirv_size < 8 || (spirv_size & 3U) != 0 ||
          spirv_data[0] != 0x07230203U) {
         blob_finish(&b);
         return false;
      }

      const char *entry_name = si->pName ? si->pName : "main";
      uint32_t name_len = (uint32_t)strlen(entry_name) + 1;

      const VkSpecializationInfo *spec = si->pSpecializationInfo;
      uint32_t spec_entry_count = spec ? spec->mapEntryCount : 0;
      uint32_t spec_data_size = (spec && spec_entry_count > 0) ? (uint32_t)spec->dataSize : 0;

      const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *rss =
         vk_find_struct_const(si->pNext,
                              PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);

      struct nvk_sd_spirv_stage_wire sw;
      memset(&sw, 0, sizeof(sw));
      sw.stage = (uint32_t)stages[i];
      sw.shader_flags = (uint32_t)shader_flags[i];
      sw.internal_flags = (uint64_t)internal_flags[i];
      sw.ubo_behavior = (uint32_t)robustness[i].uniform_buffers;
      sw.ssbo_behavior = (uint32_t)robustness[i].storage_buffers;
      sw.img_behavior = (uint32_t)robustness[i].images;
      sw.req_subgroup_size = rss ? rss->requiredSubgroupSize : 0;
      sw.null_ubo = robustness[i].null_uniform_buffer_descriptor ? 1 : 0;
      sw.null_ssbo = robustness[i].null_storage_buffer_descriptor ? 1 : 0;
      sw.allow_varying_sg = (si->flags & VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) ? 1 : 0;
      sw.require_full_sg = (si->flags & VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) ? 1 : 0;
      sw.name_len = name_len;
      sw.spec_entry_count = spec_entry_count;
      sw.spec_data_size = spec_data_size;
      sw.spirv_size = spirv_size;

      blob_write_bytes(&b, &sw, sizeof(sw));
      blob_write_bytes(&b, entry_name, name_len);
      for (uint32_t e = 0; e < spec_entry_count; e++) {
         struct nvk_sd_spec_entry_wire se = {
            .constant_id = spec->pMapEntries[e].constantID,
            .offset = spec->pMapEntries[e].offset,
            .size = (uint32_t)spec->pMapEntries[e].size,
         };
         blob_write_bytes(&b, &se, sizeof(se));
      }
      if (spec_data_size > 0)
         blob_write_bytes(&b, spec->pData, spec_data_size);
      blob_write_bytes(&b, spirv_data, spirv_size);
   }

   if (b.out_of_memory || b.size > NVK_SD_MAX_PAYLOAD) {
      blob_finish(&b);
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
      return false;
   }

   struct nvk_sd_hdr hdr = {
      .magic = NVK_SD_MAGIC,
      .op = NVK_SD_OP_COMPILE_SPIRV_PIPELINE,
      .payload_len = (uint32_t)b.size,
      .status = 0,
   };
   struct nvk_sd_hdr resp_hdr;
   uint8_t *rbuf = NULL;
   bool ok = false;

   struct iovec iov[2] = {
      { .iov_base = &hdr, .iov_len = sizeof(hdr) },
      { .iov_base = b.data, .iov_len = b.size },
   };
   if (nvk_sd_writev_all(fd, iov, 2) == 0 &&
       nvk_sd_read_all(fd, &resp_hdr, sizeof(resp_hdr)) == 0 &&
       resp_hdr.magic == NVK_SD_MAGIC &&
       resp_hdr.op == NVK_SD_OP_COMPILE_SPIRV_PIPELINE &&
       resp_hdr.payload_len <= NVK_SD_MAX_PAYLOAD) {
      if (resp_hdr.payload_len > 0) {
         rbuf = malloc(resp_hdr.payload_len);
         if (rbuf && nvk_sd_read_all(fd, rbuf, resp_hdr.payload_len) == 0 &&
             resp_hdr.status == 0) {
            size_t off = 0;
            bool parse_ok = true;
            for (uint32_t i = 0; i < stage_count; i++) {
               if (sizeof(struct nvk_sd_pipe_stage_resp) > resp_hdr.payload_len - off) {
                  parse_ok = false;
                  break;
               }
               struct nvk_sd_pipe_stage_resp sr;
               memcpy(&sr, rbuf + off, sizeof(sr));
               off += sizeof(sr);
               size_t need = (size_t)sr.code_size + (size_t)sr.constant_data_size + (size_t)sr.asm_len;
               if (sr.code_size == 0 || need > resp_hdr.payload_len - off) {
                  parse_ok = false;
                  break;
               }
               void *code = malloc(sr.code_size);
               void *cdata = sr.constant_data_size ? malloc(sr.constant_data_size) : NULL;
               char *astr = sr.asm_len ? malloc(sr.asm_len) : NULL;
               if (!code ||
                   (sr.constant_data_size && !cdata) ||
                   (sr.asm_len && !astr)) {
                  free(code);
                  free(cdata);
                  free(astr);
                  parse_ok = false;
                  break;
               }
               memcpy(code, rbuf + off, sr.code_size);
               off += sr.code_size;
               if (sr.constant_data_size) {
                  memcpy(cdata, rbuf + off, sr.constant_data_size);
                  off += sr.constant_data_size;
               }
               if (sr.asm_len) {
                  memcpy(astr, rbuf + off, sr.asm_len);
                  astr[sr.asm_len - 1] = '\0';
                  off += sr.asm_len;
               }
               out_stages[i].info = sr.info;
               out_stages[i].cbuf_map = sr.cbuf_map;
               out_stages[i].code = code;
               out_stages[i].code_size = sr.code_size;
               out_stages[i].const_data = cdata;
               out_stages[i].const_size = sr.constant_data_size;
               out_stages[i].asm_str = astr;
            }
            if (parse_ok && off == resp_hdr.payload_len) {
               ok = true;
            } else {
               for (uint32_t i = 0; i < stage_count; i++) {
                  free(out_stages[i].code);
                  free(out_stages[i].const_data);
                  free(out_stages[i].asm_str);
               }
               memset(out_stages, 0, stage_count * sizeof(*out_stages));
            }
         }
      }
   } else {
      drop_conn();
   }

   free(rbuf);
   blob_finish(&b);
   if (ok) {
      atomic_fetch_add_explicit(&g_stat_spirv_pipe, 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&g_stat_spirv_stages, stage_count, memory_order_relaxed);
      if (g_stats_enabled)
         atomic_fetch_add_explicit(&g_stat_total_us, (now_ns() - t0) / 1000ULL, memory_order_relaxed);
   } else {
      atomic_fetch_add_explicit(&g_stat_fallback, 1, memory_order_relaxed);
   }
   return ok;
}

#endif /* __APPLE__ && __x86_64__ */
