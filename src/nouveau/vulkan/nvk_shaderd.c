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
#include "nir_serialize.h"
#include "compiler/glsl_types.h"
#include "util/blob.h"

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

   struct nak_shader_bin *bin = nak_compile_shader(
      nir, req.dump_asm != 0, nak,
      (nir_variable_mode)req.robust2_modes,
      req.has_fs_key ? &req.fs_key : NULL,
      req.has_task_shader != 0);
   if (!bin) {
      ralloc_free(nir);
      return send_reply(fd, NVK_SD_OP_COMPILE, -EIO, NULL, 0);
   }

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
