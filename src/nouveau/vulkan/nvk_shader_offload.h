/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wire protocol and x86_64 client API for offloading NVK NIR optimization and
 * Rust NAK compilation from Rosetta 2 (x86_64) to native arm64 nvk-shaderd.
 */
#ifndef NVK_SHADER_OFFLOAD_H
#define NVK_SHADER_OFFLOAD_H 1

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include "nak.h"
#include "nir.h"
#include "nv_device_info.h"

#define NVK_SD_MAGIC        0x4E565344U /* "NVSD" */
#define NVK_SD_PROTO_VER    1U
#define NVK_SD_DEFAULT_SOCK "/tmp/nvk_shaderd.sock"
#define NVK_SD_SHA_LEN      64U
#define NVK_SD_MAX_PAYLOAD  (64U * 1024U * 1024U)

_Static_assert(sizeof(struct nak_shader_info) == 864,
               "nak_shader_info size mismatch across archs");
_Static_assert(sizeof(struct nak_fs_key) == 4,
               "nak_fs_key size mismatch across archs");
_Static_assert(sizeof(struct nv_device_info) == 216,
               "nv_device_info size mismatch across archs");

enum nvk_sd_op {
   NVK_SD_OP_PING         = 1,
   NVK_SD_OP_PREPROCESS   = 2,
   NVK_SD_OP_OPT_VARYINGS = 3,
   NVK_SD_OP_COMPILE      = 4,
};

struct nvk_sd_hdr {
   uint32_t magic;
   uint32_t op;
   uint32_t payload_len;
   int32_t  status; /* 0 = OK, else negative errno */
};

struct nvk_sd_preprocess_req {
   struct nv_device_info dev_info;
   uint32_t nir_len;
   uint32_t _pad;
   /* Followed by nir_len bytes */
};

struct nvk_sd_opt_varyings_req {
   struct nv_device_info dev_info;
   uint32_t shader_count;
   uint32_t _pad;
   /* Followed by uint32_t lens[shader_count], then concatenated nir bytes */
};

struct nvk_sd_compile_req {
   struct nv_device_info dev_info;
   uint32_t robust2_modes;
   struct nak_fs_key fs_key;
   uint8_t  has_fs_key;
   uint8_t  has_task_shader;
   uint8_t  dump_asm;
   uint8_t  _pad;
   uint32_t nir_len;
   /* Followed by nir_len bytes */
};

struct nvk_sd_compile_resp {
   struct nak_shader_info info;
   uint32_t code_size;
   uint32_t constant_data_size;
   uint32_t asm_len; /* Includes NUL terminator if > 0 */
   uint32_t _pad;
   /* Followed by code[code_size], const[constant_data_size], asm[asm_len] */
};

static inline void
nvk_sd_tune_sock(int fd)
{
#ifdef SO_NOSIGPIPE
   int one = 1;
   setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
   int buf_sz = 512 * 1024;
   setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
   setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

static inline int
nvk_sd_writev_all(int fd, struct iovec *iov, int iovcnt)
{
   int idx = 0;
   while (idx < iovcnt) {
      while (idx < iovcnt && iov[idx].iov_len == 0)
         idx++;
      if (idx >= iovcnt)
         break;

      ssize_t n = writev(fd, &iov[idx], iovcnt - idx);
      if (n < 0) {
         if (errno == EINTR)
            continue;
         return -1;
      }
      if (n == 0)
         return -1;

      size_t rem = (size_t)n;
      while (idx < iovcnt && rem > 0) {
         if (rem < iov[idx].iov_len) {
            iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
            iov[idx].iov_len -= rem;
            rem = 0;
         } else {
            rem -= iov[idx].iov_len;
            idx++;
         }
      }
   }
   return 0;
}

static inline int
nvk_sd_write_all(int fd, const void *buf, size_t len)
{
   const uint8_t *p = (const uint8_t *)buf;
   while (len > 0) {
      ssize_t n = send(fd, p, len, 0);
      if (n < 0) {
         if (errno == EINTR)
            continue;
         return -1;
      }
      if (n == 0)
         return -1;
      p += (size_t)n;
      len -= (size_t)n;
   }
   return 0;
}

static inline int
nvk_sd_read_all(int fd, void *buf, size_t len)
{
   uint8_t *p = (uint8_t *)buf;
   while (len > 0) {
      ssize_t n = recv(fd, p, len, 0);
      if (n < 0) {
         if (errno == EINTR)
            continue;
         return -1;
      }
      if (n == 0)
         return -1;
      p += (size_t)n;
      len -= (size_t)n;
   }
   return 0;
}

#if defined(__APPLE__) && defined(__x86_64__)
bool nvk_shader_offload_preprocess(const struct nv_device_info *dev_info,
                                   nir_shader *nir);
bool nvk_shader_offload_opt_varyings(const struct nv_device_info *dev_info,
                                     nir_shader **shaders,
                                     uint32_t shader_count);
bool nvk_shader_offload_compile(const struct nv_device_info *dev_info,
                                nir_shader *nir, bool dump_asm,
                                nir_variable_mode robust2_modes,
                                const struct nak_fs_key *fs_key,
                                bool has_task_shader,
                                struct nak_shader_info *out_info,
                                void **out_code, uint32_t *out_code_size,
                                void **out_const_data, uint32_t *out_const_size,
                                char **out_asm_str);
#endif

#endif /* NVK_SHADER_OFFLOAD_H */
