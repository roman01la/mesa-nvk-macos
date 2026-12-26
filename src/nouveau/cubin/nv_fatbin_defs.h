/*
 * Copyright © 2025 Autumn Ashton
 * SPDX-License-Identifier: MIT
 */

#ifndef NV_FATBIN_DEFS_H
#define NV_FATBIN_DEFS_H 1

#include <stdint.h>

#define NV_FATBIN_HEADER_MAGIC 0xBA55ED50

struct nv_fatbin_header_t {
   uint32_t magic;
   uint16_t version;
   uint16_t header_size;
   uint64_t size;
};

#define NV_FATBIN_OBJECT_KIND_PTX      1
#define NV_FATBIN_OBJECT_KIND_BYTECODE 2

#define NV_FATBIN_FLAG_COMPRESS_LZ4    0x00002000U
#define NV_FATBIN_FLAG_COMPRESS_ZSTD   0x00080000U

struct nv_fatbin_object_header_t {
   uint16_t kind;
   uint16_t unknown1;
   uint32_t header_size;
   uint64_t size;
   uint32_t compressed_size;
   uint32_t unknown3;
   uint16_t minor_ver;
   uint16_t major_ver;
   uint32_t sm;
   uint32_t unknown5;
   uint32_t unknown6;
   uint32_t flags;
   uint32_t unknown7;
   uint32_t unknown8;
   uint32_t unknown9;
   uint64_t uncompressed_size;
} __attribute__((packed));

#ifdef __cplusplus
static_assert(sizeof(struct nv_fatbin_object_header_t) == 64,
              "nv_fatbin_object_header_t must be 64 bytes");
#else
_Static_assert(sizeof(struct nv_fatbin_object_header_t) == 64,
               "nv_fatbin_object_header_t must be 64 bytes");
#endif

#endif