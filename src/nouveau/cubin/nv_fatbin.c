/*
 * Copyright © 2025 Autumn Ashton
 * SPDX-License-Identifier: MIT
 */
#include "nv_fatbin.h"

#include "nv_fatbin_defs.h"

#include "util/macros.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool
nv_fatbin_lz4_decompress(const uint8_t *src, size_t src_len,
                         uint8_t *dst, size_t dst_cap, size_t *out_len)
{
   size_t sp = 0, dp = 0;
   while (sp < src_len) {
      uint8_t tok = src[sp++];
      size_t lit_len = (tok >> 4) & 0x0FU;
      if (lit_len == 15) {
         uint8_t b;
         do {
            if (sp >= src_len) return false;
            b = src[sp++];
            lit_len += b;
         } while (b == 255);
      }
      if (sp + lit_len > src_len || dp + lit_len > dst_cap) return false;
      memcpy(dst + dp, src + sp, lit_len);
      sp += lit_len;
      dp += lit_len;
      if (sp >= src_len) break;
      if (sp + 2 > src_len) return false;
      uint16_t offset = (uint16_t)src[sp] | ((uint16_t)src[sp + 1] << 8);
      sp += 2;
      if (offset == 0 || offset > dp) return false;
      size_t match_len = (tok & 0x0FU) + 4U;
      if ((tok & 0x0FU) == 15) {
         uint8_t b;
         do {
            if (sp >= src_len) return false;
            b = src[sp++];
            match_len += b;
         } while (b == 255);
      }
      if (dp + match_len > dst_cap) return false;
      for (size_t i = 0; i < match_len; i++)
         dst[dp + i] = dst[dp + i - offset];
      dp += match_len;
   }
   *out_len = dp;
   return true;
}

bool
nv_fatbin_init(struct nv_fatbin *fatbin, const void *data, size_t size)
{
   if (size < sizeof(struct nv_fatbin_header_t))
      return false;

   const struct nv_fatbin_header_t *header = data;
   if (header->magic != NV_FATBIN_HEADER_MAGIC)
      return false;
   if (header->header_size < sizeof(struct nv_fatbin_header_t) ||
       header->header_size > size)
      return false;

   fatbin->header = data;
   fatbin->data = ((const uint8_t *)data) + header->header_size;
   fatbin->size = MIN2(header->size, size - header->header_size);
   fatbin->decompressed_buf = NULL;
   return true;
}

void
nv_fatbin_finish(struct nv_fatbin *fatbin)
{
   if (fatbin->decompressed_buf) {
      free(fatbin->decompressed_buf);
      fatbin->decompressed_buf = NULL;
   }
}

bool
nv_fatbin_get_bytecode(struct nv_fatbin *fatbin, uint32_t sm, bool backwards_compat,
                       const void **out_data, size_t *out_size)
{
   uint32_t sm_found = 0;
   const uint8_t *best_ptr = NULL;
   size_t best_comp_sz = 0;
   size_t best_raw_sz = 0;
   uint32_t best_flags = 0;
   uint64_t best_uncomp_sz = 0;
   uint32_t bc_sms[16];
   unsigned bc_sm_count = 0;
   uint32_t ptx_sms[16];
   unsigned ptx_sm_count = 0;

   const uint8_t *ptr = fatbin->data;
   const uint8_t *end = fatbin->data + fatbin->size;
   while ((size_t)(end - ptr) >= 32) {
      const struct nv_fatbin_object_header_t *object =
         (const struct nv_fatbin_object_header_t *)ptr;
      size_t avail = (size_t)(end - ptr);
      if (object->header_size < 32 || object->header_size > avail ||
          object->size > avail - object->header_size)
         break;
      const uint8_t *payload = ptr + object->header_size;

      if (object->kind == NV_FATBIN_OBJECT_KIND_BYTECODE &&
          bc_sm_count < ARRAY_SIZE(bc_sms)) {
         bc_sms[bc_sm_count++] = object->sm;
      } else if (object->kind == NV_FATBIN_OBJECT_KIND_PTX &&
                 ptx_sm_count < ARRAY_SIZE(ptx_sms)) {
         ptx_sms[ptx_sm_count++] = object->sm;
      }

      /* pick bytecode for our gpu */
      if (object->kind == NV_FATBIN_OBJECT_KIND_BYTECODE &&
          nv_is_sm_compatible(sm, object->sm, backwards_compat)) {
         if (object->sm > sm_found) {
            sm_found = object->sm;
            best_ptr = payload;
            best_raw_sz = object->size;
            if (object->header_size >= sizeof(struct nv_fatbin_object_header_t)) {
               best_comp_sz = object->compressed_size;
               best_flags = object->flags;
               best_uncomp_sz = object->uncompressed_size;
            } else {
               best_comp_sz = 0;
               best_flags = 0;
               best_uncomp_sz = 0;
            }
         }
      }
      ptr = payload + object->size;
   }

   if (sm_found == 0 || !best_ptr) {
      fprintf(stderr, "Could not find compatible bytecode for sm_%u in fatbin"
                      " (backwards_compat=%u, cubin_sms=", sm, backwards_compat);
      for (unsigned i = 0; i < bc_sm_count; i++)
         fprintf(stderr, "%s%u", i ? "," : "", bc_sms[i]);
      fprintf(stderr, ", ptx_sms=");
      for (unsigned i = 0; i < ptx_sm_count; i++)
         fprintf(stderr, "%s%u", i ? "," : "", ptx_sms[i]);
      fprintf(stderr, ")\n");
      return false;
   }

   if ((best_flags & NV_FATBIN_FLAG_COMPRESS_LZ4) && best_uncomp_sz > 0) {
      size_t src_len = best_comp_sz ? MIN2(best_comp_sz, best_raw_sz) : best_raw_sz;
      uint8_t *buf = malloc((size_t)best_uncomp_sz);
      if (!buf)
         return false;
      size_t out_len = 0;
      if (!nv_fatbin_lz4_decompress(best_ptr, src_len, buf, (size_t)best_uncomp_sz, &out_len)) {
         free(buf);
         fprintf(stderr, "Failed to LZ4-decompress fatbin bytecode\n");
         return false;
      }
      free(fatbin->decompressed_buf);
      fatbin->decompressed_buf = buf;
      *out_data = buf;
      *out_size = out_len;
      return true;
   }

   *out_data = best_ptr;
   *out_size = best_raw_sz;
   return true;
}

bool
nv_fatbin_get_ptx(struct nv_fatbin *fatbin, uint32_t max_sm,
                  const void **out_data, size_t *out_size,
                  uint32_t *out_sm)
{
   uint32_t sm_found = 0;
   const uint8_t *best_ptr = NULL;
   size_t best_comp_sz = 0;
   size_t best_raw_sz = 0;
   uint32_t best_flags = 0;
   uint64_t best_uncomp_sz = 0;

   const uint8_t *ptr = fatbin->data;
   const uint8_t *end = fatbin->data + fatbin->size;
   while ((size_t)(end - ptr) >= 32) {
      const struct nv_fatbin_object_header_t *object =
         (const struct nv_fatbin_object_header_t *)ptr;
      size_t avail = (size_t)(end - ptr);
      if (object->header_size < 32 || object->header_size > avail ||
          object->size > avail - object->header_size)
         break;
      const uint8_t *payload = ptr + object->header_size;

      if (object->kind == NV_FATBIN_OBJECT_KIND_PTX &&
          object->sm <= max_sm && object->sm >= sm_found) {
         sm_found = object->sm;
         best_ptr = payload;
         best_raw_sz = object->size;
         if (object->header_size >= sizeof(struct nv_fatbin_object_header_t)) {
            best_comp_sz = object->compressed_size;
            best_flags = object->flags;
            best_uncomp_sz = object->uncompressed_size;
         } else {
            best_comp_sz = 0;
            best_flags = 0;
            best_uncomp_sz = 0;
         }
      }
      ptr = payload + object->size;
   }

   if (!best_ptr || sm_found == 0)
      return false;

   if ((best_flags & NV_FATBIN_FLAG_COMPRESS_LZ4) && best_uncomp_sz > 0) {
      size_t src_len = best_comp_sz ? MIN2(best_comp_sz, best_raw_sz) : best_raw_sz;
      uint8_t *buf = malloc((size_t)best_uncomp_sz + 1);
      if (!buf)
         return false;
      size_t out_len = 0;
      if (!nv_fatbin_lz4_decompress(best_ptr, src_len, buf, (size_t)best_uncomp_sz, &out_len)) {
         free(buf);
         fprintf(stderr, "Failed to LZ4-decompress fatbin PTX\n");
         return false;
      }
      while (out_len > 0 && buf[out_len - 1] == '\0')
         out_len--;
      buf[out_len] = '\0';
      free(fatbin->decompressed_buf);
      fatbin->decompressed_buf = buf;
      *out_data = buf;
      *out_size = out_len;
      if (out_sm)
         *out_sm = sm_found;
      return true;
   }

   size_t len = best_raw_sz;
   while (len > 0 && best_ptr[len - 1] == '\0')
      len--;
   *out_data = best_ptr;
   *out_size = len;
   if (out_sm)
      *out_sm = sm_found;
   return true;
}

bool
nv_is_sm_compatible(uint32_t device_sm, uint32_t requested_sm, bool backwards_compat)
{
   if (backwards_compat) {
      /* Binaries of the same SM major version are compatible if the minor version
      * is lower or equal */
      return (device_sm / 10) == (requested_sm / 10) &&
            device_sm >= requested_sm;
   } else {
      return device_sm == requested_sm;
   }
}
