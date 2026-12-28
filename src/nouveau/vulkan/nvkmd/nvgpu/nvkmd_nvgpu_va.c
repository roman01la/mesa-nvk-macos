/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static struct nvkmd_nvgpu_domain *g_va_cache_domain = NULL;

static bool
va_cache_enabled(void)
{
   static int s_en = -1;
   if (unlikely(s_en < 0)) {
      const char *v = getenv("NVK_VA_CACHE");
      s_en = (v && v[0] == '0' && v[1] == '\0') ? 0 : 1;
   }
   return s_en != 0;
}

static uint64_t va_cache_evict_bytes(struct nvkmd_nvgpu_dev *dev,
                                     uint64_t target_bytes);

static VkResult MUST_CHECK
alloc_heap_addr(struct nvkmd_nvgpu_dev *dev,
                struct vk_object_base *log_obj,
                enum nvkmd_va_flags flags,
                uint64_t size_B, uint64_t align_B,
                uint64_t fixed_addr, uint64_t *addr_out,
                bool *from_small_out,
                bool log_oom)
{
   VkResult result = VK_SUCCESS;
   *from_small_out = false;
   simple_mtx_lock(&dev->domain->heap_mutex);

   if (flags & NVKMD_VA_ALLOC_FIXED) {
      assert(flags & NVKMD_VA_REPLAY);
      if (fixed_addr < dev->domain->replay_start ||
          fixed_addr >= dev->domain->replay_end ||
          size_B > dev->domain->replay_end - fixed_addr) {
         result = vk_errorf(log_obj, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                            "Capture address 0x%" PRIx64 " outside replay heap",
                            fixed_addr);
      } else if (fixed_addr & (align_B - 1)) {
         result = vk_errorf(log_obj, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                            "Unaligned capture address 0x%" PRIx64, fixed_addr);
      } else if (!util_vma_heap_alloc_addr(&dev->domain->replay_heap, fixed_addr, size_B)) {
         result = vk_errorf(log_obj, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                            "Replay address collision 0x%" PRIx64, fixed_addr);
      } else {
         *addr_out = fixed_addr;
      }
   } else if (flags & NVKMD_VA_REPLAY) {
      *addr_out = util_vma_heap_alloc(&dev->domain->replay_heap, size_B, align_B);
      if (*addr_out == 0) {
         if (log_oom)
            fprintf(stderr, "[nvk-va] replay_heap OOM (size=%" PRIu64 " align=%" PRIu64 ")\n", size_B, align_B);
         result = vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
   } else {
      if (size_B < 65536ULL) {
         *addr_out = util_vma_heap_alloc(&dev->domain->small_heap, size_B, align_B);
         if (*addr_out != 0)
            *from_small_out = true;
      }
      if (*addr_out == 0) {
         *addr_out = util_vma_heap_alloc(&dev->domain->heap, size_B, align_B);
         if (*addr_out == 0) {
            if (log_oom)
               fprintf(stderr, "[nvk-va] main heap OOM (size=%" PRIu64 " align=%" PRIu64 ")\n", size_B, align_B);
            result = vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
      }
   }

   simple_mtx_unlock(&dev->domain->heap_mutex);
   return result;
}

static void
free_heap_addr(struct nvkmd_nvgpu_dev *dev,
               enum nvkmd_va_flags flags,
               bool from_small_heap,
               uint64_t addr, uint64_t size_B)
{
   simple_mtx_lock(&dev->domain->heap_mutex);
   if (flags & NVKMD_VA_REPLAY)
      util_vma_heap_free(&dev->domain->replay_heap, addr, size_B);
   else if (from_small_heap)
      util_vma_heap_free(&dev->domain->small_heap, addr, size_B);
   else
      util_vma_heap_free(&dev->domain->heap, addr, size_B);
   simple_mtx_unlock(&dev->domain->heap_mutex);
}

VkResult
nvkmd_nvgpu_alloc_va(struct nvkmd_dev *_dev,
                     struct vk_object_base *log_obj,
                     enum nvkmd_va_flags flags, uint8_t pte_kind,
                     uint64_t size_B, uint64_t align_B,
                     uint64_t fixed_addr, struct nvkmd_va **va_out)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);
   VkResult result;

   struct nvkmd_nvgpu_va *va = CALLOC_STRUCT(nvkmd_nvgpu_va);
   if (va == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   const uint32_t min_align_B = _dev->pdev->bind_align_B;
   assert(util_is_power_of_two_or_zero64(align_B));
   align_B = MAX2(align_B, min_align_B);
   size_B = align64(size_B, align_B);

   if (!(flags & (NVKMD_VA_ALLOC_FIXED | NVKMD_VA_REPLAY))) {
      if (size_B >= (2ULL << 20))
         align_B = MAX2(align_B, 2ULL << 20);
      else if (size_B >= 65536ULL)
         align_B = MAX2(align_B, 65536ULL);
   }

   assert((fixed_addr == 0) == !(flags & NVKMD_VA_ALLOC_FIXED));

   bool from_small = false;
   const bool is_replay = (flags & (NVKMD_VA_ALLOC_FIXED | NVKMD_VA_REPLAY)) != 0;
   result = alloc_heap_addr(dev, log_obj, flags, size_B, align_B,
                            fixed_addr, &va->base.addr, &from_small,
                            is_replay);
   if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !is_replay) {
      uint64_t target = MAX2(size_B * 4ULL, 512ULL << 20);
      uint64_t freed = va_cache_evict_bytes(dev, target);
      if (freed > 0) {
         result = alloc_heap_addr(dev, log_obj, flags, size_B, align_B,
                                  fixed_addr, &va->base.addr, &from_small,
                                  false);
         if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            uint64_t extra = dev->domain ? dev->domain->va_cache_bytes : 0;
            nvkmd_nvgpu_va_cache_flush_all(dev);
            freed += extra;
            result = alloc_heap_addr(dev, log_obj, flags, size_B, align_B,
                                     fixed_addr, &va->base.addr, &from_small,
                                     true);
         }
         if (result == VK_SUCCESS) {
            fprintf(stderr,
                    "[nvk-va-cache] reclaimed %.1f MiB VA on heap pressure\n",
                    freed / (1024.0 * 1024.0));
         }
      } else {
         fprintf(stderr,
                 "[nvk-va] main heap OOM (size=%" PRIu64 " align=%" PRIu64 ")\n",
                 size_B, align_B);
      }
   }
   if (result != VK_SUCCESS) {
      FREE(va);
      return result;
   }

   if (flags & NVKMD_VA_SPARSE) {
      if (nvgpu_vk_va_unbind(dev->nvgpu, va->base.addr, size_B,
                             true /* sparse */, true /* tlb */) != 0) {
         free_heap_addr(dev, flags, from_small, va->base.addr, size_B);
         FREE(va);
         return vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
   }

   va->base.ops = &nvkmd_nvgpu_va_ops;
   va->base.dev = &dev->base;
   va->base.flags = flags;
   va->base.pte_kind = pte_kind;
   va->base.size_B = size_B;
   va->from_small_heap = from_small;

   *va_out = &va->base;
   return VK_SUCCESS;
}

static uint64_t
va_cache_max_bytes(void)
{
   static uint64_t s_max = 0;
   if (unlikely(s_max == 0)) {
      const char *v = getenv("NVK_VA_CACHE_MAX_GB");
      if (v && v[0] != '\0') {
         char *end = NULL;
         unsigned long long gb = strtoull(v, &end, 10);
         if (end != v && gb > 0)
            s_max = gb << 30;
      }
      if (s_max == 0)
         s_max = NVKMD_NVGPU_VA_CACHE_MAX_BYTES;
   }
   return s_max;
}

static inline uint32_t
va_cache_hash(uint64_t phys, uint64_t size_B, uint8_t pte_kind)
{
   uint64_t x = (phys >> 12) ^
                ((size_B >> 12) * 0x9e3779b97f4a7c15ULL) ^
                ((uint64_t)pte_kind << 48);
   x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
   x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
   x ^= (x >> 31);
   return (uint32_t)(x & (NVKMD_NVGPU_VA_CACHE_HT_SIZE - 1U));
}

static void
va_cache_ensure_init_locked(struct nvkmd_nvgpu_domain *dom)
{
   if (likely(dom->va_cache_inited))
      return;
   for (uint32_t i = 0; i < NVKMD_NVGPU_VA_CACHE_HT_SIZE; i++)
      dom->va_cache_ht[i] = -1;
   dom->va_cache_lru_head = -1;
   dom->va_cache_lru_tail = -1;
   for (uint32_t i = 0; i < NVKMD_NVGPU_VA_CACHE_MAX; i++) {
      dom->va_cache[i].in_use = false;
      dom->va_cache[i].lru_prev = -1;
      dom->va_cache[i].lru_next = (i + 1U < NVKMD_NVGPU_VA_CACHE_MAX) ? (int32_t)(i + 1U) : -1;
      dom->va_cache[i].hash_prev = -1;
      dom->va_cache[i].hash_next = -1;
   }
   dom->va_cache_free_head = 0;
   dom->va_cache_inited = true;
}

static void
va_cache_unlink_locked(struct nvkmd_nvgpu_domain *dom, int32_t idx)
{
   struct nvkmd_nvgpu_va_cache_entry *e = &dom->va_cache[idx];
   assert(e->in_use);

   /* Unlink from hash chain */
   if (e->hash_prev >= 0)
      dom->va_cache[e->hash_prev].hash_next = e->hash_next;
   else
      dom->va_cache_ht[e->hash_bucket] = e->hash_next;
   if (e->hash_next >= 0)
      dom->va_cache[e->hash_next].hash_prev = e->hash_prev;

   /* Unlink from LRU doubly-linked list */
   if (e->lru_prev >= 0)
      dom->va_cache[e->lru_prev].lru_next = e->lru_next;
   else
      dom->va_cache_lru_head = e->lru_next;
   if (e->lru_next >= 0)
      dom->va_cache[e->lru_next].lru_prev = e->lru_prev;
   else
      dom->va_cache_lru_tail = e->lru_prev;

   dom->va_cache_bytes -= MIN2(dom->va_cache_bytes, e->size_B);
   dom->va_cache_cnt--;
   e->in_use = false;
   e->lru_prev = -1;
   e->lru_next = dom->va_cache_free_head;
   e->hash_prev = -1;
   e->hash_next = -1;
   dom->va_cache_free_head = idx;
}

static bool
va_cache_insert_locked(struct nvkmd_nvgpu_domain *dom,
                       const struct nvkmd_nvgpu_va_cache_entry *src)
{
   int32_t idx = dom->va_cache_free_head;
   if (idx < 0)
      return false;
   dom->va_cache_free_head = dom->va_cache[idx].lru_next;

   struct nvkmd_nvgpu_va_cache_entry *e = &dom->va_cache[idx];
   *e = *src;
   e->in_use = true;

   uint32_t b = va_cache_hash(e->phys_or_iova, e->size_B, e->pte_kind);
   e->hash_bucket = b;
   e->hash_prev = -1;
   e->hash_next = dom->va_cache_ht[b];
   if (dom->va_cache_ht[b] >= 0)
      dom->va_cache[dom->va_cache_ht[b]].hash_prev = idx;
   dom->va_cache_ht[b] = idx;

   /* Insert at MRU head */
   e->lru_prev = -1;
   e->lru_next = dom->va_cache_lru_head;
   if (dom->va_cache_lru_head >= 0)
      dom->va_cache[dom->va_cache_lru_head].lru_prev = idx;
   else
      dom->va_cache_lru_tail = idx;
   dom->va_cache_lru_head = idx;

   dom->va_cache_cnt++;
   dom->va_cache_bytes += e->size_B;
   return true;
}

static void
va_cache_unbind_entry(struct nvkmd_nvgpu_dev *dev,
                      const struct nvkmd_nvgpu_va_cache_entry *e,
                      bool inv_tlb)
{
   nvgpu_vk_va_unbind(dev->nvgpu, e->va_addr, e->size_B,
                      false /* invalid */, inv_tlb);
   free_heap_addr(dev, e->flags, e->from_small_heap, e->va_addr, e->size_B);
}

bool
nvkmd_nvgpu_va_cache_acquire(struct nvkmd_dev *_dev,
                             enum nvkmd_va_flags flags, uint8_t pte_kind,
                             uint64_t size_B, uint64_t align_B,
                             struct nvkmd_mem *_mem, uint64_t mem_offset_B,
                             struct nvkmd_va **va_out)
{
   if (!va_cache_enabled() || !_dev || _dev->ops != &nvkmd_nvgpu_dev_ops || !_mem)
      return false;
   if ((flags & (NVKMD_VA_SPARSE | NVKMD_VA_REPLAY | NVKMD_VA_ALLOC_FIXED)) != 0 ||
       pte_kind == 0)
      return false;

   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   struct nvkmd_nvgpu_domain *dom = dev->domain;

   const uint32_t min_align_B = _dev->pdev->bind_align_B;
   align_B = MAX2(align_B, min_align_B);
   size_B = align64(size_B, align_B);
   if (size_B >= (2ULL << 20))
      align_B = MAX2(align_B, 2ULL << 20);
   else if (size_B >= 65536ULL)
      align_B = MAX2(align_B, 65536ULL);

   const uint64_t phys = mem->phys_or_iova + mem_offset_B;
   const uint32_t bucket = va_cache_hash(phys, size_B, pte_kind);
   struct nvkmd_nvgpu_va_cache_entry hit = {0};
   bool found = false;

   g_va_cache_domain = dom;
   simple_mtx_lock(&dom->va_cache_lock);
   va_cache_ensure_init_locked(dom);
   for (int32_t idx = dom->va_cache_ht[bucket]; idx >= 0; idx = dom->va_cache[idx].hash_next) {
      struct nvkmd_nvgpu_va_cache_entry *e = &dom->va_cache[idx];
      if (e->phys_or_iova == phys &&
          e->size_B == size_B &&
          e->pte_kind == pte_kind &&
          e->is_gart == mem->is_gart &&
          e->gart_cache_mode == mem->gart_cache_mode &&
          e->flags == flags &&
          (e->va_addr & (align_B - 1)) == 0) {
         hit = *e;
         va_cache_unlink_locked(dom, idx);
         dom->va_cache_hits++;
         found = true;
         break;
      }
   }
   if (!found)
      dom->va_cache_misses++;
   simple_mtx_unlock(&dom->va_cache_lock);

   if (!found)
      return false;

   struct nvkmd_nvgpu_va *va = CALLOC_STRUCT(nvkmd_nvgpu_va);
   if (va == NULL) {
      va_cache_unbind_entry(dev, &hit, true);
      return false;
   }

   va->base.ops = &nvkmd_nvgpu_va_ops;
   va->base.dev = &dev->base;
   va->base.flags = hit.flags;
   va->base.pte_kind = hit.pte_kind;
   va->base.addr = hit.va_addr;
   va->base.size_B = hit.size_B;
   va->from_small_heap = hit.from_small_heap;
   va->cache_eligible = true;
   va->bound_is_gart = hit.is_gart;
   va->bound_gart_cache_mode = hit.gart_cache_mode;
   va->bound_phys_or_iova = hit.phys_or_iova;

   *va_out = &va->base;
   return true;
}

void
nvkmd_nvgpu_va_cache_evict_phys(struct nvkmd_nvgpu_dev *dev,
                                uint64_t phys_start, uint64_t size_B,
                                bool is_gart)
{
   if (!dev || !dev->domain || size_B == 0)
      return;
   struct nvkmd_nvgpu_domain *dom = dev->domain;
   const uint64_t phys_end = phys_start + size_B;
   struct nvkmd_nvgpu_va_cache_entry evicted[64];
   uint32_t ev_cnt;

   do {
      ev_cnt = 0;
      simple_mtx_lock(&dom->va_cache_lock);
      va_cache_ensure_init_locked(dom);
      int32_t idx = dom->va_cache_lru_head;
      while (idx >= 0 && ev_cnt < ARRAY_SIZE(evicted)) {
         int32_t next = dom->va_cache[idx].lru_next;
         struct nvkmd_nvgpu_va_cache_entry *e = &dom->va_cache[idx];
         if (e->is_gart == is_gart &&
             e->phys_or_iova < phys_end &&
             phys_start < e->phys_or_iova + e->size_B) {
            evicted[ev_cnt++] = *e;
            va_cache_unlink_locked(dom, idx);
            dom->va_cache_evicts++;
         }
         idx = next;
      }
      simple_mtx_unlock(&dom->va_cache_lock);

      for (uint32_t k = 0; k < ev_cnt; k++)
         va_cache_unbind_entry(dev, &evicted[k], k + 1 == ev_cnt);
   } while (ev_cnt == ARRAY_SIZE(evicted));
}

static uint64_t
va_cache_evict_bytes(struct nvkmd_nvgpu_dev *dev, uint64_t target_bytes)
{
   if (!dev || !dev->domain || target_bytes == 0)
      return 0;
   struct nvkmd_nvgpu_domain *dom = dev->domain;
   struct nvkmd_nvgpu_va_cache_entry evicted[64];
   uint64_t freed = 0;
   uint32_t ev_cnt;
   uint32_t more;

   do {
      ev_cnt = 0;
      uint64_t batch_freed = 0;
      simple_mtx_lock(&dom->va_cache_lock);
      va_cache_ensure_init_locked(dom);
      while (dom->va_cache_lru_tail >= 0 &&
             ev_cnt < ARRAY_SIZE(evicted) &&
             freed + batch_freed < target_bytes) {
         int32_t idx = dom->va_cache_lru_tail;
         evicted[ev_cnt] = dom->va_cache[idx];
         batch_freed += evicted[ev_cnt].size_B;
         ev_cnt++;
         va_cache_unlink_locked(dom, idx);
      }
      dom->va_cache_evicts += ev_cnt;
      more = dom->va_cache_cnt;
      if (more == 0)
         dom->va_cache_bytes = 0;
      simple_mtx_unlock(&dom->va_cache_lock);

      freed += batch_freed;
      for (uint32_t k = 0; k < ev_cnt; k++) {
         const bool inv_tlb =
            (k + 1 == ev_cnt) && (freed >= target_bytes || more == 0);
         va_cache_unbind_entry(dev, &evicted[k], inv_tlb);
      }
   } while (ev_cnt > 0 && freed < target_bytes && more > 0);

   return freed;
}

void
nvkmd_nvgpu_va_cache_flush_all(struct nvkmd_nvgpu_dev *dev)
{
   if (!dev || !dev->domain)
      return;
   struct nvkmd_nvgpu_domain *dom = dev->domain;
   struct nvkmd_nvgpu_va_cache_entry evicted[64];
   uint32_t ev_cnt;
   uint32_t more;

   do {
      ev_cnt = 0;
      simple_mtx_lock(&dom->va_cache_lock);
      va_cache_ensure_init_locked(dom);
      while (dom->va_cache_lru_tail >= 0 && ev_cnt < ARRAY_SIZE(evicted)) {
         int32_t idx = dom->va_cache_lru_tail;
         evicted[ev_cnt++] = dom->va_cache[idx];
         va_cache_unlink_locked(dom, idx);
      }
      more = dom->va_cache_cnt;
      if (more == 0)
         dom->va_cache_bytes = 0;
      simple_mtx_unlock(&dom->va_cache_lock);

      for (uint32_t k = 0; k < ev_cnt; k++)
         va_cache_unbind_entry(dev, &evicted[k], k + 1 == ev_cnt && more == 0);
   } while (more > 0);
}

void
nvkmd_nvgpu_va_cache_dump_stats(void)
{
   struct nvkmd_nvgpu_domain *dom = g_va_cache_domain;
   if (!dom)
      return;
   simple_mtx_lock(&dom->va_cache_lock);
   const uint64_t hits = dom->va_cache_hits;
   const uint64_t misses = dom->va_cache_misses;
   const uint64_t evicts = dom->va_cache_evicts;
   const uint32_t cnt = dom->va_cache_cnt;
   const uint64_t bytes = dom->va_cache_bytes;
   simple_mtx_unlock(&dom->va_cache_lock);
   const uint64_t tot = hits + misses;
   const double pct = tot > 0 ? (100.0 * (double)hits / (double)tot) : 0.0;
   fprintf(stderr,
           "[nvk-va-cache] hits=%" PRIu64 " misses=%" PRIu64
           " (%.1f%%) evicts=%" PRIu64 " live=%u (%.1f MiB VA)\n",
           hits, misses, pct, evicts, cnt, bytes / (1024.0 * 1024.0));
}

static void
nvkmd_nvgpu_va_free(struct nvkmd_va *_va)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_va->dev);
   struct nvkmd_nvgpu_va *va = nvkmd_nvgpu_va(_va);

   if (va_cache_enabled() &&
       va->cache_eligible &&
       va->base.size_B > 0 &&
       va->base.size_B <= (256ULL << 20)) {
      struct nvkmd_nvgpu_domain *dom = dev->domain;
      struct nvkmd_nvgpu_va_cache_entry evicted[16];
      uint32_t ev_cnt = 0;

      const uint64_t max_bytes = va_cache_max_bytes();
      g_va_cache_domain = dom;
      simple_mtx_lock(&dom->va_cache_lock);
      va_cache_ensure_init_locked(dom);
      while ((dom->va_cache_cnt >= NVKMD_NVGPU_VA_CACHE_MAX ||
              dom->va_cache_bytes + va->base.size_B > max_bytes) &&
             dom->va_cache_lru_tail >= 0 && ev_cnt < ARRAY_SIZE(evicted)) {
         int32_t oldest = dom->va_cache_lru_tail;
         evicted[ev_cnt++] = dom->va_cache[oldest];
         va_cache_unlink_locked(dom, oldest);
         dom->va_cache_evicts++;
      }

      if (dom->va_cache_cnt < NVKMD_NVGPU_VA_CACHE_MAX &&
          dom->va_cache_bytes + va->base.size_B <= max_bytes) {
         struct nvkmd_nvgpu_va_cache_entry entry = {
            .va_addr = va->base.addr,
            .phys_or_iova = va->bound_phys_or_iova,
            .size_B = va->base.size_B,
            .flags = va->base.flags,
            .pte_kind = va->base.pte_kind,
            .gart_cache_mode = va->bound_gart_cache_mode,
            .is_gart = va->bound_is_gart,
            .from_small_heap = va->from_small_heap,
            .lru_seq = ++dom->va_cache_seq,
         };
         if (va_cache_insert_locked(dom, &entry)) {
            simple_mtx_unlock(&dom->va_cache_lock);

            for (uint32_t k = 0; k < ev_cnt; k++)
               va_cache_unbind_entry(dev, &evicted[k], k + 1 == ev_cnt);
            FREE(va);
            return;
         }
      }
      simple_mtx_unlock(&dom->va_cache_lock);

      for (uint32_t k = 0; k < ev_cnt; k++)
         va_cache_unbind_entry(dev, &evicted[k], k + 1 == ev_cnt);
   }

   nvgpu_vk_va_unbind(dev->nvgpu, va->base.addr, va->base.size_B,
                      false /* invalid */, true /* tlb */);
   free_heap_addr(dev, va->base.flags, va->from_small_heap,
                  va->base.addr, va->base.size_B);
   FREE(va);
}

static VkResult
nvkmd_nvgpu_va_bind_mem(struct nvkmd_va *_va,
                        struct vk_object_base *log_obj,
                        uint64_t va_offset_B,
                        struct nvkmd_mem *_mem,
                        uint64_t mem_offset_B,
                        uint64_t range_B)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_va->dev);
   struct nvkmd_nvgpu_va *va = nvkmd_nvgpu_va(_va);
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);

   assert(_mem->dev == _va->dev);

   if (nvgpu_vk_va_bind_mode(dev->nvgpu,
                             va->base.addr + va_offset_B,
                             mem->phys_or_iova + mem_offset_B,
                             range_B,
                             mem->is_gart,
                             mem->gart_cache_mode,
                             va->base.pte_kind,
                             true /* invalidate_tlb */) != 0) {
      fprintf(stderr, "[nvk-va] va_bind failed (va=0x%" PRIx64 " phys=0x%" PRIx64 " range=%" PRIu64 " gart=%d)\n",
              va->base.addr + va_offset_B, mem->phys_or_iova + mem_offset_B, range_B, (int)mem->is_gart);
      return vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   if (va_offset_B == 0 && range_B == va->base.size_B &&
       va->base.pte_kind != 0 &&
       (va->base.flags & (NVKMD_VA_SPARSE | NVKMD_VA_REPLAY | NVKMD_VA_ALLOC_FIXED)) == 0) {
      va->cache_eligible = true;
      va->bound_is_gart = mem->is_gart;
      va->bound_gart_cache_mode = mem->gart_cache_mode;
      va->bound_phys_or_iova = mem->phys_or_iova + mem_offset_B;
   } else {
      va->cache_eligible = false;
   }

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_va_unbind(struct nvkmd_va *_va,
                      struct vk_object_base *log_obj,
                      uint64_t va_offset_B,
                      uint64_t range_B)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_va->dev);
   struct nvkmd_nvgpu_va *va = nvkmd_nvgpu_va(_va);
   const bool sparse = (va->base.flags & NVKMD_VA_SPARSE) != 0;

   va->cache_eligible = false;

   if (nvgpu_vk_va_unbind(dev->nvgpu,
                          va->base.addr + va_offset_B,
                          range_B,
                          sparse,
                          true /* invalidate_tlb */) != 0) {
      return vk_error(log_obj, VK_ERROR_UNKNOWN);
   }

   return VK_SUCCESS;
}

const struct nvkmd_va_ops nvkmd_nvgpu_va_ops = {
   .free = nvkmd_nvgpu_va_free,
   .bind_mem = nvkmd_nvgpu_va_bind_mem,
   .unbind = nvkmd_nvgpu_va_unbind,
};
