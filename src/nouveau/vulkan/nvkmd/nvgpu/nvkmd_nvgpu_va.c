/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"

#include <inttypes.h>
#include <stdio.h>

static VkResult MUST_CHECK
alloc_heap_addr(struct nvkmd_nvgpu_dev *dev,
                struct vk_object_base *log_obj,
                enum nvkmd_va_flags flags,
                uint64_t size_B, uint64_t align_B,
                uint64_t fixed_addr, uint64_t *addr_out,
                bool *from_small_out)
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
   result = alloc_heap_addr(dev, log_obj, flags, size_B, align_B,
                            fixed_addr, &va->base.addr, &from_small);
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

static void
nvkmd_nvgpu_va_free(struct nvkmd_va *_va)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_va->dev);
   struct nvkmd_nvgpu_va *va = nvkmd_nvgpu_va(_va);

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
