/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

/* Opt-in NVK_DIAG_DEPTH=1 allocation & VA residency tracker */
static int s_diag_depth_mem = -1;
static inline bool diag_depth_mem_on(void) {
   if (s_diag_depth_mem < 0) {
      const char *v = getenv("NVK_DIAG_DEPTH");
      s_diag_depth_mem = (v && v[0] == '1') ? 1 : 0;
   }
   return s_diag_depth_mem != 0;
}

struct diag_va_entry { uint64_t addr, size; uint8_t loc; /* 0=VRAM, 1=BAR1, 2=GART-U, 3=GART-C */ };
static pthread_mutex_t g_diag_lock = PTHREAD_MUTEX_INITIALIZER;
static struct diag_va_entry *g_diag_vas;
static size_t g_diag_va_cnt, g_diag_va_cap;
static uint64_t g_cnt_vram, g_bytes_vram;
static uint64_t g_cnt_bar1_ok, g_bytes_bar1_ok, g_cnt_bar1_fail;
static uint64_t g_cnt_gart_local_map, g_bytes_gart_local_map;
static uint64_t g_cnt_gart_explicit, g_bytes_gart_explicit;

static void diag_va_add(uint64_t addr, uint64_t size, uint8_t loc) {
   pthread_mutex_lock(&g_diag_lock);
   if (g_diag_va_cnt == g_diag_va_cap) {
      size_t ncap = g_diag_va_cap ? g_diag_va_cap * 2 : 1024;
      struct diag_va_entry *np = realloc(g_diag_vas, ncap * sizeof(*np));
      if (np) { g_diag_vas = np; g_diag_va_cap = ncap; }
   }
   if (g_diag_va_cnt < g_diag_va_cap) {
      g_diag_vas[g_diag_va_cnt++] = (struct diag_va_entry){ addr, size, loc };
   }
   pthread_mutex_unlock(&g_diag_lock);
}

static void diag_va_del(uint64_t addr) {
   pthread_mutex_lock(&g_diag_lock);
   for (size_t i = 0; i < g_diag_va_cnt; i++) {
      if (g_diag_vas[i].addr == addr) {
         g_diag_vas[i] = g_diag_vas[--g_diag_va_cnt];
         break;
      }
   }
   pthread_mutex_unlock(&g_diag_lock);
}

const char *nvkmd_nvgpu_classify_va(struct nvkmd_dev *dev, uint64_t va) {
   (void)dev;
   if (!diag_depth_mem_on() || va == 0) return "-";
   const char *res = "?";
   pthread_mutex_lock(&g_diag_lock);
   for (size_t i = 0; i < g_diag_va_cnt; i++) {
      if (va >= g_diag_vas[i].addr && va < g_diag_vas[i].addr + g_diag_vas[i].size) {
         res = g_diag_vas[i].loc == 0 ? "VRAM" :
               g_diag_vas[i].loc == 1 ? "BAR1" :
               g_diag_vas[i].loc == 3 ? "GART-C" : "GART-U";
         break;
      }
   }
   pthread_mutex_unlock(&g_diag_lock);
   return res;
}

void nvkmd_nvgpu_diag_dump_mem(const char *tag) {
   if (!diag_depth_mem_on()) return;
   pthread_mutex_lock(&g_diag_lock);
   fprintf(stderr,
           "[mem-diag:%s] vram=%llu(%.1fMB) bar1_ok=%llu(%.1fMB) bar1_fail=%llu "
           "gart_from_local_map=%llu(%.1fMB) gart_explicit=%llu(%.1fMB) live_vas=%zu\n",
           tag,
           (unsigned long long)g_cnt_vram, g_bytes_vram / (1024.0 * 1024.0),
           (unsigned long long)g_cnt_bar1_ok, g_bytes_bar1_ok / (1024.0 * 1024.0),
           (unsigned long long)g_cnt_bar1_fail,
           (unsigned long long)g_cnt_gart_local_map, g_bytes_gart_local_map / (1024.0 * 1024.0),
           (unsigned long long)g_cnt_gart_explicit, g_bytes_gart_explicit / (1024.0 * 1024.0),
           g_diag_va_cnt);
   fflush(stderr);
   pthread_mutex_unlock(&g_diag_lock);
}

VkResult
nvkmd_nvgpu_alloc_mem(struct nvkmd_dev *dev,
                      struct vk_object_base *log_obj,
                      uint64_t size_B, uint64_t align_B,
                      enum nvkmd_mem_flags flags,
                      struct nvkmd_mem **mem_out)
{
   return nvkmd_nvgpu_alloc_tiled_mem(dev, log_obj, size_B, align_B,
                                      0 /* pte_kind */, 0 /* tile_mode */,
                                      flags, mem_out);
}

VkResult
nvkmd_nvgpu_alloc_tiled_mem(struct nvkmd_dev *_dev,
                            struct vk_object_base *log_obj,
                            uint64_t size_B, uint64_t align_B,
                            uint8_t pte_kind, uint16_t tile_mode,
                            enum nvkmd_mem_flags flags,
                            struct nvkmd_mem **mem_out)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);
   VkResult result;

   assert(util_bitcount(flags & (NVKMD_MEM_LOCAL |
                                 NVKMD_MEM_GART |
                                 NVKMD_MEM_VRAM)) == 1);

   assert(util_is_power_of_two_or_zero64(align_B));
   align_B = MAX2(align_B, dev->base.pdev->bind_align_B);
   size_B = align64(size_B, align_B);

   /* A mappable VRAM request consumes the dedicated WC heap. Never
    * silently charge a BAR allocation to the pinned system heap. */
   bool want_bar1 = (flags & NVKMD_MEM_VRAM) != 0 &&
                    (flags & NVKMD_MEM_CAN_MAP) != 0 &&
                    (flags & NVKMD_MEM_GART) == 0 &&
                    (flags & NVKMD_MEM_SHARED) == 0 &&
                    (dev->base.pdev->debug_flags & NVK_DEBUG_FORCE_GART) == 0;
   bool use_gart = (flags & NVKMD_MEM_GART) != 0 ||
                   (flags & NVKMD_MEM_CAN_MAP) != 0 ||
                   (dev->base.pdev->debug_flags & NVK_DEBUG_FORCE_GART) != 0;

   /* Capture caller intent BEFORE forcing NVKMD_MEM_COHERENT so internal
    * event_heap (LOCAL|COHERENT) stays uncached while shader-read local+map
    * pools (images/samplers/descriptors/upload) get GPU L2 caching. */
   const bool caller_coherent = (flags & NVKMD_MEM_COHERENT) != 0;

   /* Discrete GPU maps are coherent (DART sysmem is uncached PCF=0x19 or L2-cached PCF=0x18; BAR1 is WC). */
   flags |= NVKMD_MEM_COHERENT;

   /* Align all >= 2 MB VRAM and BAR1 allocations to 2 MB so both phys_or_iova and
    * GPU VA hit the 2 MB PD0 huge-page fast path in nvgpu_mmu_map_ex()
    * (any < 2 MB remainder tail is mapped with 4 KB PTEs without inflating size_B). */
   if ((!use_gart || want_bar1) && size_B >= (2ULL << 20)) {
      align_B = MAX2(align_B, 2ULL << 20);
   }

   struct nvkmd_nvgpu_mem *mem = CALLOC_STRUCT(nvkmd_nvgpu_mem);
   if (mem == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   mem->pte_kind = pte_kind;
   mem->tile_mode = tile_mode;

   if (want_bar1 &&
       nvgpu_vk_alloc_bar1(dev->nvgpu, size_B, align_B,
                           &mem->phys_or_iova, &mem->gart_cpu_ptr) == 0) {
      mem->is_bar1 = true;
      mem->is_gart = false;
      use_gart = false;
   } else if ((flags & NVKMD_MEM_VRAM) && (flags & NVKMD_MEM_CAN_MAP) &&
              !(dev->base.pdev->debug_flags & NVK_DEBUG_FORCE_GART)) {
      if (diag_depth_mem_on()) {
         pthread_mutex_lock(&g_diag_lock);
         g_cnt_bar1_fail++;
         pthread_mutex_unlock(&g_diag_lock);
      }
      FREE(mem);
      return vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   } else if (use_gart) {
      mem->is_gart = true;
      mem->gart_cached = !(flags & NVKMD_MEM_SHARED) &&
                         ((flags & NVKMD_MEM_GART_CACHED) != 0 ||
                          ((flags & NVKMD_MEM_LOCAL) != 0 &&
                           (flags & NVKMD_MEM_CAN_MAP) != 0 &&
                           !caller_coherent));
      if (nvgpu_vk_alloc_gart(dev->nvgpu, size_B, align_B,
                              &mem->phys_or_iova, &mem->gart_cpu_ptr) != 0) {
         fprintf(stderr, "[nvk-mem] alloc_gart failed (size=%" PRIu64 " align=%" PRIu64 ")\n", size_B, align_B);
         FREE(mem);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "nvgpu_vk_alloc_gart(%" PRIu64 ") failed", size_B);
      }
   } else {
      mem->is_gart = false;
      if (nvgpu_vk_alloc_vram(dev->nvgpu, size_B, align_B,
                              &mem->phys_or_iova) != 0) {
         fprintf(stderr, "[nvk-mem] alloc_vram failed (size=%" PRIu64 " align=%" PRIu64 ")\n", size_B, align_B);
         FREE(mem);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "nvgpu_vk_alloc_vram(%" PRIu64 ") failed", size_B);
      }
   }

   nvkmd_mem_init(&dev->base, &mem->base, &nvkmd_nvgpu_mem_ops,
                  flags, size_B, dev->base.pdev->bind_align_B);

   enum nvkmd_va_flags va_flags = mem->is_gart ? NVKMD_VA_GART : 0;
   result = nvkmd_dev_alloc_va(&dev->base, log_obj,
                               va_flags, pte_kind,
                               size_B, align_B,
                               0 /* fixed_addr */,
                               &mem->base.va);
   if (result != VK_SUCCESS)
      goto fail_phys;

   result = nvkmd_va_bind_mem(mem->base.va, log_obj, 0 /* va_offset_B */,
                              &mem->base, 0 /* mem_offset_B */, size_B);
   if (result != VK_SUCCESS)
      goto fail_va;

   if (diag_depth_mem_on()) {
      uint8_t loc = mem->is_bar1 ? 1 : (mem->is_gart ? (mem->gart_cached ? 3 : 2) : 0);
      diag_va_add(mem->base.va->addr, size_B, loc);
      pthread_mutex_lock(&g_diag_lock);
      if (mem->is_bar1) {
         g_cnt_bar1_ok++; g_bytes_bar1_ok += size_B;
      } else if (mem->is_gart) {
         if ((flags & NVKMD_MEM_LOCAL) && (flags & NVKMD_MEM_CAN_MAP)) {
            g_cnt_gart_local_map++; g_bytes_gart_local_map += size_B;
         } else {
            g_cnt_gart_explicit++; g_bytes_gart_explicit += size_B;
         }
      } else {
         g_cnt_vram++; g_bytes_vram += size_B;
      }
      pthread_mutex_unlock(&g_diag_lock);
   }

   *mem_out = &mem->base;
   return VK_SUCCESS;

fail_va:
   if (diag_depth_mem_on() && mem->base.va)
      diag_va_del(mem->base.va->addr);
   nvkmd_va_free(mem->base.va);
fail_phys:
   if (mem->is_bar1)
      nvgpu_vk_free_bar1(dev->nvgpu, mem->phys_or_iova, size_B);
   else if (mem->is_gart)
      nvgpu_vk_free_gart(dev->nvgpu, mem->phys_or_iova, size_B);
   else
      nvgpu_vk_free_vram(dev->nvgpu, mem->phys_or_iova, size_B);
   FREE(mem);
   return result;
}

VkResult
nvkmd_nvgpu_import_dma_buf(struct nvkmd_dev *_dev,
                           struct vk_object_base *log_obj,
                           int fd, uint64_t va_align_B,
                           struct nvkmd_mem **mem_out)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);
   NVGPUVkImportedMem imp;
   if (nvgpu_vk_mem_import_fd(dev->nvgpu, fd, &imp) != 0)
      return vk_error(log_obj, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   struct nvkmd_nvgpu_mem *mem = CALLOC_STRUCT(nvkmd_nvgpu_mem);
   if (mem == NULL) {
      nvgpu_vk_mem_release_imported(dev->nvgpu, &imp);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint64_t align_B = MAX2(va_align_B, dev->base.pdev->bind_align_B);
   uint64_t size_B = align64(imp.size, align_B);

   mem->is_gart = imp.is_gart;
   mem->is_bar1 = false;
   mem->gart_cached = false;
   mem->imported_export_id = imp.export_id;
   mem->phys_or_iova = imp.phys_or_iova;
   mem->gart_cpu_ptr = imp.cpu_ptr;

   enum nvkmd_mem_flags flags = NVKMD_MEM_SHARED | NVKMD_MEM_COHERENT |
                                (imp.is_gart ? (NVKMD_MEM_GART | NVKMD_MEM_CAN_MAP) : NVKMD_MEM_VRAM);
   nvkmd_mem_init(&dev->base, &mem->base, &nvkmd_nvgpu_mem_ops,
                  flags, size_B, dev->base.pdev->bind_align_B);

   enum nvkmd_va_flags va_flags = imp.is_gart ? NVKMD_VA_GART : 0;
   VkResult result = nvkmd_dev_alloc_va(&dev->base, log_obj,
                                        va_flags, 0 /* pte_kind */,
                                        size_B, align_B, 0, &mem->base.va);
   if (result != VK_SUCCESS) {
      nvgpu_vk_mem_release_imported(dev->nvgpu, &imp);
      FREE(mem);
      return result;
   }

   result = nvkmd_va_bind_mem(mem->base.va, log_obj, 0, &mem->base, 0, size_B);
   if (result != VK_SUCCESS) {
      if (diag_depth_mem_on() && mem->base.va)
      diag_va_del(mem->base.va->addr);
   nvkmd_va_free(mem->base.va);
      nvgpu_vk_mem_release_imported(dev->nvgpu, &imp);
      FREE(mem);
      return result;
   }

   if (diag_depth_mem_on()) {
      uint8_t loc = mem->is_bar1 ? 1 : (mem->is_gart ? (mem->gart_cached ? 3 : 2) : 0);
      diag_va_add(mem->base.va->addr, size_B, loc);
      pthread_mutex_lock(&g_diag_lock);
      if (mem->is_bar1) {
         g_cnt_bar1_ok++; g_bytes_bar1_ok += size_B;
      } else if (mem->is_gart) {
         if ((flags & NVKMD_MEM_LOCAL) && (flags & NVKMD_MEM_CAN_MAP)) {
            g_cnt_gart_local_map++; g_bytes_gart_local_map += size_B;
         } else {
            g_cnt_gart_explicit++; g_bytes_gart_explicit += size_B;
         }
      } else {
         g_cnt_vram++; g_bytes_vram += size_B;
      }
      pthread_mutex_unlock(&g_diag_lock);
   }

   *mem_out = &mem->base;
   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_mem_free(struct nvkmd_mem *_mem)
{
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_mem->dev);

   if (diag_depth_mem_on() && mem->base.va)
      diag_va_del(mem->base.va->addr);
   nvkmd_va_free(mem->base.va);
   if (mem->imported_export_id != 0) {
      NVGPUVkImportedMem imp = { .export_id = mem->imported_export_id };
      nvgpu_vk_mem_release_imported(dev->nvgpu, &imp);
   } else if (mem->is_bar1) {
      nvgpu_vk_free_bar1(dev->nvgpu, mem->phys_or_iova, mem->base.size_B);
   } else if (mem->is_gart) {
      nvgpu_vk_free_gart(dev->nvgpu, mem->phys_or_iova, mem->base.size_B);
   } else {
      nvgpu_vk_free_vram(dev->nvgpu, mem->phys_or_iova, mem->base.size_B);
   }

   FREE(mem);
}

static VkResult
nvkmd_nvgpu_mem_map(struct nvkmd_mem *_mem,
                    struct vk_object_base *log_obj,
                    enum nvkmd_mem_map_flags map_flags,
                    void *fixed_addr,
                    void **map_out)
{
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);

   if ((!mem->is_gart && !mem->is_bar1) || !mem->gart_cpu_ptr)
      return vk_error(log_obj, VK_ERROR_MEMORY_MAP_FAILED);

   /* Fast path for internal NVK kernel mappings and non-placed WC BAR1 mappings */
   if (!(map_flags & (NVKMD_MEM_MAP_FIXED | NVKMD_MEM_MAP_CLIENT)) ||
       (mem->is_bar1 && !(map_flags & NVKMD_MEM_MAP_FIXED))) {
      *map_out = mem->gart_cpu_ptr;
      return VK_SUCCESS;
   }

#ifdef __APPLE__
   /* Client vkMapMemory / VK_EXT_map_memory_placed: create a zero-copy coherent
    * Mach VM alias over the DART slab so placed maps and UNMAP_RESERVE overmaps
    * work cleanly without ever disturbing the underlying persistent DART mapping. */
   mach_vm_address_t dst = (map_flags & NVKMD_MEM_MAP_FIXED)
                              ? (mach_vm_address_t)(uintptr_t)fixed_addr
                              : 0;
   int vm_flags = (map_flags & NVKMD_MEM_MAP_FIXED)
                     ? (VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE)
                     : VM_FLAGS_ANYWHERE;
   vm_prot_t cur_prot = VM_PROT_NONE;
   vm_prot_t max_prot = VM_PROT_NONE;
   kern_return_t kr = mach_vm_remap(mach_task_self(),
                                    &dst,
                                    (mach_vm_size_t)mem->base.size_B,
                                    0 /* mask */,
                                    vm_flags,
                                    mach_task_self(),
                                    (mach_vm_address_t)(uintptr_t)mem->gart_cpu_ptr,
                                    FALSE /* copy=FALSE -> shared physical DART pages */,
                                    &cur_prot,
                                    &max_prot,
                                    VM_INHERIT_NONE);
   if (kr == KERN_SUCCESS) {
      *map_out = (void *)(uintptr_t)dst;
      return VK_SUCCESS;
   }
   if (map_flags & NVKMD_MEM_MAP_FIXED) {
      return vk_errorf(log_obj, VK_ERROR_MEMORY_MAP_FAILED,
                       "mach_vm_remap(FIXED %p, size=%" PRIu64 ") failed: kr=%d",
                       fixed_addr, mem->base.size_B, (int)kr);
   }
#else
   if (map_flags & NVKMD_MEM_MAP_FIXED)
      return vk_error(log_obj, VK_ERROR_MEMORY_MAP_FAILED);
#endif

   *map_out = mem->gart_cpu_ptr;
   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_mem_unmap(struct nvkmd_mem *_mem,
                      enum nvkmd_mem_map_flags flags,
                      void *map)
{
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   (void)flags;

   /* Unmap Mach VM alias if distinct from the persistent DART slab mapping. */
   if (map && map != mem->gart_cpu_ptr) {
      munmap(map, mem->base.size_B);
   }
}

static VkResult
nvkmd_nvgpu_mem_overmap(struct nvkmd_mem *_mem,
                        struct vk_object_base *log_obj,
                        enum nvkmd_mem_map_flags flags,
                        void *map)
{
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   (void)flags;

   if (!map || map == mem->gart_cpu_ptr)
      return vk_error(log_obj, VK_ERROR_MEMORY_MAP_FAILED);

   void *new_map = mmap(map, mem->base.size_B, PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
   if (new_map == MAP_FAILED) {
      return vk_errorf(log_obj, VK_ERROR_MEMORY_MAP_FAILED,
                       "Failed to overmap %p with PROT_NONE", map);
   }
   assert(new_map == map);
   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_mem_sync_to_gpu(struct nvkmd_mem *_mem,
                            uint64_t offset_B, uint64_t range_B)
{
   (void)_mem;
   (void)offset_B;
   (void)range_B;
   __sync_synchronize();
}

static void
nvkmd_nvgpu_mem_sync_from_gpu(struct nvkmd_mem *_mem,
                              uint64_t offset_B, uint64_t range_B)
{
   (void)_mem;
   (void)offset_B;
   (void)range_B;
   __sync_synchronize();
}

static VkResult
nvkmd_nvgpu_mem_export_dma_buf(struct nvkmd_mem *_mem,
                               struct vk_object_base *log_obj,
                               int *fd_out)
{
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_mem->dev);

   if (nvgpu_vk_mem_export_fd(dev->nvgpu, mem->phys_or_iova, mem->base.size_B,
                              mem->is_gart, fd_out) != 0) {
      return vk_error(log_obj, VK_ERROR_TOO_MANY_OBJECTS);
   }
   return VK_SUCCESS;
}

static uint32_t
nvkmd_nvgpu_mem_log_handle(struct nvkmd_mem *_mem)
{
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   return (uint32_t)(mem->phys_or_iova >> 12);
}

const struct nvkmd_mem_ops nvkmd_nvgpu_mem_ops = {
   .free = nvkmd_nvgpu_mem_free,
   .map = nvkmd_nvgpu_mem_map,
   .unmap = nvkmd_nvgpu_mem_unmap,
   .overmap = nvkmd_nvgpu_mem_overmap,
   .sync_to_gpu = nvkmd_nvgpu_mem_sync_to_gpu,
   .sync_from_gpu = nvkmd_nvgpu_mem_sync_from_gpu,
   .export_dma_buf = nvkmd_nvgpu_mem_export_dma_buf,
   .log_handle = nvkmd_nvgpu_mem_log_handle,
};
