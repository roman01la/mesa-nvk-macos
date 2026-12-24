/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvk_macos_host_bridge.h"

#include "nvk_descriptor_types.h"
#include "nvk_device.h"
#include "nvk_device_memory.h"
#include "nvk_image_view.h"
#include "nvk_instance.h"
#include "nvk_physical_device.h"
#include "nvk_sampler.h"
#include "nvkmd/nvgpu/nvkmd_nvgpu.h"
#include "vk_semaphore.h"

/* Must match NVGPU_VK_IRQ_EPOCH_OFFSET in nvgpu_broker_proto.h */
#define NVK_NVGPU_IRQ_EPOCH_OFFSET (1048576U - 64U)

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <string.h>
#include <unistd.h>

#define NVK_BRIDGE_EXPORT __attribute__((visibility("default")))

/* Shared cross-process promotion table ABI (mirrors vk_thunk_proto.h). */
#define NVK_BRIDGE_PROMO_MAGIC     0x4E565052U /* "NVPR" */
#define NVK_BRIDGE_PROMO_MAX_SLOTS 63U
#define NVK_BRIDGE_PROMO_SHM_SIZE  (256U * 1024U)

struct nvk_bridge_promo_slot {
   uint32_t state; /* 0 = empty, 1 = promoted, 2 = demoted */
   uint32_t flags;
   uint64_t mem_handle;
   uint64_t va_addr;
   uint64_t size_B;
   struct nvk_shadow_ext_meta ext;
   uint64_t dirty_bits_storage[64];
   uint8_t  _pad[4096 - 32 - 16 - 512];
};

struct nvk_bridge_promo_table {
   uint32_t magic;
   uint32_t epoch;
   uint32_t slot_count;
   uint32_t _pad_hdr[1021];
   struct nvk_bridge_promo_slot slots[NVK_BRIDGE_PROMO_MAX_SLOTS];
};

_Static_assert(sizeof(struct nvk_bridge_promo_slot) == 4096, "promo slot size");
_Static_assert(sizeof(struct nvk_bridge_promo_table) == NVK_BRIDGE_PROMO_SHM_SIZE, "promo table size");

#define NVK_BRIDGE_MEM_MAP_BUCKETS 1024U
struct nvk_bridge_mem_entry {
   struct nvkmd_nvgpu_mem *mem;
   uint64_t mem_handle;
   struct nvk_bridge_mem_entry *next;
};

struct nvk_bridge_promo_ctx {
   struct nvkmd_dev *dev;
   struct nvk_bridge_promo_table *tbl;
   struct nvk_bridge_mem_entry *buckets[NVK_BRIDGE_MEM_MAP_BUCKETS];
   struct nvk_bridge_promo_ctx *next;
};

static pthread_mutex_t g_bridge_promo_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct nvk_bridge_promo_ctx *g_bridge_promo_ctxs = NULL;

static inline uint32_t
bridge_mem_hash(const void *p)
{
   uint64_t x = (uint64_t)(uintptr_t)p;
   x ^= x >> 33;
   x *= 0xff51afd7ed558ccdULL;
   x ^= x >> 33;
   return (uint32_t)(x & (NVK_BRIDGE_MEM_MAP_BUCKETS - 1U));
}

static struct nvk_bridge_promo_ctx *
bridge_find_ctx_locked(struct nvkmd_dev *dev)
{
   for (struct nvk_bridge_promo_ctx *c = g_bridge_promo_ctxs; c; c = c->next) {
      if (c->dev == dev)
         return c;
   }
   return NULL;
}

static void
bridge_record_mem_handle(struct nvkmd_dev *dev, struct nvkmd_nvgpu_mem *mem,
                         uint64_t handle)
{
   pthread_mutex_lock(&g_bridge_promo_mtx);
   struct nvk_bridge_promo_ctx *c = bridge_find_ctx_locked(dev);
   if (c) {
      uint32_t b = bridge_mem_hash(mem);
      struct nvk_bridge_mem_entry *e = c->buckets[b];
      while (e && e->mem != mem)
         e = e->next;
      if (e) {
         e->mem_handle = handle;
      } else {
         e = calloc(1, sizeof(*e));
         if (e) {
            e->mem = mem;
            e->mem_handle = handle;
            e->next = c->buckets[b];
            c->buckets[b] = e;
         }
      }
   }
   pthread_mutex_unlock(&g_bridge_promo_mtx);
}

static struct nvk_shadow_ext_meta *
bridge_ext_promo_attach(struct nvkmd_dev *dev, struct nvkmd_nvgpu_mem *mem,
                        uint32_t num_chunks, uint32_t dirty_words,
                        uint32_t *slot_out)
{
   if (slot_out)
      *slot_out = UINT32_MAX;
   if (dirty_words > 64U)
      return NULL;

   struct nvk_shadow_ext_meta *ret = NULL;
   pthread_mutex_lock(&g_bridge_promo_mtx);
   struct nvk_bridge_promo_ctx *c = bridge_find_ctx_locked(dev);
   if (c && c->tbl) {
      uint32_t b = bridge_mem_hash(mem);
      struct nvk_bridge_mem_entry *e = c->buckets[b];
      while (e && e->mem != mem)
         e = e->next;
      if (e && e->mem_handle != 0ULL) {
         for (uint32_t i = 0; i < NVK_BRIDGE_PROMO_MAX_SLOTS; i++) {
            struct nvk_bridge_promo_slot *s = &c->tbl->slots[i];
            if (__atomic_load_n(&s->state, __ATOMIC_RELAXED) != 0U)
               continue;
            memset(s->dirty_bits_storage, 0, sizeof(s->dirty_bits_storage));
            s->mem_handle = e->mem_handle;
            s->va_addr = mem->base.va ? mem->base.va->addr : 0ULL;
            s->size_B = mem->base.size_B;
            s->flags = mem->is_quiet_promoted ? 1U : 0U;
            s->ext.magic = NVK_SHADOW_EXT_META_MAGIC;
            s->ext.num_chunks = num_chunks;
            s->ext.dirty_words = dirty_words;
            s->ext.has_dirty = 0U;
            __atomic_store_n(&s->state, 1U, __ATOMIC_RELEASE);
            __atomic_fetch_add(&c->tbl->epoch, 1U, __ATOMIC_RELEASE);
            if (slot_out)
               *slot_out = i;
            ret = &s->ext;
            break;
         }
      }
   }
   pthread_mutex_unlock(&g_bridge_promo_mtx);
   return ret;
}

static void
bridge_ext_promo_detach(struct nvkmd_dev *dev, struct nvkmd_nvgpu_mem *mem,
                        uint32_t slot, bool is_free)
{
   pthread_mutex_lock(&g_bridge_promo_mtx);
   struct nvk_bridge_promo_ctx *c = bridge_find_ctx_locked(dev);
   if (c) {
      if (c->tbl && slot < NVK_BRIDGE_PROMO_MAX_SLOTS) {
         struct nvk_bridge_promo_slot *s = &c->tbl->slots[slot];
         __atomic_store_n(&s->state, is_free ? 0U : 2U, __ATOMIC_RELEASE);
         if (is_free)
            s->mem_handle = 0ULL;
         __atomic_fetch_add(&c->tbl->epoch, 1U, __ATOMIC_RELEASE);
      }
      if (is_free && mem) {
         uint32_t b = bridge_mem_hash(mem);
         for (struct nvk_bridge_mem_entry **pp = &c->buckets[b]; *pp; pp = &(*pp)->next) {
            if ((*pp)->mem == mem) {
               struct nvk_bridge_mem_entry *dead = *pp;
               *pp = dead->next;
               free(dead);
               break;
            }
         }
      }
   }
   pthread_mutex_unlock(&g_bridge_promo_mtx);
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_device(VkDevice _device,
                              struct nvk_macos_device_bridge_info *out)
{
   if (!_device || !out)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const struct nvk_instance *instance = nvk_physical_device_instance(pdev);

   memset(out, 0, sizeof(*out));
   out->cls_eng3d = pdev->info.cls_eng3d;
   out->min_cbuf_alignment = nvk_min_cbuf_alignment(&pdev->info);
   out->min_ssbo_alignment = nvk_min_ssbo_alignment(instance);
   out->ssbo_bounds_check_alignment = NVK_SSBO_BOUNDS_CHECK_ALIGNMENT;
   out->max_cbuf_size = NVK_MAX_CBUF_SIZE;
   out->cbuf_mode = nvk_use_bindless_cbuf_2(&pdev->info) ? 2U :
                    (nvk_use_bindless_cbuf(&pdev->info) ? 1U : 0U);
   out->sampled_desc_size = sizeof(struct nvk_sampled_image_descriptor);
   out->storage_desc_size = sizeof(struct nvk_storage_image_descriptor);
   out->buffer_desc_size = sizeof(union nvk_buffer_descriptor);
   out->as_desc_size = sizeof(uint64_t);
   out->sem_irq_epoch_offset = NVK_NVGPU_IRQ_EPOCH_OFFSET;
   out->shadow_chunk_shift = 16U;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_mem(VkDevice _device, VkDeviceMemory _memory,
                           struct nvk_macos_mem_bridge_info *out,
                           bool want_fd, int *out_dup_fd)
{
   if (out_dup_fd)
      *out_dup_fd = -1;
   if (!_device || !_memory || !out)
      return -EINVAL;

   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_device_memory, dmem, _memory);
   memset(out, 0, sizeof(*out));

   if (!dmem->mem || dmem->mem->ops != &nvkmd_nvgpu_mem_ops)
      return -ENOTSUP;

   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(dmem->mem);
   out->size_B = mem->base.size_B;

   if (mem->is_vram_shadow && mem->shadow_shm_fd >= 0) {
      out->kind = NVK_MACOS_MEM_VRAM_SHADOW;
      out->shadow_shm_total_B = mem->shadow_shm_total_B;
      out->shadow_ext_meta_off = mem->shadow_ext_meta_off;
      out->shadow_num_chunks = mem->shadow_num_chunks;
      out->shadow_dirty_words = mem->shadow_dirty_words;
      if (want_fd && out_dup_fd) {
         int dfd = dup(mem->shadow_shm_fd);
         if (dfd < 0)
            return -errno;
         fcntl(dfd, F_SETFD, FD_CLOEXEC);
         *out_dup_fd = dfd;
      }
      return 0;
   }

   void *bar1_ptr = mem->bar1_wc_ptr ? mem->bar1_wc_ptr : mem->gart_cpu_ptr;
   if (!mem->is_vram_shadow && mem->is_bar1 && bar1_ptr) {
      uint64_t bar1_off = 0;
      int rc = nvgpu_vk_get_bar1_offset(nvdev->nvgpu, bar1_ptr, &bar1_off);
      if (rc != 0)
         return rc;
      out->kind = NVK_MACOS_MEM_BAR1;
      out->bar1_off = bar1_off;
      return 0;
   }

   if (mem->is_gart) {
      uint32_t slab_id = 0;
      uint64_t slab_off = 0, slab_size = 0;
      int rc = nvgpu_vk_export_gart_shm(nvdev->nvgpu, mem->phys_or_iova,
                                        &slab_id, &slab_off, &slab_size,
                                        want_fd ? out_dup_fd : NULL);
      if (rc != 0)
         return rc;
      bridge_record_mem_handle(dev->nvkmd, mem, (uint64_t)_memory);
      out->kind = NVK_MACOS_MEM_GART;
      out->slab_id = slab_id;
      out->slab_off = slab_off;
      out->slab_size = slab_size;
      return 0;
   }

   out->kind = NVK_MACOS_MEM_DEVICE_ONLY;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_image_view(VkDevice _device, VkImageView _view,
                                  struct nvk_macos_iview_bridge_info *out)
{
   (void)_device;
   if (!_view || !out)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_image_view, view, _view);
   memset(out, 0, sizeof(*out));
   out->plane_count = view->plane_count;
   for (uint8_t p = 0; p < view->plane_count && p < 3; p++)
      out->sampled_desc_index[p] = view->planes[p].sampled.desc_index;
   if (view->plane_count >= 1)
      out->storage_desc_index = view->planes[0].storage.desc_index;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_sampler(VkDevice _device, VkSampler _sampler,
                               struct nvk_macos_sampler_bridge_info *out)
{
   (void)_device;
   if (!_sampler || !out)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_sampler, sampler, _sampler);
   memset(out, 0, sizeof(*out));
   out->plane_count = sampler->plane_count;
   for (uint8_t p = 0; p < sampler->plane_count && p < 3; p++)
      out->desc_index[p] = sampler->planes[p].desc_index;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_query_semaphore(VkDevice _device, VkSemaphore _sem,
                                 uint32_t *out_sem_id)
{
   if (!_device || !_sem || !out_sem_id)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(vk_semaphore, sem, _sem);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   struct nvkmd_nvgpu_pdev *nvpdev = nvkmd_nvgpu_pdev(pdev->nvkmd);

   if (sem->permanent.type != &nvpdev->timeline_sync_type)
      return -ENOTSUP;
   const struct nvkmd_nvgpu_sync *ns =
      container_of(&sem->permanent, const struct nvkmd_nvgpu_sync, base);
   *out_sem_id = ns->sem.id;
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_dup_sem_pool(VkDevice _device, uint64_t *out_sem_size)
{
   if (!_device)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
   return nvgpu_vk_dup_sem_pool_fd(nvdev->nvgpu, out_sem_size);
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_pack_buffer_desc(VkDevice _device, VkDescriptorType type,
                                  uint64_t address, uint64_t range,
                                  void *out_16b, uint32_t *out_size)
{
   if (!_device || !out_16b)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   VkDeviceAddressRangeEXT ar = {
      .address = address,
      .size = address ? range : 0,
   };
   union nvk_buffer_descriptor desc;
   if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
      desc = nvk_ubo_descriptor(pdev, ar);
   else if (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
      desc = nvk_ssbo_descriptor(pdev, ar);
   else
      return -EINVAL;
   memcpy(out_16b, &desc, sizeof(desc));
   if (out_size)
      *out_size = sizeof(desc);
   return 0;
}

NVK_BRIDGE_EXPORT int
nvk_macos_bridge_register_promo_table(VkDevice _device,
                                      void *promo_tbl, uint32_t tbl_size)
{
   if (!_device)
      return -EINVAL;
   VK_FROM_HANDLE(nvk_device, dev, _device);
   if (!dev->nvkmd)
      return -EINVAL;

   pthread_mutex_lock(&g_bridge_promo_mtx);
   struct nvk_bridge_promo_ctx *c = bridge_find_ctx_locked(dev->nvkmd);
   if (!promo_tbl || tbl_size < NVK_BRIDGE_PROMO_SHM_SIZE) {
      nvkmd_nvgpu_set_ext_promo_callbacks(dev->nvkmd, NULL, NULL);
      if (c) {
         for (struct nvk_bridge_promo_ctx **pp = &g_bridge_promo_ctxs; *pp; pp = &(*pp)->next) {
            if (*pp == c) {
               *pp = c->next;
               break;
            }
         }
         for (uint32_t i = 0; i < NVK_BRIDGE_MEM_MAP_BUCKETS; i++) {
            struct nvk_bridge_mem_entry *e = c->buckets[i];
            while (e) {
               struct nvk_bridge_mem_entry *nx = e->next;
               free(e);
               e = nx;
            }
         }
         free(c);
      }
      pthread_mutex_unlock(&g_bridge_promo_mtx);
      return promo_tbl ? -EINVAL : 0;
   }

   if (!c) {
      c = calloc(1, sizeof(*c));
      if (!c) {
         pthread_mutex_unlock(&g_bridge_promo_mtx);
         return -ENOMEM;
      }
      c->dev = dev->nvkmd;
      c->next = g_bridge_promo_ctxs;
      g_bridge_promo_ctxs = c;
   }
   struct nvk_bridge_promo_table *tbl = (struct nvk_bridge_promo_table *)promo_tbl;
   memset(tbl, 0, sizeof(*tbl));
   tbl->magic = NVK_BRIDGE_PROMO_MAGIC;
   tbl->slot_count = NVK_BRIDGE_PROMO_MAX_SLOTS;
   tbl->epoch = 1U;
   c->tbl = tbl;
   nvkmd_nvgpu_set_ext_promo_callbacks(dev->nvkmd,
                                       bridge_ext_promo_attach,
                                       bridge_ext_promo_detach);
   pthread_mutex_unlock(&g_bridge_promo_mtx);
   return 0;
}

NVK_BRIDGE_EXPORT void
nvk_macos_bridge_record_bda_hint(VkDevice _device, uint64_t va, uint32_t weight)
{
   (void)_device;
   if (va != 0ULL && weight != 0U)
      nvkmd_nvgpu_record_bda_va(va, weight);
}
