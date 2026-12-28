/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef NVKMD_NVGPU_H
#define NVKMD_NVGPU_H 1

#include "../nvkmd.h"
#include "util/u_dynarray.h"
#include "util/u_memory.h"
#include "util/vma.h"
#include "vk_sync.h"
#include "vk_sync_binary.h"

#include "nvgpu_vk.h"
#include <pthread.h>

/* Keep NVK GPU VAs in [4 GB .. 960 GB):
 *  - Completely disjoint from libnvgpu_compute internal VAs (256 MB .. 512 MB)
 *  - Strictly < 1 TB (40-bit), fitting natively in NVCA6F GPFIFO GET_HI[7:0] */
#define NVKMD_NVGPU_HEAP_START        (4ULL << 30)   /*   4 GB */
#define NVKMD_NVGPU_HEAP_END          (512ULL << 30) /* 512 GB */
#define NVKMD_NVGPU_REPLAY_HEAP_START (512ULL << 30) /* 512 GB */
#define NVKMD_NVGPU_REPLAY_HEAP_END   (960ULL << 30) /* 960 GB */

struct nvkmd_nvgpu_pdev {
   struct nvkmd_pdev base;

   struct vk_sync_type timeline_sync_type;
   struct vk_sync_binary_type binary_sync_type;
   const struct vk_sync_type *sync_types[3];
};

NVKMD_DECL_SUBCLASS(pdev, nvgpu);

#define NVKMD_NVGPU_VA_CACHE_MAX       16384U
#define NVKMD_NVGPU_VA_CACHE_HT_SIZE   32768U
#define NVKMD_NVGPU_VA_CACHE_MAX_BYTES (32ULL << 30)

struct nvkmd_nvgpu_va_cache_entry {
   uint64_t va_addr;
   uint64_t phys_or_iova;
   uint64_t size_B;
   enum nvkmd_va_flags flags;
   uint8_t pte_kind;
   uint8_t gart_cache_mode;
   bool is_gart;
   bool from_small_heap;
   bool in_use;
   uint32_t hash_bucket;
   int32_t lru_prev;
   int32_t lru_next;
   int32_t hash_prev;
   int32_t hash_next;
   uint64_t lru_seq;
};

/* All logical devices sharing a broker connection see the same GPU VA
 * space. Keep allocation and replay reservations in a common domain. */
struct nvkmd_nvgpu_domain {
   NVGPUContext *ctx;
   uint32_t refs;
   simple_mtx_t heap_mutex;
   struct util_vma_heap small_heap;
   uint64_t small_start;
   uint64_t small_end;
   struct util_vma_heap heap;
   struct util_vma_heap replay_heap;
   uint64_t replay_start;
   uint64_t replay_end;

   /* Bounded O(1) hash+LRU cache of mapped placed-image VAs to avoid per-frame MMU/TLB churn */
   simple_mtx_t va_cache_lock;
   bool va_cache_inited;
   struct nvkmd_nvgpu_va_cache_entry va_cache[NVKMD_NVGPU_VA_CACHE_MAX];
   int32_t va_cache_ht[NVKMD_NVGPU_VA_CACHE_HT_SIZE];
   int32_t va_cache_lru_head; /* MRU */
   int32_t va_cache_lru_tail; /* LRU */
   int32_t va_cache_free_head;
   uint32_t va_cache_cnt;
   uint64_t va_cache_bytes;
   uint64_t va_cache_seq;
   uint64_t va_cache_hits;
   uint64_t va_cache_misses;
   uint64_t va_cache_evicts;
};

struct nvkmd_nvgpu_mem;
typedef struct nvk_shadow_ext_meta *(*nvkmd_nvgpu_ext_promo_attach_fn)(
   struct nvkmd_dev *dev, struct nvkmd_nvgpu_mem *mem,
   uint32_t num_chunks, uint32_t dirty_words, uint32_t *slot_out);
typedef void (*nvkmd_nvgpu_ext_promo_detach_fn)(
   struct nvkmd_dev *dev, struct nvkmd_nvgpu_mem *mem,
   uint32_t slot, bool is_free);

struct nvkmd_nvgpu_dev {
   struct nvkmd_dev base;
   NVGPUContext *nvgpu;
   struct nvkmd_nvgpu_domain *domain;
   nvkmd_nvgpu_ext_promo_attach_fn ext_promo_attach_fn;
   nvkmd_nvgpu_ext_promo_detach_fn ext_promo_detach_fn;
};

NVKMD_DECL_SUBCLASS(dev, nvgpu);

struct nvkmd_nvgpu_mem {
   struct nvkmd_mem base;

   bool is_gart;
   bool is_bar1;
   bool bar1_shadowed;
   bool is_vram_shadow;
   uint8_t gart_cache_mode;
   uint64_t imported_export_id; /* Non-zero if imported via VK_KHR_external_memory_fd */
   uint64_t phys_or_iova;
   void *gart_cpu_ptr;
   void *bar1_wc_ptr;
   uint8_t pte_kind;
   uint16_t tile_mode;

   /* VRAM-backed host-shadowed HOST_VISIBLE overflow state (is_vram_shadow == true) */
   struct list_head shadow_link;
   struct list_head gart_diag_link;
   bool gart_diag_linked;
   uint8_t alloc_obj_type;
   pthread_mutex_t shadow_lock;
   void *shadow_client_map;      /* Active client Mach VM alias tracked via PROT_READ traps */
   uint64_t *shadow_dirty_bits;  /* 1 bit per NVK_VRAM_SHADOW_CHUNK_B (64 KB) chunk */
   uint32_t shadow_num_chunks;
   uint32_t shadow_dirty_words;
   uint32_t shadow_dirty_count;
   void *shadow_ref_ptr;         /* MAP_PRIVATE|MAP_ANON last-uploaded snapshot for 4 KB hot-chunk diffing */
   uint64_t *shadow_hot_bits;    /* 1 bit per 64 KB chunk left PROT_READ|PROT_WRITE (zero-trap hot set) */
   uint64_t *shadow_synced_bits; /* 1 bit per 64 KB chunk known initialized in VRAM */
   uint16_t *shadow_hot_idle;    /* Consecutive syncs with 0 changed bytes per chunk */
   uint32_t shadow_hot_count;    /* Popcount of shadow_hot_bits */
   bool shadow_vram_zeroed;      /* True once GPU fill(0) initialized VRAM to match zeroed shadow_ref_ptr */
   int shadow_shm_fd;            /* Unlinked POSIX shm FD for cross-process thunk sharing (-1 if anon) */
   uint64_t shadow_shm_total_B;  /* Total bytes of shm segment (data_aligned + meta_aligned) */
   uint64_t shadow_ext_meta_off; /* Byte offset of struct nvk_shadow_ext_meta in shm segment */
   void *gart_client_map;          /* Active client Mach VM alias for GART buffer (eligible for promotion) */
   uint32_t gart_client_map_count; /* Number of active client maps (>1 disables in-place promotion) */
   uint64_t promoted_gart_iova;    /* Non-zero if promoted in place from GART (freed on mem_free, NOT munmapped) */
   uint32_t promo_fault_count;     /* Post-promotion PROT_READ write faults */
   uint32_t promo_dirty_submits;   /* Post-promotion submits with dirty chunks */
   uint64_t promo_uploaded_bytes;  /* Post-promotion dirty shadow bytes uploaded */
   bool promo_demote_queued;       /* Queued for in-place demotion back to GART_RO */
   bool is_quiet_promoted;         /* Promoted via write-quiet probe budget */
   bool use_active_cooldown;       /* Opt-in active ring hot-window cooldown + diff */
   struct nvk_shadow_ext_meta *shadow_ext_meta_ptr; /* External promo-table dirty bitmap (nvk-vkd) */
   uint32_t promo_tbl_slot;        /* Slot index in nvk_vkd_promo_table (UINT32_MAX if none) */
   bool shadow_ext_from_promo_tbl; /* True if shadow_ext_meta_ptr points into promo table */
};

#define NVK_SHADOW_EXT_META_MAGIC 0x4E565348U /* "NVSH" */
struct nvk_shadow_ext_meta {
   uint32_t magic;
   uint32_t num_chunks;
   uint32_t dirty_words;
   uint32_t has_dirty;
   uint64_t dirty_bits[];
};

NVKMD_DECL_SUBCLASS(mem, nvgpu);

struct nvkmd_nvgpu_va {
   struct nvkmd_va base;
   bool from_small_heap;
   bool cache_eligible;
   bool bound_is_gart;
   uint8_t bound_gart_cache_mode;
   uint64_t bound_phys_or_iova;
};

NVKMD_DECL_SUBCLASS(va, nvgpu);

struct nvkmd_nvgpu_sync {
   struct vk_sync base;
   NVGPUVkSem sem;
};

struct nvkmd_nvgpu_exec_ctx {
   struct nvkmd_ctx base;

   NVGPUVkChannel *chan;
   NVGPUVkSem idle_sem;
   bool has_idle_sem;
   bool had_exec;
   uint64_t idle_seq;
   struct util_dynarray req_waits;   /* NVGPUVkSemOp */
   struct util_dynarray req_execs;   /* NVGPUGpfifoEntry */
   struct util_dynarray req_signals; /* NVGPUVkSemOp */
};

NVKMD_DECL_SUBCLASS(ctx, nvgpu_exec);

struct nvkmd_nvgpu_bind_job {
   struct nvkmd_nvgpu_bind_job *next;
   NVGPUVkSemOp *waits;
   uint32_t wait_count;
   struct nvkmd_ctx_bind *binds;
   uint32_t bind_count;
   NVGPUVkSemOp *signals;
   uint32_t signal_count;
};

struct nvkmd_nvgpu_bind_ctx {
   struct nvkmd_ctx base;

   struct util_dynarray req_waits;   /* NVGPUVkSemOp */
   struct util_dynarray req_binds;   /* struct nvkmd_ctx_bind */
   struct util_dynarray req_signals; /* NVGPUVkSemOp */

   /* Dedicated async VM_BIND worker thread (avoids stalling render thread on GPU waits) */
   pthread_mutex_t queue_lock;
   pthread_cond_t queue_cond;
   pthread_cond_t idle_cond;
   pthread_t worker_thread;
   bool worker_started;
   bool worker_stop;
   bool worker_busy;
   VkResult async_error;
   struct nvkmd_nvgpu_bind_job *job_head;
   struct nvkmd_nvgpu_bind_job *job_tail;
};

NVKMD_DECL_SUBCLASS(ctx, nvgpu_bind);

extern const struct nvkmd_pdev_ops nvkmd_nvgpu_pdev_ops;
extern const struct nvkmd_dev_ops nvkmd_nvgpu_dev_ops;
extern const struct nvkmd_mem_ops nvkmd_nvgpu_mem_ops;
extern const struct nvkmd_va_ops nvkmd_nvgpu_va_ops;
extern const struct nvkmd_ctx_ops nvkmd_nvgpu_exec_ctx_ops;
extern const struct nvkmd_ctx_ops nvkmd_nvgpu_bind_ctx_ops;

VkResult nvkmd_nvgpu_try_create_pdev(struct vk_object_base *log_obj,
                                     enum nvk_debug debug_flags,
                                     struct nvkmd_pdev **pdev_out);

VkResult nvkmd_nvgpu_create_dev(struct nvkmd_pdev *pdev,
                                struct vk_object_base *log_obj,
                                struct nvkmd_dev **dev_out);

VkResult nvkmd_nvgpu_alloc_mem(struct nvkmd_dev *dev,
                               struct vk_object_base *log_obj,
                               uint64_t size_B, uint64_t align_B,
                               enum nvkmd_mem_flags flags,
                               struct nvkmd_mem **mem_out);

VkResult nvkmd_nvgpu_alloc_tiled_mem(struct nvkmd_dev *dev,
                                     struct vk_object_base *log_obj,
                                     uint64_t size_B, uint64_t align_B,
                                     uint8_t pte_kind, uint16_t tile_mode,
                                     enum nvkmd_mem_flags flags,
                                     struct nvkmd_mem **mem_out);

VkResult nvkmd_nvgpu_import_dma_buf(struct nvkmd_dev *dev,
                                    struct vk_object_base *log_obj,
                                    int fd, uint64_t va_align_B,
                                    struct nvkmd_mem **mem_out);

VkResult nvkmd_nvgpu_alloc_va(struct nvkmd_dev *dev,
                              struct vk_object_base *log_obj,
                              enum nvkmd_va_flags flags, uint8_t pte_kind,
                              uint64_t size_B, uint64_t align_B,
                              uint64_t fixed_addr, struct nvkmd_va **va_out);

bool nvkmd_nvgpu_va_cache_acquire(struct nvkmd_dev *dev,
                                  enum nvkmd_va_flags flags, uint8_t pte_kind,
                                  uint64_t size_B, uint64_t align_B,
                                  struct nvkmd_mem *mem, uint64_t mem_offset_B,
                                  struct nvkmd_va **va_out);

void nvkmd_nvgpu_va_cache_evict_phys(struct nvkmd_nvgpu_dev *dev,
                                     uint64_t phys_start, uint64_t size_B,
                                     bool is_gart);

void nvkmd_nvgpu_va_cache_flush_all(struct nvkmd_nvgpu_dev *dev);

void nvkmd_nvgpu_va_cache_dump_stats(void);

VkResult nvkmd_nvgpu_create_ctx(struct nvkmd_dev *dev,
                                struct vk_object_base *log_obj,
                                enum nvkmd_engines engines,
                                struct nvkmd_ctx **ctx_out);

VkResult nvkmd_nvgpu_ctx_wait_idle_timeout(struct nvkmd_ctx *ctx,
                                           uint32_t timeout_ms);

struct vk_sync_type nvkmd_nvgpu_sync_get_type(void);
struct nvkmd_nvgpu_sync *nvkmd_nvgpu_sync_from_vk(struct vk_sync *sync);

/* Opt-in NVK_DIAG_DEPTH=1 residency & allocation diagnostics */
const char *nvkmd_nvgpu_classify_va(struct nvkmd_dev *dev, uint64_t va);
void nvkmd_nvgpu_diag_dump_mem(const char *tag);

void nvkmd_nvgpu_set_ext_promo_callbacks(struct nvkmd_dev *dev,
                                         nvkmd_nvgpu_ext_promo_attach_fn attach_fn,
                                         nvkmd_nvgpu_ext_promo_detach_fn detach_fn);

void nvkmd_nvgpu_ring_batch_begin(struct nvkmd_dev *dev);
void nvkmd_nvgpu_ring_batch_end(struct nvkmd_dev *dev);
uint32_t nvkmd_nvgpu_shadow_chunk_kb(void);

#endif /* NVKMD_NVGPU_H */
