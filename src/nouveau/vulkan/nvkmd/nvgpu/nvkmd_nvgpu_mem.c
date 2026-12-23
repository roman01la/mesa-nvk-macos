/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"

#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include "nvk_bar1_align_emu.h"
#endif

/* ============================================================================
 * VRAM-backed host-shadowed HOST_VISIBLE overflow (Apple Silicon DART bypass)
 *
 * Apple Silicon T8110 DART caps total pinned DMA-mapped sysmem at ~1.92 GB.
 * AAA DX12/UE5 titles allocate 2–6+ GB of D3D12_HEAP_TYPE_UPLOAD memory.
 * When enabled (default ON on macOS; kill-switch NVK_VRAM_SHADOW_GART=0),
 * non-shared, non-WSI, non-HOST_CACHED HOST_VISIBLE allocations overflow into
 * 12 GB GDDR7 VRAM backed by normal unpinned host RAM (MAP_SHARED|MAP_ANON).
 * Client mappings (including VK_EXT_map_memory_placed) are Mach VM aliases
 * armed PROT_READ; writes trap via a task-level Mach EXC_BAD_ACCESS thread,
 * mark 64 KB chunks dirty, flip them PROT_READ|PROT_WRITE, and flush dirty
 * chunks over COPY5 via nvk_upload_queue on vkQueueSubmit.
 * ============================================================================ */

#define NVK_VRAM_SHADOW_CHUNK_SHIFT 16u
#define NVK_VRAM_SHADOW_CHUNK_B     (1ULL << NVK_VRAM_SHADOW_CHUNK_SHIFT) /* 64 KiB */
#define NVK_VRAM_SHADOW_DIFF_BLOCK_B 4096ULL /* 4 KiB outer snapshot diff block */
#define NVK_VRAM_SHADOW_SUBBLOCK_B   1024ULL /* 1 KiB inner snapshot diff sub-block */
#define NVK_VRAM_SHADOW_SYNC_BATCH_B (16ULL << 20) /* Cap upload stream GART at <= 16 MiB */

static int s_vram_shadow_enabled = -1;
static int s_upload_to_vram_enabled = 0;
static int s_upload_opp_bar1 = 0;
static int64_t s_upload_bar1_reserve_B = -1;
static int s_shadow_export_shm = 0;
static int s_bar1_client_shadow = 0;
static int s_vram_shadow_trap_diff = 0;
static int s_shadow_bar1_write = 0;
static int s_auto_vram_promote = 0;
static uint64_t s_vb_promo_budget_B = 0;
static uint64_t s_vb_promo_reserve_B = 1024ULL << 20;
static uint32_t s_vb_promo_hits = 1024U;
static uint32_t s_vb_demote_submits = 0U;
static uint32_t s_vb_demote_faults = 24U;
static uint64_t s_vram_shadow_threshold_B = 0;
static uint64_t s_vram_shadow_min_size_B = 0;
static uint32_t s_vram_shadow_cooldown = 0u;
static uint32_t s_vram_shadow_fault_window = 8u;
static int s_vram_shadow_log = -1;

static void
vram_shadow_load_config(void)
{
   if (s_vram_shadow_enabled >= 0)
      return;
#ifdef __APPLE__
   const char *en = getenv("NVK_VRAM_SHADOW_GART");
   int enabled = 1;
   if (en && (en[0] == '0' || en[0] == 'n' || en[0] == 'N' || en[0] == 'f' || en[0] == 'F'))
      enabled = 0;

   const char *up_en = getenv("NVK_UPLOAD_TO_VRAM");
   int upload_to_vram = enabled ? 1 : 0;
   if (up_en && (up_en[0] == '0' || up_en[0] == 'n' || up_en[0] == 'N' || up_en[0] == 'f' || up_en[0] == 'F'))
      upload_to_vram = 0;

   const char *res_env = getenv("NVK_UPLOAD_BAR1_RESERVE_MB");
   int64_t bar1_reserve_B = -1;
   if (res_env && res_env[0] != '\0') {
      char *end = NULL;
      unsigned long long v = strtoull(res_env, &end, 10);
      if (end != res_env)
         bar1_reserve_B = (int64_t)(v << 20);
   }

   const char *opp_bar1_env = getenv("NVK_UPLOAD_OPP_BAR1");
   int opp_bar1 = (opp_bar1_env && opp_bar1_env[0] != '\0' && opp_bar1_env[0] != '0') ? 1 : 0;

   const char *shm_env = getenv("NVK_SHADOW_EXPORT_SHM");
   int export_shm = (shm_env && shm_env[0] != '\0' && shm_env[0] != '0') ? 1 : 0;

   const char *b1sh_env = getenv("NVK_BAR1_CLIENT_SHADOW");
   int bar1_client_shadow = enabled ? 1 : 0;
   if (b1sh_env && b1sh_env[0] != '\0') {
      if (b1sh_env[0] == '0' || b1sh_env[0] == 'n' || b1sh_env[0] == 'N' ||
          b1sh_env[0] == 'f' || b1sh_env[0] == 'F')
         bar1_client_shadow = 0;
      else
         bar1_client_shadow = 1;
   }

   const char *tdiff_env = getenv("NVK_VRAM_SHADOW_TRAP_DIFF");
   int trap_diff = enabled ? 1 : 0;
   if (tdiff_env && tdiff_env[0] != '\0') {
      if (tdiff_env[0] == '0' || tdiff_env[0] == 'n' || tdiff_env[0] == 'N' ||
          tdiff_env[0] == 'f' || tdiff_env[0] == 'F')
         trap_diff = 0;
      else
         trap_diff = 1;
   }

   /* Bulk CPU->BAR1 MMIO writes traverse Apple Silicon's USB4 CIO tunnel as
    * uncoalesced small TLPs (~120-160 MB/s ceiling), whereas COPY5 256B GPU
    * Bus-Master DMA sustains ~3 GB/s. Keep direct WC BAR1 writes opt-in. */
   const char *b1wr_env = getenv("NVK_SHADOW_BAR1_WRITE");
   int shadow_bar1_write = 0;
   if (b1wr_env && (b1wr_env[0] == '1' || b1wr_env[0] == 'y' || b1wr_env[0] == 'Y' ||
                    b1wr_env[0] == 't' || b1wr_env[0] == 'T'))
      shadow_bar1_write = 1;

   const char *ap_env = getenv("NVK_AUTO_VRAM_PROMOTE");
   int auto_promote = enabled ? 1 : 0;
   if (ap_env && (ap_env[0] == '0' || ap_env[0] == 'n' || ap_env[0] == 'N' ||
                  ap_env[0] == 'f' || ap_env[0] == 'F'))
      auto_promote = 0;

   const char *pb_env = getenv("NVK_VRAM_PROMOTE_BUDGET_MB");
   uint64_t promo_mb = 2048ULL; /* Covers 100% of 1,920 MiB DART GART budget */
   if (pb_env && pb_env[0] != '\0') {
      char *end = NULL;
      unsigned long long v = strtoull(pb_env, &end, 10);
      if (end != pb_env)
         promo_mb = MIN2((uint64_t)v, 8192ULL);
   }

   const char *pr_env = getenv("NVK_VRAM_PROMOTE_RESERVE_MB");
   uint64_t reserve_mb = 1024ULL;
   if (pr_env && pr_env[0] != '\0') {
      char *end = NULL;
      unsigned long long v = strtoull(pr_env, &end, 10);
      if (end != pr_env)
         reserve_mb = MIN2((uint64_t)v, 8192ULL);
   }

   const char *ph_env = getenv("NVK_VRAM_PROMOTE_HITS");
   uint32_t promo_hits = 1024U;
   if (ph_env && ph_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(ph_env, &end, 10);
      if (end != ph_env)
         promo_hits = (uint32_t)MAX2(v, 64UL);
   }

   const char *ds_env = getenv("NVK_VRAM_DEMOTE_SUBMITS");
   uint32_t demote_submits = 0U; /* Opt-in; 1024 VB/IB bind filter already excludes pure CB/staging rings */
   if (ds_env && ds_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(ds_env, &end, 10);
      if (end != ds_env)
         demote_submits = (uint32_t)MIN2(v, 65535UL);
   }

   const char *df_env = getenv("NVK_VRAM_DEMOTE_FAULTS_PER_SUBMIT");
   if (!df_env || df_env[0] == '\0')
      df_env = getenv("NVK_VRAM_DEMOTE_FAULTS");
   uint32_t demote_faults = 24U; /* Minimum average faults per dirty submit when demotion is enabled */
   if (df_env && df_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(df_env, &end, 10);
      if (end != df_env)
         demote_faults = (uint32_t)MIN2(v, 65535UL);
   }

   const char *thr = getenv("NVK_VRAM_SHADOW_THRESHOLD_MB");
   uint64_t thr_mb = 1024ULL; /* Default 1024 MiB: Apple DART overflow safeguard */
   if (thr && thr[0] != '\0') {
      char *end = NULL;
      unsigned long long v = strtoull(thr, &end, 10);
      if (end != thr)
         thr_mb = (uint64_t)v;
   }

   const char *min_kb_env = getenv("NVK_VRAM_SHADOW_MIN_SIZE_KB");
   uint64_t min_kb = 4096ULL; /* Default 4 MiB for overflow diversion */
   if (min_kb_env && min_kb_env[0] != '\0') {
      char *end = NULL;
      unsigned long long v = strtoull(min_kb_env, &end, 10);
      if (end != min_kb_env)
         min_kb = (uint64_t)v;
   }

   const char *cd_env = getenv("NVK_VRAM_SHADOW_COOLDOWN");
   uint32_t cd = 0u; /* Trap-only dirty chunks by default; avoids O(hot_ring) memcmp on multi-submit DX12 frames */
   if (cd_env && cd_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(cd_env, &end, 10);
      if (end != cd_env)
         cd = (uint32_t)MIN2(v, 65535UL);
   }

   const char *win_env = getenv("NVK_VRAM_SHADOW_FAULT_WINDOW");
   uint32_t win = 4u; /* 256 KiB aligned speculative fault window */
   if (win_env && win_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(win_env, &end, 10);
      if (end != win_env) {
         if (v < 1UL) v = 1UL;
         if (v > 16UL) v = 16UL;
         uint32_t pow2 = 1u;
         while ((pow2 << 1) <= (uint32_t)v)
            pow2 <<= 1;
         win = pow2;
      }
   }

   const char *log_env = getenv("NVK_VRAM_SHADOW_LOG");
   s_vram_shadow_log = (log_env && log_env[0] != '\0' && log_env[0] != '0') ? 1 : 0;
   s_upload_to_vram_enabled = upload_to_vram;
   s_upload_opp_bar1 = opp_bar1;
   s_upload_bar1_reserve_B = bar1_reserve_B;
   s_shadow_export_shm = export_shm;
   s_bar1_client_shadow = bar1_client_shadow;
   s_vram_shadow_trap_diff = trap_diff;
   s_shadow_bar1_write = shadow_bar1_write;
   s_auto_vram_promote = auto_promote;
   s_vb_promo_budget_B = promo_mb << 20;
   s_vb_promo_reserve_B = reserve_mb << 20;
   s_vb_promo_hits = promo_hits;
   s_vb_demote_submits = demote_submits;
   s_vb_demote_faults = demote_faults;
   s_vram_shadow_threshold_B = thr_mb << 20;
   s_vram_shadow_min_size_B = MAX2(min_kb << 10, NVK_VRAM_SHADOW_CHUNK_B);
   s_vram_shadow_cooldown = cd;
   s_vram_shadow_fault_window = win;
   s_vram_shadow_enabled = enabled;
#else
   s_vram_shadow_enabled = 0;
   s_upload_to_vram_enabled = 0;
   s_upload_opp_bar1 = 0;
   s_upload_bar1_reserve_B = -1;
   s_shadow_export_shm = 0;
   s_bar1_client_shadow = 0;
   s_vram_shadow_trap_diff = 0;
   s_shadow_bar1_write = 0;
   s_auto_vram_promote = 0;
   s_vb_promo_budget_B = 0;
   s_vb_promo_reserve_B = 0;
   s_vb_promo_hits = 1024U;
   s_vb_demote_submits = 0;
   s_vb_demote_faults = 0;
   s_vram_shadow_cooldown = 0;
   s_vram_shadow_fault_window = 1;
   s_vram_shadow_log = 0;
#endif
}

bool
nvkmd_nvgpu_vram_shadow_enabled(void)
{
   vram_shadow_load_config();
   return s_vram_shadow_enabled != 0;
}

bool
nvkmd_nvgpu_upload_to_vram_enabled(void)
{
   vram_shadow_load_config();
   return s_vram_shadow_enabled != 0 && s_upload_to_vram_enabled != 0;
}

bool
nvkmd_nvgpu_vram_shadow_diff_enabled(void)
{
   vram_shadow_load_config();
   return s_vram_shadow_enabled != 0 &&
          (s_vram_shadow_cooldown > 0u || s_vram_shadow_trap_diff != 0);
}

bool
nvkmd_nvgpu_mem_is_vram_shadow(const struct nvkmd_mem *_mem)
{
   if (!_mem || _mem->ops != &nvkmd_nvgpu_mem_ops)
      return false;
   const struct nvkmd_nvgpu_mem *mem =
      container_of(_mem, const struct nvkmd_nvgpu_mem, base);
   return mem->is_vram_shadow;
}

#ifdef __APPLE__
#pragma pack(push, 4)
typedef struct {
   mach_msg_header_t Head;
   mach_msg_body_t msgh_body;
   mach_msg_port_descriptor_t thread;
   mach_msg_port_descriptor_t task;
   NDR_record_t NDR;
   exception_type_t exception;
   mach_msg_type_number_t codeCnt;
   int64_t code[2];
} nvk_exc_raise64_msg_t;

typedef struct {
   mach_msg_header_t Head;
   mach_msg_body_t msgh_body;
   mach_msg_port_descriptor_t thread;
   mach_msg_port_descriptor_t task;
   NDR_record_t NDR;
   exception_type_t exception;
   mach_msg_type_number_t codeCnt;
   int32_t code[2];
} nvk_exc_raise32_msg_t;

typedef struct {
   mach_msg_header_t Head;
   NDR_record_t NDR;
   kern_return_t RetCode;
} nvk_exc_reply_msg_t;
#pragma pack(pop)

static pthread_rwlock_t g_shadow_rwlock = PTHREAD_RWLOCK_INITIALIZER;
static pthread_mutex_t g_shadow_sync_lock = PTHREAD_MUTEX_INITIALIZER;
static struct list_head g_shadow_list = { &g_shadow_list, &g_shadow_list };
static uint64_t g_shadow_dirty_total = 0;
static uint64_t g_shadow_hot_total = 0;
static uint64_t g_shadow_cool_rearms = 0;
static uint64_t g_shadow_sync_calls = 0;
static uint64_t g_shadow_bytes_uploaded = 0;
static uint32_t g_shadow_ext_count = 0;
static uint64_t g_shadow_shm_seq = 0;
static uint32_t g_shadow_sync_in_flight = 0;
static uint64_t g_shadow_alloc_count = 0;
static uint64_t g_shadow_alloc_bytes = 0;
static uint64_t g_shadow_fault_count = 0;

/* Game-agnostic in-place hot VB/IB GART -> GDDR7 VRAM_SHADOW auto-promoter */
#define NVK_VB_PROMO_MAX_CANDS 256U
struct vb_promo_cand {
   struct nvkmd_nvgpu_mem *mem;
   uint64_t va_start;
   uint64_t va_end;
   uint64_t size_B;
   uint32_t hits;
   uint32_t state; /* 0=empty, 1=tracking, 2=pending */
};
static pthread_mutex_t g_vb_promo_lock = PTHREAD_MUTEX_INITIALIZER;
static struct vb_promo_cand g_vb_promo_cands[NVK_VB_PROMO_MAX_CANDS];
static uint32_t g_vb_promo_active = 0U;
static uint32_t g_vb_promo_pending = 0U;
static uint32_t g_vb_demote_pending = 0U;
static uint64_t g_vb_promo_bytes = 0ULL;

static void
vb_promo_refresh_active_locked(void)
{
   uint32_t active = 0U;
   if (s_auto_vram_promote != 0 && s_shadow_export_shm == 0 &&
       g_vb_promo_bytes < s_vb_promo_budget_B) {
      for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
         if (__atomic_load_n(&g_vb_promo_cands[i].state, __ATOMIC_RELAXED) == 1U) {
            active = 1U;
            break;
         }
      }
   }
   __atomic_store_n(&g_vb_promo_active, active, __ATOMIC_RELEASE);
}

void
nvkmd_nvgpu_record_vb_va(uint64_t va)
{
   if (__atomic_load_n(&g_vb_promo_active, __ATOMIC_RELAXED) == 0U || va == 0ULL)
      return;
   for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
      struct vb_promo_cand *c = &g_vb_promo_cands[i];
      if (__atomic_load_n(&c->state, __ATOMIC_ACQUIRE) != 1U)
         continue;
      const uint64_t start = c->va_start;
      const uint64_t end = c->va_end;
      if (va >= start && va < end) {
         uint32_t h = __atomic_fetch_add(&c->hits, 1U, __ATOMIC_RELAXED) + 1U;
         if (h >= s_vb_promo_hits) {
            uint32_t exp = 1U;
            if (__atomic_compare_exchange_n(&c->state, &exp, 2U, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
               __atomic_fetch_add(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
            }
         }
         break;
      }
   }
}

bool
nvkmd_nvgpu_has_pending_vram_promotions(void)
{
   return (__atomic_load_n(&g_vb_promo_pending, __ATOMIC_ACQUIRE) |
           __atomic_load_n(&g_vb_demote_pending, __ATOMIC_ACQUIRE)) != 0U;
}

void
nvkmd_nvgpu_mem_mark_shadow_vram_zeroed(struct nvkmd_mem *_mem)
{
   if (!_mem || _mem->ops != &nvkmd_nvgpu_mem_ops)
      return;
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   if (!mem->is_vram_shadow)
      return;
   pthread_mutex_lock(&mem->shadow_lock);
   mem->shadow_vram_zeroed = true;
   pthread_mutex_unlock(&mem->shadow_lock);
}

static pthread_once_t g_shadow_exc_once = PTHREAD_ONCE_INIT;
static bool g_shadow_exc_ready = false;
static mach_port_t g_shadow_exc_port = MACH_PORT_NULL;
static mach_port_t g_shadow_prev_port = MACH_PORT_NULL;
static exception_behavior_t g_shadow_prev_behavior = 0;

struct nvk_bar1_range {
   uintptr_t base;
   uintptr_t end;
   uint32_t refs;
};
static struct nvk_bar1_range *g_nvk_bar1_ranges = NULL;
static size_t g_nvk_bar1_range_cnt = 0;
static size_t g_nvk_bar1_range_cap = 0;
static bool g_nvk_bar1_emu_logged_first = false;

static void
nvk_bar1_register_range(uintptr_t base, size_t len)
{
   if (!base || len == 0)
      return;
   uintptr_t end = base + len;
   pthread_rwlock_wrlock(&g_shadow_rwlock);
   for (size_t i = 0; i < g_nvk_bar1_range_cnt; i++) {
      if (g_nvk_bar1_ranges[i].base == base && g_nvk_bar1_ranges[i].end == end) {
         g_nvk_bar1_ranges[i].refs++;
         pthread_rwlock_unlock(&g_shadow_rwlock);
         return;
      }
   }
   if (g_nvk_bar1_range_cnt == g_nvk_bar1_range_cap) {
      size_t ncap = g_nvk_bar1_range_cap ? g_nvk_bar1_range_cap * 2 : 64;
      struct nvk_bar1_range *np = realloc(g_nvk_bar1_ranges, ncap * sizeof(*np));
      if (np) {
         g_nvk_bar1_ranges = np;
         g_nvk_bar1_range_cap = ncap;
      }
   }
   if (g_nvk_bar1_range_cnt < g_nvk_bar1_range_cap) {
      g_nvk_bar1_ranges[g_nvk_bar1_range_cnt++] = (struct nvk_bar1_range){ base, end, 1U };
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
}

static void
nvk_bar1_unregister_range(uintptr_t base, size_t len)
{
   if (!base || len == 0)
      return;
   uintptr_t end = base + len;
   pthread_rwlock_wrlock(&g_shadow_rwlock);
   for (size_t i = 0; i < g_nvk_bar1_range_cnt; i++) {
      if (g_nvk_bar1_ranges[i].base == base && g_nvk_bar1_ranges[i].end == end) {
         if (--g_nvk_bar1_ranges[i].refs == 0)
            g_nvk_bar1_ranges[i] = g_nvk_bar1_ranges[--g_nvk_bar1_range_cnt];
         break;
      }
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
}

static bool
nvk_bar1_find_range(uintptr_t addr, uintptr_t *out_base, uintptr_t *out_end)
{
   bool found = false;
   pthread_rwlock_rdlock(&g_shadow_rwlock);
   for (size_t i = 0; i < g_nvk_bar1_range_cnt; i++) {
      if (addr >= g_nvk_bar1_ranges[i].base && addr < g_nvk_bar1_ranges[i].end) {
         *out_base = g_nvk_bar1_ranges[i].base;
         *out_end = g_nvk_bar1_ranges[i].end;
         found = true;
         break;
      }
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
   return found;
}

static struct nvk_bar1_range *g_nvk_demoted_ranges = NULL;
static size_t g_nvk_demoted_range_cnt = 0;
static size_t g_nvk_demoted_range_cap = 0;

static void
nvk_demoted_register_range(uintptr_t base, size_t len)
{
   if (!base || len == 0)
      return;
   uintptr_t end = base + len;
   pthread_rwlock_wrlock(&g_shadow_rwlock);
   for (size_t i = 0; i < g_nvk_demoted_range_cnt; i++) {
      if (g_nvk_demoted_ranges[i].base == base && g_nvk_demoted_ranges[i].end == end) {
         g_nvk_demoted_ranges[i].refs++;
         pthread_rwlock_unlock(&g_shadow_rwlock);
         return;
      }
   }
   if (g_nvk_demoted_range_cnt == g_nvk_demoted_range_cap) {
      size_t ncap = g_nvk_demoted_range_cap ? g_nvk_demoted_range_cap * 2 : 64;
      struct nvk_bar1_range *np = realloc(g_nvk_demoted_ranges, ncap * sizeof(*np));
      if (np) {
         g_nvk_demoted_ranges = np;
         g_nvk_demoted_range_cap = ncap;
      }
   }
   if (g_nvk_demoted_range_cnt < g_nvk_demoted_range_cap) {
      g_nvk_demoted_ranges[g_nvk_demoted_range_cnt++] =
         (struct nvk_bar1_range){ base, end, 1U };
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
}

static void
nvk_demoted_unregister_range(uintptr_t base, size_t len)
{
   if (!base || len == 0)
      return;
   uintptr_t end = base + len;
   pthread_rwlock_wrlock(&g_shadow_rwlock);
   for (size_t i = 0; i < g_nvk_demoted_range_cnt; i++) {
      if (g_nvk_demoted_ranges[i].base == base && g_nvk_demoted_ranges[i].end == end) {
         if (--g_nvk_demoted_ranges[i].refs == 0)
            g_nvk_demoted_ranges[i] = g_nvk_demoted_ranges[--g_nvk_demoted_range_cnt];
         break;
      }
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
}

static bool
nvk_demoted_find_range(uintptr_t addr)
{
   bool found = false;
   pthread_rwlock_rdlock(&g_shadow_rwlock);
   for (size_t i = 0; i < g_nvk_demoted_range_cnt; i++) {
      if (addr >= g_nvk_demoted_ranges[i].base && addr < g_nvk_demoted_ranges[i].end) {
         found = true;
         break;
      }
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
   return found;
}

static inline bool
nvkmd_mem_try_ref(struct nvkmd_mem *mem)
{
   uint32_t c = __atomic_load_n(&mem->refcnt, __ATOMIC_RELAXED);
   while (c != 0) {
      if (__atomic_compare_exchange_n(&mem->refcnt, &c, c + 1, false,
                                      __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
         return true;
   }
   return false;
}

static kern_return_t
shadow_forward_to_prev(const nvk_exc_raise64_msg_t *orig)
{
   if (g_shadow_prev_port == MACH_PORT_NULL)
      return KERN_FAILURE;

   mach_port_t reply_port = MACH_PORT_NULL;
   if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE,
                          &reply_port) != KERN_SUCCESS)
      return KERN_FAILURE;

   kern_return_t ret = KERN_FAILURE;
   if (g_shadow_prev_behavior == (exception_behavior_t)(EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES)) {
      union {
         nvk_exc_raise64_msg_t fwd;
         nvk_exc_reply_msg_t rep;
         uint8_t raw[256];
      } io;
      memset(&io, 0, sizeof(io));
      io.fwd.Head.msgh_bits = MACH_MSGH_BITS_COMPLEX |
                              MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND,
                                             MACH_MSG_TYPE_MAKE_SEND_ONCE);
      io.fwd.Head.msgh_size = sizeof(io.fwd);
      io.fwd.Head.msgh_remote_port = g_shadow_prev_port;
      io.fwd.Head.msgh_local_port = reply_port;
      io.fwd.Head.msgh_id = 2405;
      io.fwd.msgh_body.msgh_descriptor_count = 2;
      io.fwd.thread.name = orig->thread.name;
      io.fwd.thread.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.thread.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.task.name = orig->task.name;
      io.fwd.task.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.task.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.NDR = NDR_record;
      io.fwd.exception = orig->exception;
      io.fwd.codeCnt = orig->codeCnt > 2 ? 2 : orig->codeCnt;
      io.fwd.code[0] = orig->code[0];
      io.fwd.code[1] = orig->code[1];

      if (mach_msg(&io.fwd.Head, MACH_SEND_MSG | MACH_RCV_MSG,
                   sizeof(io.fwd), sizeof(io), reply_port,
                   MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) == KERN_SUCCESS)
         ret = io.rep.RetCode;
   } else if (g_shadow_prev_behavior == EXCEPTION_DEFAULT) {
      union {
         nvk_exc_raise32_msg_t fwd;
         nvk_exc_reply_msg_t rep;
         uint8_t raw[256];
      } io;
      memset(&io, 0, sizeof(io));
      io.fwd.Head.msgh_bits = MACH_MSGH_BITS_COMPLEX |
                              MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND,
                                             MACH_MSG_TYPE_MAKE_SEND_ONCE);
      io.fwd.Head.msgh_size = sizeof(io.fwd);
      io.fwd.Head.msgh_remote_port = g_shadow_prev_port;
      io.fwd.Head.msgh_local_port = reply_port;
      io.fwd.Head.msgh_id = 2401;
      io.fwd.msgh_body.msgh_descriptor_count = 2;
      io.fwd.thread.name = orig->thread.name;
      io.fwd.thread.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.thread.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.task.name = orig->task.name;
      io.fwd.task.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.task.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.NDR = NDR_record;
      io.fwd.exception = orig->exception;
      io.fwd.codeCnt = orig->codeCnt > 2 ? 2 : orig->codeCnt;
      io.fwd.code[0] = (int32_t)orig->code[0];
      io.fwd.code[1] = (int32_t)orig->code[1];

      if (mach_msg(&io.fwd.Head, MACH_SEND_MSG | MACH_RCV_MSG,
                   sizeof(io.fwd), sizeof(io), reply_port,
                   MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) == KERN_SUCCESS)
         ret = io.rep.RetCode;
   }

   mach_port_mod_refs(mach_task_self(), reply_port, MACH_PORT_RIGHT_RECEIVE, -1);
   return ret;
}

static void *
shadow_exc_thread(void *arg)
{
   (void)arg;
   pthread_setname_np("nvk-shadow-exc");

   union {
      nvk_exc_raise64_msg_t msg;
      uint8_t raw[1024];
   } req;

   for (;;) {
      memset(&req, 0, sizeof(req));
      kern_return_t kr = mach_msg(&req.msg.Head, MACH_RCV_MSG | MACH_RCV_LARGE,
                                  0, sizeof(req), g_shadow_exc_port,
                                  MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
      if (kr != KERN_SUCCESS)
         break;

      kern_return_t ret = KERN_FAILURE;
      bool handled = false;

      if (req.msg.Head.msgh_id == 2405 &&
          req.msg.exception == EXC_BAD_ACCESS &&
          req.msg.codeCnt >= 2 &&
          req.msg.code[0] == KERN_PROTECTION_FAILURE) {
         const uint64_t fault_addr = (uint64_t)req.msg.code[1];

         pthread_rwlock_rdlock(&g_shadow_rwlock);
         list_for_each_entry(struct nvkmd_nvgpu_mem, mem, &g_shadow_list, shadow_link) {
            void *cmap = __atomic_load_n(&mem->shadow_client_map, __ATOMIC_ACQUIRE);
            if (!cmap)
               continue;
            const uint64_t base = (uint64_t)(uintptr_t)cmap;
            if (fault_addr < base || fault_addr >= base + mem->base.size_B)
               continue;

            pthread_mutex_lock(&mem->shadow_lock);
            if (mem->shadow_client_map == cmap) {
               const uint32_t chunk = (uint32_t)((fault_addr - base) >> NVK_VRAM_SHADOW_CHUNK_SHIFT);
               if (s_vram_shadow_cooldown > 0 && mem->shadow_ref_ptr != NULL &&
                   mem->shadow_hot_bits != NULL && mem->shadow_hot_idle != NULL) {
                  const uint32_t win = mem->shadow_vram_zeroed ? s_vram_shadow_fault_window : 1u;
                  const uint32_t win_start = chunk & ~(win - 1u);
                  const uint32_t win_end = MIN2(mem->shadow_num_chunks, win_start + win);
                  const uint64_t off = (uint64_t)win_start << NVK_VRAM_SHADOW_CHUNK_SHIFT;
                  const uint64_t end = MIN2(mem->base.size_B,
                                            (uint64_t)win_end << NVK_VRAM_SHADOW_CHUNK_SHIFT);
                  if (mprotect((uint8_t *)cmap + off, (size_t)(end - off),
                               PROT_READ | PROT_WRITE) == 0) {
                     uint32_t newly_hot = 0;
                     for (uint32_t k = win_start; k < win_end; k++) {
                        const uint32_t w = k >> 6;
                        const uint64_t bit = 1ULL << (k & 63u);
                        if (!(mem->shadow_hot_bits[w] & bit)) {
                           mem->shadow_hot_bits[w] |= bit;
                           mem->shadow_hot_count++;
                           newly_hot++;
                        }
                        mem->shadow_hot_idle[k] = 0;
                        if (k == chunk && !mem->shadow_vram_zeroed &&
                            !(mem->shadow_dirty_bits[w] & bit)) {
                           mem->shadow_dirty_bits[w] |= bit;
                           mem->shadow_dirty_count++;
                           __atomic_fetch_add(&g_shadow_dirty_total, 1, __ATOMIC_RELEASE);
                        }
                     }
                     if (newly_hot > 0)
                        __atomic_fetch_add(&g_shadow_hot_total, newly_hot, __ATOMIC_RELEASE);
                     __atomic_fetch_add(&g_shadow_fault_count, 1, __ATOMIC_RELAXED);
                     if (mem->promoted_gart_iova != 0ULL)
                        mem->promo_fault_count++;
                     handled = true;
                     ret = KERN_SUCCESS;
                  }
               } else {
                  const uint32_t win = (mem->shadow_ref_ptr != NULL && mem->shadow_vram_zeroed)
                                          ? s_vram_shadow_fault_window : 1u;
                  const uint32_t win_start = chunk & ~(win - 1u);
                  const uint32_t win_end = MIN2(mem->shadow_num_chunks, win_start + win);
                  const uint64_t off = (uint64_t)win_start << NVK_VRAM_SHADOW_CHUNK_SHIFT;
                  const uint64_t end = MIN2(mem->base.size_B,
                                            (uint64_t)win_end << NVK_VRAM_SHADOW_CHUNK_SHIFT);
                  if (mprotect((uint8_t *)cmap + off, (size_t)(end - off),
                               PROT_READ | PROT_WRITE) == 0) {
                     uint32_t newly_dirty = 0;
                     for (uint32_t k = win_start; k < win_end; k++) {
                        const uint32_t w = k >> 6;
                        const uint64_t bit = 1ULL << (k & 63u);
                        if (!(mem->shadow_dirty_bits[w] & bit)) {
                           mem->shadow_dirty_bits[w] |= bit;
                           mem->shadow_dirty_count++;
                           newly_dirty++;
                        }
                     }
                     if (newly_dirty > 0)
                        __atomic_fetch_add(&g_shadow_dirty_total, newly_dirty, __ATOMIC_RELEASE);
                     __atomic_fetch_add(&g_shadow_fault_count, 1, __ATOMIC_RELAXED);
                     if (mem->promoted_gart_iova != 0ULL)
                        mem->promo_fault_count++;
                     handled = true;
                     ret = KERN_SUCCESS;
                  }
               }
            }
            pthread_mutex_unlock(&mem->shadow_lock);
            if (handled)
               break;
         }
         pthread_rwlock_unlock(&g_shadow_rwlock);

         if (!handled && nvk_demoted_find_range((uintptr_t)fault_addr)) {
            const uintptr_t pg = (uintptr_t)fault_addr & ~(uintptr_t)0x3FFFULL;
            (void)mprotect((void *)pg, 16384, PROT_READ | PROT_WRITE);
            handled = true;
            ret = KERN_SUCCESS;
         }
      }

      if (!handled &&
          req.msg.Head.msgh_id == 2405 &&
          req.msg.exception == EXC_BAD_ACCESS &&
          req.msg.codeCnt >= 2) {
         const uintptr_t fault_addr = (uintptr_t)req.msg.code[1];
         uintptr_t b_base = 0, b_end = 0;
         if (nvk_bar1_find_range(fault_addr, &b_base, &b_end) &&
             bar1_emu_handle_fault(req.msg.thread.name, fault_addr, b_base, b_end)) {
            if (!__atomic_exchange_n(&g_nvk_bar1_emu_logged_first, true, __ATOMIC_RELAXED)) {
               fprintf(stderr, "[bar1-emu] Emulated unaligned BAR1 access at 0x%llx (range 0x%llx..0x%llx, code=0x%llx)\n",
                       (unsigned long long)fault_addr, (unsigned long long)b_base,
                       (unsigned long long)b_end, (unsigned long long)req.msg.code[0]);
            }
            bar1_emu_maybe_log_periodic("nvk");
            handled = true;
            ret = KERN_SUCCESS;
         }
      }

      if (!handled && req.msg.Head.msgh_id == 2405 && g_shadow_prev_port != MACH_PORT_NULL)
         ret = shadow_forward_to_prev(&req.msg);

      if (req.msg.thread.name != MACH_PORT_NULL)
         mach_port_deallocate(mach_task_self(), req.msg.thread.name);
      if (req.msg.task.name != MACH_PORT_NULL)
         mach_port_deallocate(mach_task_self(), req.msg.task.name);

      nvk_exc_reply_msg_t rep;
      memset(&rep, 0, sizeof(rep));
      rep.Head.msgh_bits = MACH_MSGH_BITS(MACH_MSGH_BITS_REMOTE(req.msg.Head.msgh_bits), 0);
      rep.Head.msgh_size = sizeof(rep);
      rep.Head.msgh_remote_port = req.msg.Head.msgh_remote_port;
      rep.Head.msgh_local_port = MACH_PORT_NULL;
      rep.Head.msgh_id = req.msg.Head.msgh_id + 100;
      rep.NDR = NDR_record;
      rep.RetCode = ret;
      mach_msg(&rep.Head, MACH_SEND_MSG, sizeof(rep), 0, MACH_PORT_NULL,
               MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
   }

   return NULL;
}

static void
shadow_exc_init_once(void)
{
   kern_return_t kr = mach_port_allocate(mach_task_self(),
                                         MACH_PORT_RIGHT_RECEIVE,
                                         &g_shadow_exc_port);
   if (kr != KERN_SUCCESS)
      return;

   kr = mach_port_insert_right(mach_task_self(), g_shadow_exc_port,
                               g_shadow_exc_port, MACH_MSG_TYPE_MAKE_SEND);
   if (kr != KERN_SUCCESS) {
      mach_port_mod_refs(mach_task_self(), g_shadow_exc_port,
                         MACH_PORT_RIGHT_RECEIVE, -1);
      g_shadow_exc_port = MACH_PORT_NULL;
      return;
   }

   pthread_t th;
   pthread_attr_t attr;
   pthread_attr_init(&attr);
   pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
   if (pthread_create(&th, &attr, shadow_exc_thread, NULL) != 0) {
      pthread_attr_destroy(&attr);
      mach_port_deallocate(mach_task_self(), g_shadow_exc_port);
      mach_port_mod_refs(mach_task_self(), g_shadow_exc_port,
                         MACH_PORT_RIGHT_RECEIVE, -1);
      g_shadow_exc_port = MACH_PORT_NULL;
      return;
   }
   pthread_attr_destroy(&attr);

   exception_mask_t old_masks[EXC_TYPES_COUNT];
   mach_msg_type_number_t old_cnt = EXC_TYPES_COUNT;
   mach_port_t old_ports[EXC_TYPES_COUNT];
   exception_behavior_t old_behaviors[EXC_TYPES_COUNT];
   thread_state_flavor_t old_flavors[EXC_TYPES_COUNT];

   kr = task_swap_exception_ports(mach_task_self(),
                                  EXC_MASK_BAD_ACCESS,
                                  g_shadow_exc_port,
                                  EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES,
                                  THREAD_STATE_NONE,
                                  old_masks, &old_cnt,
                                  old_ports, old_behaviors, old_flavors);
   if (kr != KERN_SUCCESS) {
      fprintf(stderr, "[nvk-shadow] task_swap_exception_ports failed: kr=%d\n", (int)kr);
      return;
   }

   for (mach_msg_type_number_t i = 0; i < old_cnt; i++) {
      if ((old_masks[i] & EXC_MASK_BAD_ACCESS) && old_ports[i] != MACH_PORT_NULL) {
         if (g_shadow_prev_port == MACH_PORT_NULL) {
            g_shadow_prev_port = old_ports[i];
            g_shadow_prev_behavior = old_behaviors[i];
         } else {
            mach_port_deallocate(mach_task_self(), old_ports[i]);
         }
      } else if (old_ports[i] != MACH_PORT_NULL) {
         mach_port_deallocate(mach_task_self(), old_ports[i]);
      }
   }

   g_shadow_exc_ready = true;
}

static bool
shadow_exc_ensure_started(void)
{
   pthread_once(&g_shadow_exc_once, shadow_exc_init_once);
   return g_shadow_exc_ready;
}

static void
shadow_mark_range_dirty(struct nvkmd_nvgpu_mem *mem,
                        uint64_t offset_B, uint64_t range_B)
{
   if (!mem->is_vram_shadow || range_B == 0 || offset_B >= mem->base.size_B)
      return;

   const uint64_t end_B = MIN2(mem->base.size_B, offset_B + range_B);
   const uint32_t first = (uint32_t)(offset_B >> NVK_VRAM_SHADOW_CHUNK_SHIFT);
   const uint32_t last = (uint32_t)((end_B - 1) >> NVK_VRAM_SHADOW_CHUNK_SHIFT);

   pthread_mutex_lock(&mem->shadow_lock);
   uint32_t added = 0;
   for (uint32_t c = first; c <= last && c < mem->shadow_num_chunks; c++) {
      const uint32_t w = c >> 6;
      const uint64_t bit = 1ULL << (c & 63u);
      if (!(mem->shadow_dirty_bits[w] & bit)) {
         mem->shadow_dirty_bits[w] |= bit;
         mem->shadow_dirty_count++;
         added++;
      }
   }
   if (added > 0)
      __atomic_fetch_add(&g_shadow_dirty_total, added, __ATOMIC_RELEASE);
   pthread_mutex_unlock(&mem->shadow_lock);
}

struct shadow_sync_snap {
   struct nvkmd_nvgpu_mem *mem;
   uint64_t *dirty_bits;
   uint32_t num_chunks;
   uint32_t dirty_words;
};

static void
shadow_harvest_ext_dirty_locked(struct nvkmd_nvgpu_mem *mem)
{
   if (!mem->is_vram_shadow || mem->shadow_shm_fd < 0 || !mem->gart_cpu_ptr ||
       mem->shadow_ext_meta_off == 0)
      return;
   struct nvk_shadow_ext_meta *ext =
      (struct nvk_shadow_ext_meta *)((uint8_t *)mem->gart_cpu_ptr + mem->shadow_ext_meta_off);
   if (ext->magic != NVK_SHADOW_EXT_META_MAGIC)
      return;
   if (__atomic_exchange_n(&ext->has_dirty, 0U, __ATOMIC_ACQ_REL) == 0U)
      return;

   uint32_t added = 0;
   for (uint32_t w = 0; w < mem->shadow_dirty_words; w++) {
      uint64_t bits = __atomic_exchange_n(&ext->dirty_bits[w], 0ULL, __ATOMIC_ACQ_REL);
      if (bits == 0)
         continue;
      if (w == mem->shadow_dirty_words - 1 && (mem->shadow_num_chunks & 63u) != 0)
         bits &= (1ULL << (mem->shadow_num_chunks & 63u)) - 1ULL;
      uint64_t fresh = bits & ~mem->shadow_dirty_bits[w];
      if (fresh) {
         mem->shadow_dirty_bits[w] |= fresh;
         added += (uint32_t)__builtin_popcountll(fresh);
      }
   }
   if (added > 0) {
      mem->shadow_dirty_count += added;
      __atomic_fetch_add(&g_shadow_dirty_total, added, __ATOMIC_RELEASE);
   }
}

static void
shadow_harvest_all_ext_dirty(struct nvkmd_dev *dev)
{
   if (__atomic_load_n(&g_shadow_ext_count, __ATOMIC_ACQUIRE) == 0)
      return;
   pthread_rwlock_rdlock(&g_shadow_rwlock);
   list_for_each_entry(struct nvkmd_nvgpu_mem, mem, &g_shadow_list, shadow_link) {
      if (mem->base.dev != dev || mem->shadow_shm_fd < 0 || !mem->gart_cpu_ptr ||
          mem->shadow_ext_meta_off == 0)
         continue;
      struct nvk_shadow_ext_meta *ext =
         (struct nvk_shadow_ext_meta *)((uint8_t *)mem->gart_cpu_ptr + mem->shadow_ext_meta_off);
      if (__atomic_load_n(&ext->has_dirty, __ATOMIC_ACQUIRE) == 0U)
         continue;
      if (!nvkmd_mem_try_ref(&mem->base))
         continue;
      pthread_mutex_lock(&mem->shadow_lock);
      shadow_harvest_ext_dirty_locked(mem);
      pthread_mutex_unlock(&mem->shadow_lock);
      nvkmd_mem_unref(&mem->base);
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
}

__attribute__((noinline))
static void
bar1_wc_burst_write(void *dst_wc, const void *src_wb, size_t len)
{
   uint8_t *d = (uint8_t *)dst_wc;
   const uint8_t *s = (const uint8_t *)src_wb;

   while (len > 0 && ((uintptr_t)d & 15U) != 0) {
      *(volatile uint8_t *)d = *s++;
      d++;
      len--;
   }

#if defined(__aarch64__)
   while (len >= 64U) {
      uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
      memcpy(&a0, s + 0, 8);
      memcpy(&a1, s + 8, 8);
      memcpy(&a2, s + 16, 8);
      memcpy(&a3, s + 24, 8);
      memcpy(&a4, s + 32, 8);
      memcpy(&a5, s + 40, 8);
      memcpy(&a6, s + 48, 8);
      memcpy(&a7, s + 56, 8);
      __asm__ volatile(
         "stp %0, %1, [%4]\n\t"
         "stp %2, %3, [%4, #16]\n\t"
         :: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(d) : "memory");
      __asm__ volatile(
         "stp %0, %1, [%4]\n\t"
         "stp %2, %3, [%4, #16]\n\t"
         :: "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(d + 32) : "memory");
      d += 64;
      s += 64;
      len -= 64;
   }
#elif defined(__x86_64__)
   while (len >= 32U) {
      uint64_t a0, a1, a2, a3;
      memcpy(&a0, s + 0, 8);
      memcpy(&a1, s + 8, 8);
      memcpy(&a2, s + 16, 8);
      memcpy(&a3, s + 24, 8);
      *(volatile uint64_t *)(d + 0) = a0;
      *(volatile uint64_t *)(d + 8) = a1;
      *(volatile uint64_t *)(d + 16) = a2;
      *(volatile uint64_t *)(d + 24) = a3;
      d += 32;
      s += 32;
      len -= 32;
   }
#endif

   while (len >= 8U) {
      uint64_t v;
      memcpy(&v, s, 8);
      *(volatile uint64_t *)d = v;
      d += 8;
      s += 8;
      len -= 8;
   }

   while (len > 0) {
      *(volatile uint8_t *)d = *s++;
      d++;
      len--;
   }
}

static VkResult
shadow_upload_span(struct nvkmd_nvgpu_mem *mem,
                   uint64_t span_start, uint64_t span_end,
                   bool use_ref,
                   nvkmd_nvgpu_shadow_upload_fn upload_fn,
                   nvkmd_nvgpu_shadow_sync_fn sync_fn,
                   void *ctx,
                   size_t *batch_bytes,
                   size_t *total_uploaded)
{
   uint64_t off = span_start;
   uint64_t rem = span_end - span_start;
   const uint8_t *src_base = (const uint8_t *)mem->gart_cpu_ptr;
   uint8_t *ref_base = (uint8_t *)mem->shadow_ref_ptr;

   if (use_ref && ref_base != NULL)
      memcpy(ref_base + span_start, src_base + span_start, (size_t)rem);

   const uint8_t *upload_base = (use_ref && ref_base != NULL) ? ref_base : src_base;
   if (mem->bar1_wc_ptr != NULL && s_shadow_bar1_write != 0) {
      bar1_wc_burst_write((uint8_t *)mem->bar1_wc_ptr + span_start,
                          upload_base + span_start, (size_t)rem);
      *total_uploaded += (size_t)rem;
      return VK_SUCCESS;
   }
   VkResult result = VK_SUCCESS;
   while (rem > 0 && result == VK_SUCCESS) {
      const size_t avail = (*batch_bytes < NVK_VRAM_SHADOW_SYNC_BATCH_B)
                              ? (NVK_VRAM_SHADOW_SYNC_BATCH_B - *batch_bytes)
                              : NVK_VRAM_SHADOW_SYNC_BATCH_B;
      const size_t slice = (size_t)MIN2(rem, (uint64_t)avail);
      result = upload_fn(ctx, mem->base.va->addr + off,
                         upload_base + off, slice);
      if (result != VK_SUCCESS)
         break;
      off += slice;
      rem -= slice;
      *batch_bytes += slice;
      *total_uploaded += slice;
      if (*batch_bytes >= NVK_VRAM_SHADOW_SYNC_BATCH_B && sync_fn) {
         result = sync_fn(ctx);
         *batch_bytes = 0;
      }
   }
   return result;
}

static VkResult
shadow_diff_and_upload_chunks(struct nvkmd_nvgpu_mem *mem,
                              const uint64_t *scan_bits,
                              const uint64_t *force_full_bits,
                              uint64_t *changed_bits_out,
                              nvkmd_nvgpu_shadow_upload_fn upload_fn,
                              nvkmd_nvgpu_shadow_sync_fn sync_fn,
                              void *ctx,
                              size_t *batch_bytes,
                              size_t *total_uploaded)
{
   const uint32_t nchunks = mem->shadow_num_chunks;
   const uint8_t *src_base = (const uint8_t *)mem->gart_cpu_ptr;
   uint8_t *ref_base = (uint8_t *)mem->shadow_ref_ptr;
   const bool vram_zeroed = mem->shadow_vram_zeroed;

   bool have_span = false;
   uint64_t span_start = 0;
   uint64_t span_end = 0;
   VkResult result = VK_SUCCESS;

   for (uint32_t c = 0; c < nchunks && result == VK_SUCCESS; c++) {
      const uint32_t w = c >> 6;
      const uint64_t bit = 1ULL << (c & 63u);
      if (!(scan_bits[w] & bit)) {
         if (have_span) {
            result = shadow_upload_span(mem, span_start, span_end, true,
                                        upload_fn, sync_fn, ctx,
                                        batch_bytes, total_uploaded);
            have_span = false;
         }
         continue;
      }

      const uint64_t chunk_off = (uint64_t)c << NVK_VRAM_SHADOW_CHUNK_SHIFT;
      const uint64_t chunk_end = MIN2(mem->base.size_B,
                                      chunk_off + NVK_VRAM_SHADOW_CHUNK_B);
      const bool force_full = (force_full_bits != NULL) &&
                              ((force_full_bits[w] & bit) != 0ULL) &&
                              !vram_zeroed &&
                              (mem->shadow_synced_bits == NULL ||
                               (mem->shadow_synced_bits[w] & bit) == 0ULL);

      if (force_full) {
         if (!have_span) {
            span_start = chunk_off;
            span_end = chunk_end;
            have_span = true;
         } else {
            span_end = chunk_end;
         }
         if (changed_bits_out)
            changed_bits_out[w] |= bit;
         if (mem->shadow_synced_bits)
            mem->shadow_synced_bits[w] |= bit;
         continue;
      }

      bool chunk_changed = false;
      for (uint64_t off = chunk_off; off < chunk_end && result == VK_SUCCESS;
           off += NVK_VRAM_SHADOW_DIFF_BLOCK_B) {
         const uint64_t len = MIN2(NVK_VRAM_SHADOW_DIFF_BLOCK_B, chunk_end - off);
         if (memcmp(src_base + off, ref_base + off, (size_t)len) != 0) {
            /* Refine dirty 4 KiB block to 1 KiB sub-blocks to trim USB4 COPY5 traffic. */
            for (uint64_t sub_off = off; sub_off < off + len && result == VK_SUCCESS;
                 sub_off += NVK_VRAM_SHADOW_SUBBLOCK_B) {
               const uint64_t sub_len = MIN2(NVK_VRAM_SHADOW_SUBBLOCK_B, (off + len) - sub_off);
               if (memcmp(src_base + sub_off, ref_base + sub_off, (size_t)sub_len) != 0) {
                  if (!have_span) {
                     span_start = sub_off;
                     span_end = sub_off + sub_len;
                     have_span = true;
                  } else {
                     span_end = sub_off + sub_len;
                  }
                  chunk_changed = true;
               } else if (have_span) {
                  result = shadow_upload_span(mem, span_start, span_end, true,
                                              upload_fn, sync_fn, ctx,
                                              batch_bytes, total_uploaded);
                  have_span = false;
               }
            }
         } else if (have_span) {
            result = shadow_upload_span(mem, span_start, span_end, true,
                                        upload_fn, sync_fn, ctx,
                                        batch_bytes, total_uploaded);
            have_span = false;
         }
      }
      if (chunk_changed) {
         if (changed_bits_out)
            changed_bits_out[w] |= bit;
         if (mem->shadow_synced_bits)
            mem->shadow_synced_bits[w] |= bit;
      }
   }

   if (have_span && result == VK_SUCCESS) {
      result = shadow_upload_span(mem, span_start, span_end, true,
                                  upload_fn, sync_fn, ctx,
                                  batch_bytes, total_uploaded);
   }

   return result;
}

static void
vb_promo_maybe_queue_demote(struct nvkmd_nvgpu_mem *mem)
{
   if (s_vb_demote_submits == 0U || s_vb_demote_faults == 0U)
      return;
   pthread_mutex_lock(&mem->shadow_lock);
   if (mem->promoted_gart_iova != 0ULL && !mem->promo_demote_queued) {
      mem->promo_dirty_submits++;
      if (mem->promo_dirty_submits >= s_vb_demote_submits &&
          (uint64_t)mem->promo_fault_count >=
             (uint64_t)mem->promo_dirty_submits * (uint64_t)s_vb_demote_faults) {
         __atomic_store_n(&mem->promo_demote_queued, true, __ATOMIC_RELEASE);
         __atomic_fetch_add(&g_vb_demote_pending, 1U, __ATOMIC_RELEASE);
      }
   }
   pthread_mutex_unlock(&mem->shadow_lock);
}

VkResult
nvkmd_nvgpu_sync_shadow_buffers(struct nvkmd_dev *dev,
                                nvkmd_nvgpu_shadow_upload_fn upload_fn,
                                nvkmd_nvgpu_shadow_sync_fn sync_fn,
                                void *ctx)
{
   shadow_harvest_all_ext_dirty(dev);

   if (__atomic_load_n(&g_shadow_dirty_total, __ATOMIC_SEQ_CST) == 0 &&
       __atomic_load_n(&g_shadow_hot_total, __ATOMIC_SEQ_CST) == 0 &&
       __atomic_load_n(&g_shadow_sync_in_flight, __ATOMIC_SEQ_CST) == 0)
      return VK_SUCCESS;

   pthread_mutex_lock(&g_shadow_sync_lock);
   shadow_harvest_all_ext_dirty(dev);
   if (__atomic_load_n(&g_shadow_dirty_total, __ATOMIC_SEQ_CST) == 0 &&
       __atomic_load_n(&g_shadow_hot_total, __ATOMIC_SEQ_CST) == 0) {
      pthread_mutex_unlock(&g_shadow_sync_lock);
      return VK_SUCCESS;
   }

   __atomic_fetch_add(&g_shadow_sync_in_flight, 1, __ATOMIC_SEQ_CST);

   struct nvkmd_nvgpu_mem *stack_mems[32];
   struct nvkmd_nvgpu_mem **mems = stack_mems;
   size_t mem_cnt = 0;
   size_t mem_cap = ARRAY_SIZE(stack_mems);
   VkResult result = VK_SUCCESS;

   pthread_rwlock_rdlock(&g_shadow_rwlock);
   list_for_each_entry(struct nvkmd_nvgpu_mem, mem, &g_shadow_list, shadow_link) {
      if (mem->base.dev != dev)
         continue;
      if (__atomic_load_n(&mem->shadow_dirty_count, __ATOMIC_ACQUIRE) == 0 &&
          __atomic_load_n(&mem->shadow_hot_count, __ATOMIC_ACQUIRE) == 0)
         continue;
      if (!nvkmd_mem_try_ref(&mem->base))
         continue;
      if (mem_cnt == mem_cap) {
         size_t ncap = mem_cap * 2;
         struct nvkmd_nvgpu_mem **np;
         if (mems == stack_mems) {
            np = malloc(ncap * sizeof(*np));
            if (np)
               memcpy(np, stack_mems, mem_cnt * sizeof(*np));
         } else {
            np = realloc(mems, ncap * sizeof(*np));
         }
         if (!np) {
            nvkmd_mem_unref(&mem->base);
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            break;
         }
         mems = np;
         mem_cap = ncap;
      }
      mems[mem_cnt++] = mem;
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);

   size_t batch_bytes = 0;
   size_t total_uploaded = 0;
   size_t synced_bufs = 0;

   for (size_t i = 0; i < mem_cnt; i++) {
      struct nvkmd_nvgpu_mem *mem = mems[i];
      const uint32_t nchunks = mem->shadow_num_chunks;
      const uint32_t nwords = mem->shadow_dirty_words;

      if (result == VK_SUCCESS) {
         const bool use_hot_diff = (s_vram_shadow_cooldown > 0 &&
                                    mem->shadow_ref_ptr != NULL &&
                                    mem->shadow_hot_bits != NULL &&
                                    mem->shadow_hot_idle != NULL &&
                                    (__atomic_load_n(&mem->shadow_client_map, __ATOMIC_ACQUIRE) != NULL ||
                                     __atomic_load_n(&mem->shadow_hot_count, __ATOMIC_ACQUIRE) > 0));

         if (!use_hot_diff) {
            /* Legacy / cross-process thunk path: snapshot dirty_bits, re-arm PROT_READ,
             * upload coalesced full 64 KiB chunks (updating shadow_ref_ptr if present). */
            uint64_t stack_bits[8];
            uint64_t *copy = (nwords <= ARRAY_SIZE(stack_bits))
                                ? stack_bits
                                : malloc(nwords * sizeof(uint64_t));
            bool have_dirty = false;
            if (!copy) {
               result = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
               pthread_mutex_lock(&mem->shadow_lock);
               if (mem->shadow_dirty_count > 0) {
                  memcpy(copy, mem->shadow_dirty_bits, nwords * sizeof(uint64_t));
                  if (mem->shadow_client_map != NULL) {
                     uint8_t *cmap = (uint8_t *)mem->shadow_client_map;
                     uint32_t c = 0;
                     while (c < nchunks) {
                        if (!(copy[c >> 6] & (1ULL << (c & 63u)))) {
                           c++;
                           continue;
                        }
                        uint32_t start = c;
                        while (c < nchunks && (copy[c >> 6] & (1ULL << (c & 63u))))
                           c++;
                        uint64_t off = (uint64_t)start << NVK_VRAM_SHADOW_CHUNK_SHIFT;
                        uint64_t end = MIN2(mem->base.size_B, (uint64_t)c << NVK_VRAM_SHADOW_CHUNK_SHIFT);
                        mprotect(cmap + off, (size_t)(end - off), PROT_READ);
                     }
                  }
                  const uint32_t cleared = mem->shadow_dirty_count;
                  memset(mem->shadow_dirty_bits, 0, nwords * sizeof(uint64_t));
                  mem->shadow_dirty_count = 0;
                  __atomic_fetch_sub(&g_shadow_dirty_total, cleared, __ATOMIC_SEQ_CST);
                  have_dirty = true;
               }
               pthread_mutex_unlock(&mem->shadow_lock);

               if (have_dirty) {
                  const size_t before = total_uploaded;
                  if (mem->shadow_ref_ptr != NULL) {
                     result = shadow_diff_and_upload_chunks(mem, copy, copy, NULL,
                                                            upload_fn, sync_fn, ctx,
                                                            &batch_bytes, &total_uploaded);
                  } else {
                     uint32_t c = 0;
                     while (c < nchunks && result == VK_SUCCESS) {
                        if (!(copy[c >> 6] & (1ULL << (c & 63u)))) {
                           c++;
                           continue;
                        }
                        uint32_t start = c;
                        while (c < nchunks && (copy[c >> 6] & (1ULL << (c & 63u))))
                           c++;
                        uint64_t off = (uint64_t)start << NVK_VRAM_SHADOW_CHUNK_SHIFT;
                        uint64_t end = MIN2(mem->base.size_B, (uint64_t)c << NVK_VRAM_SHADOW_CHUNK_SHIFT);
                        result = shadow_upload_span(mem, off, end, false,
                                                    upload_fn, sync_fn, ctx,
                                                    &batch_bytes, &total_uploaded);
                     }
                     if (mem->shadow_synced_bits != NULL && result == VK_SUCCESS) {
                        for (uint32_t w = 0; w < nwords; w++)
                           mem->shadow_synced_bits[w] |= copy[w];
                     }
                  }
                  if (total_uploaded > before) {
                     synced_bufs++;
                     vb_promo_maybe_queue_demote(mem);
                  }
               }

               if (copy != stack_bits)
                  free(copy);
            }
         } else {
            /* Adaptive hot-chunk cooldown + 4 KiB snapshot diff path (zero Mach write traps
             * while streaming chunks stay hot). */
            uint64_t stack_buf[5 * 8];
            const size_t words_bytes = (size_t)nwords * sizeof(uint64_t);
            uint64_t *scratch = (nwords <= 8)
                                   ? stack_buf
                                   : malloc(5 * words_bytes);
            if (!scratch) {
               result = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
               uint64_t *dirty_copy = scratch;
               uint64_t *hot_copy = scratch + nwords;
               uint64_t *scan_bits = scratch + 2 * nwords;
               uint64_t *changed_bits = scratch + 3 * nwords;
               uint64_t *cool_bits = scratch + 4 * nwords;
               bool hot_any = false;
               bool scan_any = false;

               pthread_mutex_lock(&mem->shadow_lock);
               if (mem->shadow_dirty_count > 0) {
                  memcpy(dirty_copy, mem->shadow_dirty_bits, words_bytes);
                  const uint32_t cleared = mem->shadow_dirty_count;
                  memset(mem->shadow_dirty_bits, 0, words_bytes);
                  mem->shadow_dirty_count = 0;
                  __atomic_fetch_sub(&g_shadow_dirty_total, cleared, __ATOMIC_SEQ_CST);
               } else {
                  memset(dirty_copy, 0, words_bytes);
               }
               if (mem->shadow_hot_count > 0) {
                  memcpy(hot_copy, mem->shadow_hot_bits, words_bytes);
                  hot_any = true;
               } else {
                  memset(hot_copy, 0, words_bytes);
               }
               pthread_mutex_unlock(&mem->shadow_lock);

               memset(changed_bits, 0, words_bytes);
               memset(cool_bits, 0, words_bytes);
               for (uint32_t w = 0; w < nwords; w++) {
                  scan_bits[w] = dirty_copy[w] | hot_copy[w];
                  if (scan_bits[w] != 0ULL)
                     scan_any = true;
               }

               if (scan_any) {
                  const size_t before = total_uploaded;
                  result = shadow_diff_and_upload_chunks(mem, scan_bits, dirty_copy,
                                                         changed_bits,
                                                         upload_fn, sync_fn, ctx,
                                                         &batch_bytes, &total_uploaded);

                  uint32_t cool_count = 0;
                  if (result == VK_SUCCESS && hot_any) {
                     pthread_mutex_lock(&mem->shadow_lock);
                     for (uint32_t c = 0; c < nchunks; c++) {
                        const uint32_t w = c >> 6;
                        const uint64_t bit = 1ULL << (c & 63u);
                        if (!(hot_copy[w] & bit) || !(mem->shadow_hot_bits[w] & bit))
                           continue;
                        if (changed_bits[w] & bit) {
                           mem->shadow_hot_idle[c] = 0;
                        } else if (++mem->shadow_hot_idle[c] >= s_vram_shadow_cooldown ||
                                   mem->shadow_client_map == NULL) {
                           cool_bits[w] |= bit;
                           cool_count++;
                        }
                     }
                     if (cool_count > 0) {
                        /* Re-arm PROT_READ WHILE holding mem->shadow_lock so no fault
                         * handler transition can race with clearing shadow_hot_bits. */
                        if (mem->shadow_client_map != NULL) {
                           uint8_t *cmap = (uint8_t *)mem->shadow_client_map;
                           uint32_t c = 0;
                           while (c < nchunks) {
                              if (!(cool_bits[c >> 6] & (1ULL << (c & 63u)))) {
                                 c++;
                                 continue;
                              }
                              uint32_t start = c;
                              while (c < nchunks && (cool_bits[c >> 6] & (1ULL << (c & 63u))))
                                 c++;
                              uint64_t off = (uint64_t)start << NVK_VRAM_SHADOW_CHUNK_SHIFT;
                              uint64_t end = MIN2(mem->base.size_B, (uint64_t)c << NVK_VRAM_SHADOW_CHUNK_SHIFT);
                              mprotect(cmap + off, (size_t)(end - off), PROT_READ);
                           }
                        }
                        for (uint32_t c = 0; c < nchunks; c++) {
                           const uint32_t w = c >> 6;
                           const uint64_t bit = 1ULL << (c & 63u);
                           if (cool_bits[w] & bit) {
                              mem->shadow_hot_bits[w] &= ~bit;
                              mem->shadow_hot_idle[c] = 0;
                           }
                        }
                        if (mem->shadow_hot_count >= cool_count)
                           mem->shadow_hot_count -= cool_count;
                        else
                           mem->shadow_hot_count = 0;
                        __atomic_fetch_sub(&g_shadow_hot_total, cool_count, __ATOMIC_SEQ_CST);
                        __atomic_fetch_add(&g_shadow_cool_rearms, cool_count, __ATOMIC_RELAXED);
                     }
                     pthread_mutex_unlock(&mem->shadow_lock);

                     /* Final diff flush catches any CPU write between pass 1 and PROT_READ. */
                     if (cool_count > 0) {
                        result = shadow_diff_and_upload_chunks(mem, cool_bits, NULL, NULL,
                                                               upload_fn, sync_fn, ctx,
                                                               &batch_bytes, &total_uploaded);
                     }
                  }
                  if (total_uploaded > before) {
                     synced_bufs++;
                     vb_promo_maybe_queue_demote(mem);
                  }
               }

               if (scratch != stack_buf)
                  free(scratch);
            }
         }
      }

      nvkmd_mem_unref(&mem->base);
   }

   if (mems != stack_mems)
      free(mems);

   if (total_uploaded > 0) {
      __sync_synchronize();
      __atomic_fetch_add(&g_shadow_sync_calls, 1ULL, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_shadow_bytes_uploaded, (uint64_t)total_uploaded, __ATOMIC_RELAXED);
      if (s_vram_shadow_log > 0) {
         fprintf(stderr,
                 "[nvk-shadow] synced %zu buffers, %.2f MiB (faults=%" PRIu64 " hot=%" PRIu64 " rearms=%" PRIu64 ")\n",
                 synced_bufs, total_uploaded / (1024.0 * 1024.0),
                 __atomic_load_n(&g_shadow_fault_count, __ATOMIC_RELAXED),
                 __atomic_load_n(&g_shadow_hot_total, __ATOMIC_RELAXED),
                 __atomic_load_n(&g_shadow_cool_rearms, __ATOMIC_RELAXED));
      }
   }

   __atomic_fetch_sub(&g_shadow_sync_in_flight, 1, __ATOMIC_ACQ_REL);
   pthread_mutex_unlock(&g_shadow_sync_lock);
   return result;
}
#else
VkResult
nvkmd_nvgpu_sync_shadow_buffers(struct nvkmd_dev *dev,
                                nvkmd_nvgpu_shadow_upload_fn upload_fn,
                                nvkmd_nvgpu_shadow_sync_fn sync_fn,
                                void *ctx)
{
   (void)dev; (void)upload_fn; (void)sync_fn; (void)ctx;
   return VK_SUCCESS;
}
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

struct diag_va_entry { uint64_t addr, size; uint8_t loc; /* 0=VRAM, 1=BAR1, 2=GART-U, 3=GART-RW, 4=GART-RO */ };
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
               g_diag_vas[i].loc == 4 ? "GART-RO" :
               g_diag_vas[i].loc == 3 ? "GART-RW" : "GART-U";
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
#ifdef __APPLE__
   fprintf(stderr,
           "[shadow-diag] allocs=%llu(%.1fMB) faults=%llu hot_chunks=%llu cool_rearms=%llu syncs=%llu uploaded=%.1fMB\n",
           (unsigned long long)__atomic_load_n(&g_shadow_alloc_count, __ATOMIC_RELAXED),
           __atomic_load_n(&g_shadow_alloc_bytes, __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           (unsigned long long)__atomic_load_n(&g_shadow_fault_count, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_shadow_hot_total, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_shadow_cool_rearms, __ATOMIC_RELAXED),
           (unsigned long long)__atomic_load_n(&g_shadow_sync_calls, __ATOMIC_RELAXED),
           __atomic_load_n(&g_shadow_bytes_uploaded, __ATOMIC_RELAXED) / (1024.0 * 1024.0));
#endif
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

static inline uint8_t
nvkmd_nvgpu_gart_cache_mode(enum nvkmd_mem_flags flags, bool caller_coherent)
{
   if (flags & NVKMD_MEM_SHARED)
      return NVGPU_VK_GART_UNCACHED;
   if (flags & NVKMD_MEM_GART_CACHED)
      return NVGPU_VK_GART_CACHED_RW;
   if (flags & NVKMD_MEM_GART_CACHED_RO)
      return NVGPU_VK_GART_CACHED_RO;
   if ((flags & NVKMD_MEM_LOCAL) && (flags & NVKMD_MEM_CAN_MAP) && !caller_coherent)
      return NVGPU_VK_GART_CACHED_RO;
   return NVGPU_VK_GART_UNCACHED;
}

#ifdef __APPLE__
static bool
nvkmd_init_shadow_backing(struct nvkmd_nvgpu_mem *mem, uint64_t size_B)
{
   const uint32_t nchunks =
      (uint32_t)((size_B + NVK_VRAM_SHADOW_CHUNK_B - 1) >> NVK_VRAM_SHADOW_CHUNK_SHIFT);
   const uint32_t nwords = (nchunks + 63u) >> 6;
   const uint64_t data_aligned = align64(size_B, 16384ULL);
   const uint64_t meta_bytes =
      sizeof(struct nvk_shadow_ext_meta) + (uint64_t)nwords * sizeof(uint64_t);
   const uint64_t meta_aligned = align64(meta_bytes, 16384ULL);
   const uint64_t total_shm_B = data_aligned + meta_aligned;
   int shm_fd = -1;
   void *shadow_ptr = MAP_FAILED;

   if (s_shadow_export_shm != 0) {
      for (int attempt = 0; attempt < 4; attempt++) {
         uint64_t seq = __atomic_fetch_add(&g_shadow_shm_seq, 1ULL, __ATOMIC_RELAXED);
         char name[32];
         snprintf(name, sizeof(name), "/nvkshd%u_%llx",
                  (unsigned)getpid(), (unsigned long long)seq);
         shm_fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
         if (shm_fd >= 0) {
            shm_unlink(name);
            fcntl(shm_fd, F_SETFD, FD_CLOEXEC);
            break;
         }
      }
      if (shm_fd >= 0) {
         if (ftruncate(shm_fd, (off_t)total_shm_B) == 0) {
            shadow_ptr = mmap(NULL, (size_t)total_shm_B, PROT_READ | PROT_WRITE,
                              MAP_SHARED, shm_fd, 0);
         }
         if (shadow_ptr == MAP_FAILED) {
            close(shm_fd);
            shm_fd = -1;
         }
      }
      if (shadow_ptr == MAP_FAILED)
         return false;
   } else {
      shadow_ptr = mmap(NULL, (size_t)size_B, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_ANONYMOUS, -1, 0);
      if (shadow_ptr == MAP_FAILED)
         return false;
   }

   const bool want_diff = (s_vram_shadow_cooldown > 0u || s_vram_shadow_trap_diff != 0);
   const bool want_hot = (s_vram_shadow_cooldown > 0u);
   uint64_t *bits = calloc(nwords, sizeof(uint64_t));
   uint64_t *hot_bits = want_hot ? calloc(nwords, sizeof(uint64_t)) : NULL;
   uint64_t *synced_bits = want_diff ? calloc(nwords, sizeof(uint64_t)) : NULL;
   uint16_t *hot_idle = want_hot ? calloc(nchunks, sizeof(uint16_t)) : NULL;
   void *ref_ptr = want_diff
                      ? mmap(NULL, (size_t)size_B, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
                      : NULL;
   if (!bits ||
       (want_diff && (!synced_bits || ref_ptr == MAP_FAILED)) ||
       (want_hot && (!hot_bits || !hot_idle))) {
      if (ref_ptr && ref_ptr != MAP_FAILED)
         munmap(ref_ptr, (size_t)size_B);
      free(hot_idle);
      free(synced_bits);
      free(hot_bits);
      free(bits);
      munmap(shadow_ptr, shm_fd >= 0 ? (size_t)total_shm_B : (size_t)size_B);
      if (shm_fd >= 0)
         close(shm_fd);
      return false;
   }

   if (shm_fd >= 0) {
      struct nvk_shadow_ext_meta *ext =
         (struct nvk_shadow_ext_meta *)((uint8_t *)shadow_ptr + data_aligned);
      ext->magic = NVK_SHADOW_EXT_META_MAGIC;
      ext->num_chunks = nchunks;
      ext->dirty_words = nwords;
      ext->has_dirty = 0;
      memset(ext->dirty_bits, 0, (size_t)nwords * sizeof(uint64_t));
      mem->shadow_shm_fd = shm_fd;
      mem->shadow_shm_total_B = total_shm_B;
      mem->shadow_ext_meta_off = data_aligned;
      __atomic_fetch_add(&g_shadow_ext_count, 1U, __ATOMIC_RELEASE);
   }

   pthread_mutex_init(&mem->shadow_lock, NULL);
   mem->is_vram_shadow = true;
   mem->gart_cpu_ptr = shadow_ptr;
   mem->shadow_ref_ptr = ref_ptr;
   mem->shadow_dirty_bits = bits;
   mem->shadow_hot_bits = hot_bits;
   mem->shadow_synced_bits = synced_bits;
   mem->shadow_hot_idle = hot_idle;
   mem->shadow_num_chunks = nchunks;
   mem->shadow_dirty_words = nwords;
   mem->shadow_dirty_count = 0;
   mem->shadow_hot_count = 0;
   mem->shadow_vram_zeroed = false;
   mem->shadow_client_map = NULL;
   return true;
}
#endif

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

#ifdef __APPLE__
   const bool allow_vram_shadow = nvkmd_nvgpu_vram_shadow_enabled() &&
                                  (flags & NVKMD_MEM_ALLOW_VRAM_SHADOW) != 0 &&
                                  (flags & NVKMD_MEM_GART) != 0 &&
                                  (flags & NVKMD_MEM_CAN_MAP) != 0 &&
                                  (flags & NVKMD_MEM_SHARED) == 0 &&
                                  (dev->base.pdev->debug_flags & NVK_DEBUG_FORCE_GART) == 0;
   const bool prefer_vram_upload = allow_vram_shadow &&
                                   s_upload_to_vram_enabled != 0 &&
                                   (flags & NVKMD_MEM_PREFER_VRAM_UPLOAD) != 0;
   /* Keep opportunistic BAR1 off by default: XNU kIOMapWriteCombineCache maps PCIe BAR1
    * as ARM64 Device-GRE, which raises synchronous alignment faults on DC ZVA (bzero/memset)
    * and unaligned 16-byte SIMD stores expected by generic HOST_VISIBLE|HOST_COHERENT memory.
    * Normal-WB-backed VRAM_SHADOW supports all CPU/SIMD ops and feeds GDDR7 at 1.01x VRAM speed. */
   bool try_opp_bar1 = false;
   if (s_upload_opp_bar1 != 0 && !want_bar1 && prefer_vram_upload &&
       dev->base.pdev->dev_info.bar_size_B > 0) {
      const uint64_t bar_size_B = dev->base.pdev->dev_info.bar_size_B;
      const uint64_t reserve_B = (s_upload_bar1_reserve_B >= 0)
                                    ? (uint64_t)s_upload_bar1_reserve_B
                                    : ((bar_size_B <= (512ULL << 20))
                                          ? (192ULL << 20)
                                          : (256ULL << 20));
      const uint64_t max_opp_bar1_B = (bar_size_B <= (512ULL << 20))
                                         ? (16ULL << 20)
                                         : bar_size_B;
      if (bar_size_B > reserve_B && size_B <= max_opp_bar1_B &&
          nvgpu_vk_get_bar1_used_active() + size_B <= (bar_size_B - reserve_B)) {
         try_opp_bar1 = true;
      }
   }
   bool want_vram_shadow = false;
   if (prefer_vram_upload && size_B >= NVK_VRAM_SHADOW_CHUNK_B) {
      want_vram_shadow = true;
   } else if (allow_vram_shadow && size_B >= s_vram_shadow_min_size_B) {
      const uint64_t gart_used = nvgpu_vk_get_gart_used_active();
      if (gart_used >= s_vram_shadow_threshold_B)
         want_vram_shadow = true;
   }
#else
   const bool allow_vram_shadow = false;
   const bool try_opp_bar1 = false;
   bool want_vram_shadow = false;
#endif

   /* Align all >= 2 MB VRAM, BAR1, and VRAM-shadow allocations to 2 MB so both
    * phys_or_iova and GPU VA hit the 2 MB PD0 huge-page fast path in nvgpu_mmu_map_ex()
    * (any < 2 MB remainder tail is mapped with 4 KB PTEs without inflating size_B). */
   if ((!use_gart || want_bar1 || try_opp_bar1 || want_vram_shadow) && size_B >= (2ULL << 20)) {
      align_B = MAX2(align_B, 2ULL << 20);
   }

   struct nvkmd_nvgpu_mem *mem = CALLOC_STRUCT(nvkmd_nvgpu_mem);
   if (mem == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   mem->shadow_shm_fd = -1;

   mem->pte_kind = pte_kind;
   mem->tile_mode = tile_mode;

   if ((want_bar1 || try_opp_bar1) &&
       nvgpu_vk_alloc_bar1(dev->nvgpu, size_B, align_B,
                           &mem->phys_or_iova, &mem->bar1_wc_ptr) == 0) {
      mem->is_bar1 = true;
      mem->is_gart = false;
      use_gart = false;
#ifdef __APPLE__
      const bool want_bar1_shadow = s_bar1_client_shadow != 0 &&
                                    (flags & NVKMD_MEM_ALLOW_BAR1_SHADOW) != 0 &&
                                    size_B >= NVK_VRAM_SHADOW_CHUNK_B &&
                                    shadow_exc_ensure_started();
      if (want_bar1_shadow && nvkmd_init_shadow_backing(mem, size_B)) {
         /* mem->gart_cpu_ptr holds Normal-WB host shadow; mem->bar1_wc_ptr holds WC BAR1. */
      } else {
         mem->gart_cpu_ptr = mem->bar1_wc_ptr;
      }
#else
      mem->gart_cpu_ptr = mem->bar1_wc_ptr;
#endif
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
      bool allocated_gart = false;
      if (!want_vram_shadow) {
         mem->is_gart = true;
         mem->gart_cache_mode = nvkmd_nvgpu_gart_cache_mode(flags, caller_coherent);
         if (nvgpu_vk_alloc_gart(dev->nvgpu, size_B, align_B,
                                 &mem->phys_or_iova, &mem->gart_cpu_ptr) == 0) {
            allocated_gart = true;
         } else if (allow_vram_shadow && size_B >= NVK_VRAM_SHADOW_CHUNK_B) {
            /* Seamless fallback to VRAM-shadow on DART exhaustion/fragmentation */
            want_vram_shadow = true;
            if (size_B >= (2ULL << 20))
               align_B = MAX2(align_B, 2ULL << 20);
         } else {
            fprintf(stderr, "[nvk-mem] alloc_gart failed (size=%" PRIu64 " align=%" PRIu64 ")\n", size_B, align_B);
            FREE(mem);
            return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "nvgpu_vk_alloc_gart(%" PRIu64 ") failed", size_B);
         }
      }

#ifdef __APPLE__
      if (!allocated_gart && want_vram_shadow) {
         mem->is_gart = false;
         mem->gart_cache_mode = NVGPU_VK_GART_UNCACHED;
         if (!shadow_exc_ensure_started()) {
            /* Fallback to real GART if Mach exception handler could not start */
            mem->is_gart = true;
            mem->gart_cache_mode = nvkmd_nvgpu_gart_cache_mode(flags, caller_coherent);
            if (nvgpu_vk_alloc_gart(dev->nvgpu, size_B, align_B,
                                    &mem->phys_or_iova, &mem->gart_cpu_ptr) != 0) {
               FREE(mem);
               return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                "nvgpu_vk_alloc_gart(%" PRIu64 ") failed (shadow init failed)", size_B);
            }
         } else {
            if (s_shadow_bar1_write != 0 &&
                dev->base.pdev->dev_info.bar_size_B >= (1ULL << 30) &&
                nvgpu_vk_get_bar1_used_active() + size_B <=
                   dev->base.pdev->dev_info.bar_size_B - (256ULL << 20)) {
               if (nvgpu_vk_alloc_bar1(dev->nvgpu, size_B, align_B,
                                       &mem->phys_or_iova, &mem->bar1_wc_ptr) == 0) {
                  mem->is_bar1 = true;
               }
            }
            if (!mem->is_bar1 &&
                nvgpu_vk_alloc_vram(dev->nvgpu, size_B, align_B,
                                    &mem->phys_or_iova) != 0) {
               fprintf(stderr, "[nvk-shadow] alloc_vram failed (size=%" PRIu64 ")\n", size_B);
               FREE(mem);
               return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                "nvgpu_vk_alloc_vram(%" PRIu64 ") failed for shadow overflow", size_B);
            }
            if (!nvkmd_init_shadow_backing(mem, size_B)) {
               if (mem->is_bar1) {
                  nvgpu_vk_free_bar1(dev->nvgpu, mem->phys_or_iova, size_B);
                  mem->is_bar1 = false;
                  mem->bar1_wc_ptr = NULL;
               } else {
                  nvgpu_vk_free_vram(dev->nvgpu, mem->phys_or_iova, size_B);
               }
               mem->phys_or_iova = 0;
               if (s_shadow_export_shm != 0) {
                  mem->is_gart = true;
                  mem->gart_cache_mode = nvkmd_nvgpu_gart_cache_mode(flags, caller_coherent);
                  if (nvgpu_vk_alloc_gart(dev->nvgpu, size_B, align_B,
                                          &mem->phys_or_iova, &mem->gart_cpu_ptr) != 0) {
                     FREE(mem);
                     return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                      "nvgpu_vk_alloc_gart(%" PRIu64 ") failed (shm fallback)", size_B);
                  }
               } else {
                  FREE(mem);
                  return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
               }
            }
         }
      }
#endif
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

#ifdef __APPLE__
   if (mem->is_vram_shadow) {
      pthread_rwlock_wrlock(&g_shadow_rwlock);
      list_addtail(&mem->shadow_link, &g_shadow_list);
      g_shadow_alloc_count++;
      g_shadow_alloc_bytes += size_B;
      const uint64_t cnt = g_shadow_alloc_count;
      const uint64_t tot = g_shadow_alloc_bytes;
      pthread_rwlock_unlock(&g_shadow_rwlock);
      if (cnt == 1 || s_vram_shadow_log > 0) {
         fprintf(stderr,
                 "[nvk-shadow] overflow #%llu: size=%.1f MiB va=0x%" PRIx64
                 " (total_shadow=%.1f MiB, live_gart=%.1f MiB)\n",
                 (unsigned long long)cnt, size_B / (1024.0 * 1024.0),
                 mem->base.va->addr, tot / (1024.0 * 1024.0),
                 nvgpu_vk_get_gart_used_active() / (1024.0 * 1024.0));
      }
   } else if (s_auto_vram_promote != 0 && s_shadow_export_shm == 0 &&
              allow_vram_shadow && mem->is_gart && !mem->is_bar1 &&
              size_B >= (512ULL << 10) && size_B <= (128ULL << 20)) {
      pthread_mutex_lock(&g_vb_promo_lock);
      for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
         if (g_vb_promo_cands[i].state == 0U) {
            g_vb_promo_cands[i].mem = mem;
            g_vb_promo_cands[i].va_start = mem->base.va->addr;
            g_vb_promo_cands[i].va_end = mem->base.va->addr + size_B;
            g_vb_promo_cands[i].size_B = size_B;
            __atomic_store_n(&g_vb_promo_cands[i].hits, 0U, __ATOMIC_RELAXED);
            __atomic_store_n(&g_vb_promo_cands[i].state, 1U, __ATOMIC_RELEASE);
            vb_promo_refresh_active_locked();
            break;
         }
      }
      pthread_mutex_unlock(&g_vb_promo_lock);
   }
#endif

   if (diag_depth_mem_on()) {
      uint8_t loc = mem->is_bar1 ? 1
         : (mem->is_gart
            ? (mem->gart_cache_mode == NVGPU_VK_GART_CACHED_RO ? 4
               : (mem->gart_cache_mode == NVGPU_VK_GART_CACHED_RW ? 3 : 2))
            : 0);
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
   if (mem->is_vram_shadow) {
#ifdef __APPLE__
      pthread_mutex_destroy(&mem->shadow_lock);
      if (mem->gart_cpu_ptr)
         munmap(mem->gart_cpu_ptr, mem->shadow_shm_fd >= 0 ? (size_t)mem->shadow_shm_total_B : (size_t)size_B);
      if (mem->shadow_shm_fd >= 0) {
         close(mem->shadow_shm_fd);
         mem->shadow_shm_fd = -1;
         __atomic_fetch_sub(&g_shadow_ext_count, 1U, __ATOMIC_RELEASE);
      }
      if (mem->shadow_ref_ptr) {
         munmap(mem->shadow_ref_ptr, (size_t)size_B);
         mem->shadow_ref_ptr = NULL;
      }
      free(mem->shadow_hot_idle);
      free(mem->shadow_synced_bits);
      free(mem->shadow_hot_bits);
      free(mem->shadow_dirty_bits);
#endif
      if (mem->is_bar1)
         nvgpu_vk_free_bar1(dev->nvgpu, mem->phys_or_iova, size_B);
      else
         nvgpu_vk_free_vram(dev->nvgpu, mem->phys_or_iova, size_B);
   } else if (mem->is_bar1)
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
   mem->shadow_shm_fd = -1;

   uint64_t align_B = MAX2(va_align_B, dev->base.pdev->bind_align_B);
   uint64_t size_B = align64(imp.size, align_B);

   mem->is_gart = imp.is_gart;
   mem->is_bar1 = false;
   mem->gart_cache_mode = NVGPU_VK_GART_UNCACHED;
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
      uint8_t loc = mem->is_bar1 ? 1
         : (mem->is_gart
            ? (mem->gart_cache_mode == NVGPU_VK_GART_CACHED_RO ? 4
               : (mem->gart_cache_mode == NVGPU_VK_GART_CACHED_RW ? 3 : 2))
            : 0);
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

#ifdef __APPLE__
   pthread_mutex_lock(&g_vb_promo_lock);
   for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
      if (g_vb_promo_cands[i].mem == mem) {
         uint32_t prev_st = __atomic_exchange_n(&g_vb_promo_cands[i].state, 0U, __ATOMIC_ACQ_REL);
         g_vb_promo_cands[i].mem = NULL;
         g_vb_promo_cands[i].va_start = 0ULL;
         g_vb_promo_cands[i].va_end = 0ULL;
         g_vb_promo_cands[i].size_B = 0ULL;
         if (prev_st == 2U && __atomic_load_n(&g_vb_promo_pending, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
      }
   }
   if (mem->gart_client_map) {
      nvk_demoted_unregister_range((uintptr_t)mem->gart_client_map, (size_t)mem->base.size_B);
   }
   if (mem->promoted_gart_iova != 0ULL) {
      g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, mem->base.size_B);
   }
   vb_promo_refresh_active_locked();
   pthread_mutex_unlock(&g_vb_promo_lock);

   if (mem->is_vram_shadow) {
      pthread_rwlock_wrlock(&g_shadow_rwlock);
      list_del(&mem->shadow_link);
      if (g_shadow_alloc_bytes >= mem->base.size_B)
         g_shadow_alloc_bytes -= mem->base.size_B;
      pthread_rwlock_unlock(&g_shadow_rwlock);

      pthread_mutex_lock(&mem->shadow_lock);
      if (__atomic_load_n(&mem->promo_demote_queued, __ATOMIC_RELAXED)) {
         __atomic_store_n(&mem->promo_demote_queued, false, __ATOMIC_RELEASE);
         if (__atomic_load_n(&g_vb_demote_pending, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_vb_demote_pending, 1U, __ATOMIC_RELEASE);
      }
      __atomic_store_n(&mem->shadow_client_map, NULL, __ATOMIC_RELEASE);
      if (mem->shadow_dirty_count > 0) {
         __atomic_fetch_sub(&g_shadow_dirty_total, mem->shadow_dirty_count, __ATOMIC_RELEASE);
         mem->shadow_dirty_count = 0;
      }
      if (mem->shadow_hot_count > 0) {
         __atomic_fetch_sub(&g_shadow_hot_total, mem->shadow_hot_count, __ATOMIC_RELEASE);
         mem->shadow_hot_count = 0;
      }
      pthread_mutex_unlock(&mem->shadow_lock);
      pthread_mutex_destroy(&mem->shadow_lock);

      /* Never munmap a pointer inside a persistent DART GART slab. */
      if (mem->gart_cpu_ptr && mem->promoted_gart_iova == 0ULL) {
         munmap(mem->gart_cpu_ptr, mem->shadow_shm_fd >= 0 ? (size_t)mem->shadow_shm_total_B : (size_t)mem->base.size_B);
      }
      mem->gart_cpu_ptr = NULL;
      if (mem->shadow_ref_ptr) {
         munmap(mem->shadow_ref_ptr, (size_t)mem->base.size_B);
         mem->shadow_ref_ptr = NULL;
      }
      if (mem->shadow_shm_fd >= 0) {
         close(mem->shadow_shm_fd);
         mem->shadow_shm_fd = -1;
         __atomic_fetch_sub(&g_shadow_ext_count, 1U, __ATOMIC_RELEASE);
      }
      free(mem->shadow_hot_idle);
      mem->shadow_hot_idle = NULL;
      free(mem->shadow_synced_bits);
      mem->shadow_synced_bits = NULL;
      free(mem->shadow_hot_bits);
      mem->shadow_hot_bits = NULL;
      free(mem->shadow_dirty_bits);
      mem->shadow_dirty_bits = NULL;
   }
#endif

   if (diag_depth_mem_on() && mem->base.va)
      diag_va_del(mem->base.va->addr);
   nvkmd_va_free(mem->base.va);
#ifdef __APPLE__
   if (mem->promoted_gart_iova != 0ULL) {
      nvgpu_vk_free_gart(dev->nvgpu, mem->promoted_gart_iova, mem->base.size_B);
      mem->promoted_gart_iova = 0ULL;
   }
#endif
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

   if ((!mem->is_gart && !mem->is_bar1 && !mem->is_vram_shadow) || !mem->gart_cpu_ptr)
      return vk_error(log_obj, VK_ERROR_MEMORY_MAP_FAILED);

   /* Fast path for internal NVK kernel mappings (client mappings always get a
    * Mach VM alias so placed maps and UNMAP_RESERVE overmaps are uniform). */
   if (!(map_flags & (NVKMD_MEM_MAP_FIXED | NVKMD_MEM_MAP_CLIENT))) {
#ifdef __APPLE__
      if (mem->is_bar1 && !mem->is_vram_shadow) {
         pthread_once(&g_shadow_exc_once, shadow_exc_init_once);
         nvk_bar1_register_range((uintptr_t)mem->gart_cpu_ptr, (size_t)mem->base.size_B);
      }
#endif
      *map_out = mem->gart_cpu_ptr;
      return VK_SUCCESS;
   }

#ifdef __APPLE__
   /* Client vkMapMemory / VK_EXT_map_memory_placed: create a zero-copy coherent
    * Mach VM alias over the DART slab or VRAM-shadow host backing so placed maps,
    * UNMAP_RESERVE overmaps, and PROT_READ dirty-page traps work cleanly without
    * ever disturbing the underlying persistent mapping. */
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
                                    FALSE /* copy=FALSE -> shared physical pages */,
                                    &cur_prot,
                                    &max_prot,
                                    VM_INHERIT_NONE);
   if (kr == KERN_SUCCESS) {
      void *alias = (void *)(uintptr_t)dst;
      if (mem->is_vram_shadow) {
         if (mprotect(alias, (size_t)mem->base.size_B, PROT_READ) != 0) {
            if (!(map_flags & NVKMD_MEM_MAP_FIXED))
               munmap(alias, (size_t)mem->base.size_B);
            return vk_error(log_obj, VK_ERROR_MEMORY_MAP_FAILED);
         }
         pthread_mutex_lock(&mem->shadow_lock);
         __atomic_store_n(&mem->shadow_client_map, alias, __ATOMIC_RELEASE);
         pthread_mutex_unlock(&mem->shadow_lock);
      } else if (mem->is_bar1 && !mem->is_vram_shadow) {
         pthread_once(&g_shadow_exc_once, shadow_exc_init_once);
         nvk_bar1_register_range((uintptr_t)alias, (size_t)mem->base.size_B);
      } else if (mem->is_gart && !mem->is_vram_shadow) {
         pthread_mutex_lock(&g_vb_promo_lock);
         if (mem->gart_client_map_count == 0U)
            mem->gart_client_map = alias;
         mem->gart_client_map_count++;
         pthread_mutex_unlock(&g_vb_promo_lock);
      }
      *map_out = alias;
      return VK_SUCCESS;
   }
   if ((map_flags & NVKMD_MEM_MAP_FIXED) || mem->is_vram_shadow) {
      return vk_errorf(log_obj, VK_ERROR_MEMORY_MAP_FAILED,
                       "mach_vm_remap(%s %p, size=%" PRIu64 ") failed: kr=%d",
                       (map_flags & NVKMD_MEM_MAP_FIXED) ? "FIXED" : "SHADOW",
                       fixed_addr, mem->base.size_B, (int)kr);
   }
#else
   if (map_flags & NVKMD_MEM_MAP_FIXED)
      return vk_error(log_obj, VK_ERROR_MEMORY_MAP_FAILED);
#endif

   *map_out = mem->gart_cpu_ptr;
#ifdef __APPLE__
   if (mem->is_bar1 && !mem->is_vram_shadow) {
      pthread_once(&g_shadow_exc_once, shadow_exc_init_once);
      nvk_bar1_register_range((uintptr_t)mem->gart_cpu_ptr, (size_t)mem->base.size_B);
   }
#endif
   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_mem_unmap(struct nvkmd_mem *_mem,
                      enum nvkmd_mem_map_flags flags,
                      void *map)
{
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);

#ifdef __APPLE__
   if (map) {
      nvk_demoted_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
   }
   if (mem->is_bar1 && !mem->is_vram_shadow && map) {
      nvk_bar1_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
   }
   if (map && mem->gart_client_map_count > 0U) {
      pthread_mutex_lock(&g_vb_promo_lock);
      if (map == mem->gart_client_map)
         mem->gart_client_map = NULL;
      if (mem->gart_client_map_count > 0U)
         mem->gart_client_map_count--;
      pthread_mutex_unlock(&g_vb_promo_lock);
   }
   if (mem->is_vram_shadow && (flags & NVKMD_MEM_MAP_CLIENT)) {
      pthread_mutex_lock(&mem->shadow_lock);
      if (mem->shadow_client_map == map) {
         __atomic_store_n(&mem->shadow_client_map, NULL, __ATOMIC_RELEASE);
         if (mem->shadow_hot_count > 0 && mem->shadow_hot_bits != NULL) {
            uint32_t added = 0;
            for (uint32_t w = 0; w < mem->shadow_dirty_words; w++) {
               uint64_t fresh = mem->shadow_hot_bits[w] & ~mem->shadow_dirty_bits[w];
               if (fresh) {
                  mem->shadow_dirty_bits[w] |= fresh;
                  added += (uint32_t)__builtin_popcountll(fresh);
               }
               mem->shadow_hot_bits[w] = 0;
            }
            if (added > 0) {
               mem->shadow_dirty_count += added;
               __atomic_fetch_add(&g_shadow_dirty_total, added, __ATOMIC_RELEASE);
            }
            __atomic_fetch_sub(&g_shadow_hot_total, mem->shadow_hot_count, __ATOMIC_RELEASE);
            mem->shadow_hot_count = 0;
            if (mem->shadow_hot_idle)
               memset(mem->shadow_hot_idle, 0, mem->shadow_num_chunks * sizeof(uint16_t));
         }
      }
      pthread_mutex_unlock(&mem->shadow_lock);
   }
#else
   (void)flags;
#endif

   /* Unmap Mach VM alias if distinct from the persistent backing mapping. */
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

#ifdef __APPLE__
   if (map) {
      nvk_demoted_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
   }
   if (mem->is_bar1 && !mem->is_vram_shadow && map) {
      nvk_bar1_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
   }
   if (map && mem->gart_client_map_count > 0U) {
      pthread_mutex_lock(&g_vb_promo_lock);
      if (map == mem->gart_client_map)
         mem->gart_client_map = NULL;
      if (mem->gart_client_map_count > 0U)
         mem->gart_client_map_count--;
      pthread_mutex_unlock(&g_vb_promo_lock);
   }
   if (mem->is_vram_shadow) {
      pthread_mutex_lock(&mem->shadow_lock);
      if (mem->shadow_client_map == map) {
         __atomic_store_n(&mem->shadow_client_map, NULL, __ATOMIC_RELEASE);
         if (mem->shadow_hot_count > 0 && mem->shadow_hot_bits != NULL) {
            uint32_t added = 0;
            for (uint32_t w = 0; w < mem->shadow_dirty_words; w++) {
               uint64_t fresh = mem->shadow_hot_bits[w] & ~mem->shadow_dirty_bits[w];
               if (fresh) {
                  mem->shadow_dirty_bits[w] |= fresh;
                  added += (uint32_t)__builtin_popcountll(fresh);
               }
               mem->shadow_hot_bits[w] = 0;
            }
            if (added > 0) {
               mem->shadow_dirty_count += added;
               __atomic_fetch_add(&g_shadow_dirty_total, added, __ATOMIC_RELEASE);
            }
            __atomic_fetch_sub(&g_shadow_hot_total, mem->shadow_hot_count, __ATOMIC_RELEASE);
            mem->shadow_hot_count = 0;
            if (mem->shadow_hot_idle)
               memset(mem->shadow_hot_idle, 0, mem->shadow_num_chunks * sizeof(uint16_t));
         }
      }
      pthread_mutex_unlock(&mem->shadow_lock);
   }
#endif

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
#ifdef __APPLE__
   struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(_mem);
   if (mem->is_vram_shadow)
      shadow_mark_range_dirty(mem, offset_B, range_B);
#else
   (void)_mem;
   (void)offset_B;
   (void)range_B;
#endif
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

#ifdef __APPLE__
VkResult
nvkmd_nvgpu_promote_pending_vram_shadow(struct nvkmd_dev *dev,
                                        VkResult (*sync_queue_fn)(void *ctx),
                                        nvkmd_nvgpu_shadow_upload_fn upload_fn,
                                        nvkmd_nvgpu_shadow_sync_fn sync_fn,
                                        void *ctx)
{
   if (!nvkmd_nvgpu_has_pending_vram_promotions())
      return VK_SUCCESS;

   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev);
   VkResult result = VK_SUCCESS;
   bool queue_synced = false;
   pthread_mutex_lock(&g_shadow_sync_lock);

   /* Phase A: Drain queued in-place demotions of high-churn ring slabs back to GART_RO. */
   while (__atomic_load_n(&g_vb_demote_pending, __ATOMIC_ACQUIRE) != 0U) {
      struct nvkmd_nvgpu_mem *mem = NULL;

      pthread_rwlock_rdlock(&g_shadow_rwlock);
      list_for_each_entry(struct nvkmd_nvgpu_mem, cand, &g_shadow_list, shadow_link) {
         if (cand->base.dev != dev)
            continue;
         if (!__atomic_load_n(&cand->promo_demote_queued, __ATOMIC_ACQUIRE) ||
             cand->promoted_gart_iova == 0ULL)
            continue;
         if (nvkmd_mem_try_ref(&cand->base)) {
            mem = cand;
            break;
         }
      }
      pthread_rwlock_unlock(&g_shadow_rwlock);

      if (!mem)
         break;

      if (!queue_synced && sync_queue_fn) {
         result = sync_queue_fn(ctx);
         if (result != VK_SUCCESS) {
            nvkmd_mem_unref(&mem->base);
            break;
         }
         if (sync_fn) {
            result = sync_fn(ctx);
            if (result != VK_SUCCESS) {
               nvkmd_mem_unref(&mem->base);
               break;
            }
         }
         queue_synced = true;
      }

      const uint64_t size_B = mem->base.size_B;
      void *cmap = __atomic_load_n(&mem->shadow_client_map, __ATOMIC_ACQUIRE);
      if (cmap)
         nvk_demoted_register_range((uintptr_t)cmap, (size_t)size_B);

      pthread_mutex_lock(&mem->shadow_lock);
      if (mem->shadow_client_map != NULL)
         mprotect(mem->shadow_client_map, (size_t)size_B, PROT_READ | PROT_WRITE);
      __atomic_store_n(&mem->shadow_client_map, NULL, __ATOMIC_RELEASE);
      if (mem->shadow_dirty_count > 0) {
         __atomic_fetch_sub(&g_shadow_dirty_total, mem->shadow_dirty_count, __ATOMIC_SEQ_CST);
         mem->shadow_dirty_count = 0;
      }
      if (mem->shadow_hot_count > 0) {
         __atomic_fetch_sub(&g_shadow_hot_total, mem->shadow_hot_count, __ATOMIC_SEQ_CST);
         mem->shadow_hot_count = 0;
      }
      const uint32_t subs = mem->promo_dirty_submits;
      const uint32_t flts = mem->promo_fault_count;
      __atomic_store_n(&mem->promo_demote_queued, false, __ATOMIC_RELEASE);
      if (__atomic_load_n(&g_vb_demote_pending, __ATOMIC_RELAXED) > 0U)
         __atomic_fetch_sub(&g_vb_demote_pending, 1U, __ATOMIC_RELEASE);
      pthread_mutex_unlock(&mem->shadow_lock);

      const uint64_t gart_iova = mem->promoted_gart_iova;
      const uint64_t old_vram_pa = mem->phys_or_iova;
      if (nvgpu_vk_va_bind_mode(nvdev->nvgpu, mem->base.va->addr, gart_iova, size_B,
                                true, mem->gart_cache_mode, mem->pte_kind, true) != 0) {
         fprintf(stderr, "[nvk-promote] demote va_bind_mode failed va=0x%" PRIx64 "\n",
                 mem->base.va->addr);
         nvkmd_mem_unref(&mem->base);
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         break;
      }
      nvgpu_vk_flush_binds(nvdev->nvgpu);

      pthread_rwlock_wrlock(&g_shadow_rwlock);
      list_del(&mem->shadow_link);
      if (g_shadow_alloc_bytes >= size_B)
         g_shadow_alloc_bytes -= size_B;
      mem->is_vram_shadow = false;
      mem->is_gart = true;
      pthread_rwlock_unlock(&g_shadow_rwlock);

      mem->phys_or_iova = gart_iova;
      mem->promoted_gart_iova = 0ULL;

      if (diag_depth_mem_on()) {
         const uint8_t loc = (mem->gart_cache_mode == NVGPU_VK_GART_CACHED_RO ? 4
                              : (mem->gart_cache_mode == NVGPU_VK_GART_CACHED_RW ? 3 : 2));
         pthread_mutex_lock(&g_diag_lock);
         for (size_t k = 0; k < g_diag_va_cnt; k++) {
            if (g_diag_vas[k].addr == mem->base.va->addr) {
               g_diag_vas[k].loc = loc;
               break;
            }
         }
         pthread_mutex_unlock(&g_diag_lock);
      }

      nvgpu_vk_free_vram(nvdev->nvgpu, old_vram_pa, size_B);
      if (mem->shadow_ref_ptr) {
         munmap(mem->shadow_ref_ptr, (size_t)size_B);
         mem->shadow_ref_ptr = NULL;
      }
      free(mem->shadow_hot_idle);
      mem->shadow_hot_idle = NULL;
      free(mem->shadow_synced_bits);
      mem->shadow_synced_bits = NULL;
      free(mem->shadow_hot_bits);
      mem->shadow_hot_bits = NULL;
      free(mem->shadow_dirty_bits);
      mem->shadow_dirty_bits = NULL;
      pthread_mutex_destroy(&mem->shadow_lock);

      pthread_mutex_lock(&g_vb_promo_lock);
      g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
      vb_promo_refresh_active_locked();
      pthread_mutex_unlock(&g_vb_promo_lock);

      fprintf(stderr,
              "[nvk-promote] Demoted high-churn ring slab va=0x%" PRIx64
              " (%.1f MiB, %u dirty_submits, %u faults) -> GART_RO\n",
              mem->base.va->addr, size_B / (1024.0 * 1024.0), subs, flts);

      nvkmd_mem_unref(&mem->base);
   }

   /* Phase B: Promote hot GART VB/IB buffers in place to GDDR7 VRAM_SHADOW. */
   for (; result == VK_SUCCESS;) {
      struct nvkmd_nvgpu_mem *mem = NULL;
      uint64_t size_B = 0;
      uint32_t bind_hits = 0;
      void *client_map = NULL;
      bool reserved = false;

      pthread_mutex_lock(&g_vb_promo_lock);
      for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
         struct vb_promo_cand *c = &g_vb_promo_cands[i];
         if (__atomic_load_n(&c->state, __ATOMIC_ACQUIRE) != 2U)
            continue;
         struct nvkmd_nvgpu_mem *cand = c->mem;
         if (!cand || cand->base.dev != dev)
            continue;
         __atomic_store_n(&c->state, 0U, __ATOMIC_RELEASE);
         c->mem = NULL;
         c->va_start = 0ULL;
         c->va_end = 0ULL;
         size_B = c->size_B;
         c->size_B = 0ULL;
         bind_hits = c->hits;
         if (__atomic_load_n(&g_vb_promo_pending, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
         if (nvkmd_mem_try_ref(&cand->base)) {
            if (cand->is_gart && !cand->is_bar1 && !cand->is_vram_shadow &&
                cand->gart_client_map != NULL && cand->gart_client_map_count == 1U &&
                cand->base.va != NULL && cand->gart_cpu_ptr != NULL &&
                g_vb_promo_bytes + size_B <= s_vb_promo_budget_B) {
               g_vb_promo_bytes += size_B;
               client_map = cand->gart_client_map;
               mem = cand;
               reserved = true;
               vb_promo_refresh_active_locked();
               break;
            }
            nvkmd_mem_unref(&cand->base);
         }
         vb_promo_refresh_active_locked();
      }
      pthread_mutex_unlock(&g_vb_promo_lock);

      if (!mem)
         break;

      if (!shadow_exc_ensure_started()) {
         if (reserved) {
            pthread_mutex_lock(&g_vb_promo_lock);
            g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
            vb_promo_refresh_active_locked();
            pthread_mutex_unlock(&g_vb_promo_lock);
         }
         nvkmd_mem_unref(&mem->base);
         continue;
      }

      const uint64_t vram_total = dev->pdev ? dev->pdev->dev_info.vram_size_B : 0ULL;
      const uint64_t eff_reserve = (vram_total > 0ULL)
                                   ? MIN2(s_vb_promo_reserve_B, vram_total >> 2)
                                   : 0ULL;
      if (vram_total > 0ULL && eff_reserve > 0ULL) {
         const uint64_t vram_used = nvgpu_vk_get_vram_used(nvdev->nvgpu);
         if (vram_used + size_B + eff_reserve > vram_total) {
            pthread_mutex_lock(&g_vb_promo_lock);
            g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
            vb_promo_refresh_active_locked();
            pthread_mutex_unlock(&g_vb_promo_lock);
            nvkmd_mem_unref(&mem->base);
            continue;
         }
      }

      uint64_t vram_pa = 0;
      const uint64_t align_B = MAX2(mem->base.bind_align_B, 2ULL << 20);
      if (nvgpu_vk_alloc_vram(nvdev->nvgpu, size_B, align_B, &vram_pa) != 0) {
         pthread_mutex_lock(&g_vb_promo_lock);
         g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
         vb_promo_refresh_active_locked();
         pthread_mutex_unlock(&g_vb_promo_lock);
         nvkmd_mem_unref(&mem->base);
         continue;
      }

      const uint32_t nchunks =
         (uint32_t)((size_B + NVK_VRAM_SHADOW_CHUNK_B - 1) >> NVK_VRAM_SHADOW_CHUNK_SHIFT);
      const uint32_t nwords = (nchunks + 63u) >> 6;
      const bool want_hot = (s_vram_shadow_cooldown > 0u);
      const bool want_diff = (want_hot || s_vram_shadow_trap_diff != 0);
      uint64_t *bits = calloc(nwords, sizeof(uint64_t));
      uint64_t *synced_bits = want_diff ? calloc(nwords, sizeof(uint64_t)) : NULL;
      uint64_t *hot_bits = want_hot ? calloc(nwords, sizeof(uint64_t)) : NULL;
      uint16_t *hot_idle = want_hot ? calloc(nchunks, sizeof(uint16_t)) : NULL;
      void *ref_ptr = want_diff
                         ? mmap(NULL, (size_t)size_B, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
                         : NULL;
      if (!bits ||
          (want_diff && (!synced_bits || ref_ptr == MAP_FAILED)) ||
          (want_hot && (!hot_bits || !hot_idle))) {
         if (ref_ptr && ref_ptr != MAP_FAILED)
            munmap(ref_ptr, (size_t)size_B);
         free(hot_idle);
         free(hot_bits);
         free(synced_bits);
         free(bits);
         nvgpu_vk_free_vram(nvdev->nvgpu, vram_pa, size_B);
         pthread_mutex_lock(&g_vb_promo_lock);
         g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
         vb_promo_refresh_active_locked();
         pthread_mutex_unlock(&g_vb_promo_lock);
         nvkmd_mem_unref(&mem->base);
         continue;
      }

      if (!queue_synced && sync_queue_fn) {
         result = sync_queue_fn(ctx);
         if (result != VK_SUCCESS) {
            if (ref_ptr)
               munmap(ref_ptr, (size_t)size_B);
            free(hot_idle);
            free(hot_bits);
            free(synced_bits);
            free(bits);
            nvgpu_vk_free_vram(nvdev->nvgpu, vram_pa, size_B);
            pthread_mutex_lock(&g_vb_promo_lock);
            g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
            vb_promo_refresh_active_locked();
            pthread_mutex_unlock(&g_vb_promo_lock);
            nvkmd_mem_unref(&mem->base);
            break;
         }
         queue_synced = true;
      }

      if (synced_bits)
         memset(synced_bits, 0xFF, (size_t)nwords * sizeof(uint64_t));

      pthread_mutex_init(&mem->shadow_lock, NULL);
      mem->shadow_ref_ptr = ref_ptr;
      mem->shadow_dirty_bits = bits;
      mem->shadow_hot_bits = hot_bits;
      mem->shadow_synced_bits = synced_bits;
      mem->shadow_hot_idle = hot_idle;
      mem->shadow_num_chunks = nchunks;
      mem->shadow_dirty_words = nwords;
      mem->shadow_dirty_count = 0;
      mem->shadow_hot_count = 0;
      mem->shadow_vram_zeroed = true;
      mem->promoted_gart_iova = mem->phys_or_iova;
      mem->promo_fault_count = 0U;
      mem->promo_dirty_submits = 0U;
      mem->promo_demote_queued = false;
      mem->shadow_client_map = client_map;

      pthread_rwlock_wrlock(&g_shadow_rwlock);
      pthread_mutex_lock(&mem->shadow_lock);
      list_addtail(&mem->shadow_link, &g_shadow_list);
      g_shadow_alloc_count++;
      g_shadow_alloc_bytes += size_B;
      mem->is_vram_shadow = true;
      mprotect(client_map, (size_t)size_B, PROT_READ);
      pthread_mutex_unlock(&mem->shadow_lock);
      pthread_rwlock_unlock(&g_shadow_rwlock);

      const uint8_t *src_ptr = ref_ptr ? (const uint8_t *)ref_ptr : (const uint8_t *)mem->gart_cpu_ptr;
      if (ref_ptr)
         memcpy(ref_ptr, mem->gart_cpu_ptr, (size_t)size_B);

      if (nvgpu_vk_va_bind_mode(nvdev->nvgpu, mem->base.va->addr, vram_pa, size_B,
                                false, NVGPU_VK_GART_UNCACHED, mem->pte_kind, true) != 0) {
         fprintf(stderr, "[nvk-promote] va_bind_mode failed va=0x%" PRIx64 " (%.1f MiB)\n",
                 mem->base.va->addr, size_B / (1024.0 * 1024.0));
         nvkmd_mem_unref(&mem->base);
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         break;
      }
      nvgpu_vk_flush_binds(nvdev->nvgpu);
      mem->phys_or_iova = vram_pa;
      mem->is_gart = false;

      if (diag_depth_mem_on()) {
         pthread_mutex_lock(&g_diag_lock);
         for (size_t k = 0; k < g_diag_va_cnt; k++) {
            if (g_diag_vas[k].addr == mem->base.va->addr) {
               g_diag_vas[k].loc = 0;
               break;
            }
         }
         pthread_mutex_unlock(&g_diag_lock);
      }

      uint64_t off = 0;
      while (off < size_B && result == VK_SUCCESS) {
         const size_t slice = (size_t)MIN2(size_B - off, NVK_VRAM_SHADOW_SYNC_BATCH_B);
         result = upload_fn(ctx, mem->base.va->addr + off, src_ptr + off, slice);
         if (result != VK_SUCCESS)
            break;
         off += slice;
         if (sync_fn)
            result = sync_fn(ctx);
      }

      fprintf(stderr,
              "[nvk-promote] Promoted hot GART geom buffer va=0x%" PRIx64
              " (%.1f MiB, %u binds) -> GDDR7 VRAM\n",
              mem->base.va->addr, size_B / (1024.0 * 1024.0), bind_hits);

      nvkmd_mem_unref(&mem->base);
      if (result != VK_SUCCESS)
         break;
   }

   pthread_mutex_unlock(&g_shadow_sync_lock);
   return result;
}
#else
void nvkmd_nvgpu_record_vb_va(uint64_t va) { (void)va; }
bool nvkmd_nvgpu_has_pending_vram_promotions(void) { return false; }
VkResult nvkmd_nvgpu_promote_pending_vram_shadow(struct nvkmd_dev *dev,
                                                 VkResult (*sync_queue_fn)(void *ctx),
                                                 nvkmd_nvgpu_shadow_upload_fn upload_fn,
                                                 nvkmd_nvgpu_shadow_sync_fn sync_fn,
                                                 void *ctx)
{
   (void)dev; (void)sync_queue_fn; (void)upload_fn; (void)sync_fn; (void)ctx;
   return VK_SUCCESS;
}
#endif
