/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"
#include "util/os_time.h"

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
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include "nvk_bar1_align_emu.h"
#endif
#if defined(__x86_64__)
#include <emmintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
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

#define NVK_VRAM_SHADOW_DIFF_BLOCK_B 4096ULL /* 4 KiB outer snapshot diff block */
#define NVK_VRAM_SHADOW_SUBBLOCK_B   1024ULL /* 1 KiB inner snapshot diff sub-block */
#define NVK_VRAM_SHADOW_SYNC_BATCH_B (16ULL << 20) /* Cap upload stream GART at <= 16 MiB */

static uint32_t s_shadow_chunk_shift = 16u;
static uint64_t s_shadow_chunk_B = (1ULL << 16);
static uint64_t s_mprotect_gap_B = 1024ULL << 10;

uint32_t
nvkmd_nvgpu_shadow_chunk_kb(void)
{
   return (uint32_t)(s_shadow_chunk_B >> 10);
}

static int s_vram_shadow_enabled = -1;
static int s_upload_to_vram_enabled = 0;
static int s_upload_opp_bar1 = 0;
static int64_t s_upload_bar1_reserve_B = -1;
static int s_shadow_export_shm = 0;
static int s_bar1_client_shadow = 0;
static int s_vram_shadow_trap_diff = 0;
static int s_shadow_bar1_write = 0;
static int s_auto_vram_promote = 0;
static int s_auto_vram_promote_quiet = 0;
static int s_promote_bda = 0;
static int s_promote_active_bda = 0;
static uint32_t s_bda_promo_hits = 16384U;
static uint64_t s_vb_promo_budget_B = 2048ULL << 20;
static uint64_t s_vb_promo_quiet_budget_B = 1024ULL << 20;
static uint64_t s_vb_promo_reserve_B = 1024ULL << 20;
static uint32_t s_vb_promo_hits = 128U;
static uint32_t s_vb_demote_submits = 0U;
static uint32_t s_vb_demote_faults = 24U;
static uint64_t s_vram_shadow_threshold_B = 0;
static uint64_t s_vram_shadow_min_size_B = 0;
static uint32_t s_vram_shadow_cooldown = 8u;
static bool s_vram_shadow_cooldown_explicit = false;
static uint32_t s_vram_shadow_fault_window = 2u;

static inline uint32_t
shadow_active_ring_win(void)
{
   static int s_win4 = -1;
   if (unlikely(s_win4 < 0)) {
      const char *v = getenv("NVK_VRAM_ACTIVE_RING_WIN4");
      s_win4 = (v && v[0] == '1' && v[1] == '\0') ? 1 : 0;
   }
   return s_win4 ? MAX2(s_vram_shadow_fault_window, 4u)
                 : s_vram_shadow_fault_window;
}

static inline uint32_t
shadow_eff_cooldown(const struct nvkmd_nvgpu_mem *mem)
{
   if (s_vram_shadow_cooldown_explicit)
      return s_vram_shadow_cooldown;
   if (s_vram_shadow_cooldown == 0u)
      return 0u;
   const uint32_t cur_hot = __atomic_load_n(&mem->shadow_hot_count, __ATOMIC_ACQUIRE);
   uint32_t eff;
   if (cur_hot <= 16u)
      eff = 2u;
   else
      eff = 1u;
   if (mem->use_active_cooldown)
      eff = MAX2(eff, 2u);
   return eff;
}
static int s_vram_shadow_log = -1;
static int s_prof_submit = -1;
static inline bool prof_submit_on(void) {
   if (unlikely(s_prof_submit < 0)) {
      const char *v = getenv("NVK_PROFILE_SUBMIT");
      s_prof_submit = (v && v[0] == '1') ? 1 : 0;
   }
   return s_prof_submit != 0;
}
static uint64_t g_prof_diff_ns, g_prof_memcpy1_ns, g_prof_upload_fn_ns;
static uint64_t g_prof_sync_fn_ns, g_prof_mprotect_ns;
static uint64_t g_prof_spans, g_prof_bytes, g_prof_mprotect_calls;
static uint64_t g_prof_diff_chunks, g_prof_par_calls;
static uint64_t g_prof_last_faults;
static int64_t g_prof_gart_local_map_B, g_prof_gart_small_B;
static int64_t g_prof_gart_large_B, g_prof_gart_promoted_B, g_prof_gart_shared_B;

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
   uint32_t promo_hits = 128U;
   if (ph_env && ph_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(ph_env, &end, 10);
      if (end != ph_env)
         promo_hits = (uint32_t)MAX2(v, 16UL);
   }

   const char *aq_env = getenv("NVK_AUTO_VRAM_PROMOTE_QUIET");
   int auto_promote_quiet = 0;
   if (auto_promote && aq_env &&
       (aq_env[0] == '1' || aq_env[0] == 'y' || aq_env[0] == 'Y' ||
        aq_env[0] == 't' || aq_env[0] == 'T'))
      auto_promote_quiet = 1;

   const char *pq_env = getenv("NVK_VRAM_PROMOTE_QUIET_BUDGET_MB");
   uint64_t promo_quiet_mb = 1024ULL;
   if (pq_env && pq_env[0] != '\0') {
      char *end = NULL;
      unsigned long long v = strtoull(pq_env, &end, 10);
      if (end != pq_env)
         promo_quiet_mb = MIN2((uint64_t)v, 4096ULL);
   }

   const char *bda_env = getenv("NVK_PROMOTE_BDA");
   int promote_bda = (auto_promote && !export_shm) ? 1 : 0;
   if (bda_env && bda_env[0] != '\0') {
      if (bda_env[0] == '0' || bda_env[0] == 'n' || bda_env[0] == 'N' ||
          bda_env[0] == 'f' || bda_env[0] == 'F')
         promote_bda = 0;
      else if (auto_promote && !export_shm)
         promote_bda = 1;
   }
   if (export_shm)
      promote_bda = 0;

   const char *ab_env = getenv("NVK_PROMOTE_ACTIVE_BDA");
   int promote_active_bda = (auto_promote && !export_shm) ? 1 : 0;
   if (ab_env && ab_env[0] != '\0') {
      if (ab_env[0] == '0' || ab_env[0] == 'n' || ab_env[0] == 'N' ||
          ab_env[0] == 'f' || ab_env[0] == 'F')
         promote_active_bda = 0;
      else if (auto_promote && !export_shm)
         promote_active_bda = 1;
   }
   if (export_shm)
      promote_active_bda = 0;

   const char *bh_env = getenv("NVK_BDA_PROMOTE_HITS");
   uint32_t bda_hits = 16384U;
   if (bh_env && bh_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(bh_env, &end, 10);
      if (end != bh_env)
         bda_hits = (uint32_t)MAX2(v, 8UL);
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
   uint32_t cd = 0u;
   bool cd_explicit = false;
   if (cd_env && cd_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(cd_env, &end, 10);
      if (end != cd_env) {
         cd = (uint32_t)MIN2(v, 65535UL);
         cd_explicit = true;
      }
   }

   const char *win_env = getenv("NVK_VRAM_SHADOW_FAULT_WINDOW");
   uint32_t win = 2u; /* 128 KiB aligned fault window (8 x 16 KiB Apple pages, 1 KiB diff) */
   if (win_env && win_env[0] != '\0') {
      char *end = NULL;
      unsigned long v = strtoul(win_env, &end, 10);
      if (end != win_env) {
         if (v < 1UL) v = 1UL;
         if (v > 32UL) v = 32UL;
         uint32_t pow2 = 1u;
         while ((pow2 << 1) <= (uint32_t)v)
            pow2 <<= 1;
         win = pow2;
      }
   }

   const char *chunk_env = getenv("NVK_VRAM_SHADOW_CHUNK_KB");
   if (chunk_env && chunk_env[0] != '\0') {
      unsigned long v = strtoul(chunk_env, NULL, 10);
      if (v == 16UL) {
         s_shadow_chunk_shift = 14u;
         s_shadow_chunk_B = 16384ULL;
      } else {
         s_shadow_chunk_shift = 16u;
         s_shadow_chunk_B = 65536ULL;
      }
   }
   const char *gap_env = getenv("NVK_SHADOW_MPROTECT_GAP_KB");
   if (gap_env && gap_env[0] != '\0') {
      unsigned long v = strtoul(gap_env, NULL, 10);
      s_mprotect_gap_B = (uint64_t)v << 10;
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
   s_auto_vram_promote_quiet = auto_promote_quiet;
   s_promote_bda = promote_bda;
   s_promote_active_bda = promote_active_bda;
   s_bda_promo_hits = bda_hits;
   s_vb_promo_budget_B = promo_mb << 20;
   s_vb_promo_quiet_budget_B = promo_quiet_mb << 20;
   s_vb_promo_reserve_B = reserve_mb << 20;
   s_vb_promo_hits = promo_hits;
   s_vb_demote_submits = demote_submits;
   s_vb_demote_faults = demote_faults;
   s_vram_shadow_threshold_B = thr_mb << 20;
   s_vram_shadow_min_size_B = MAX2(min_kb << 10, s_shadow_chunk_B);
   s_vram_shadow_cooldown = cd;
   s_vram_shadow_cooldown_explicit = cd_explicit;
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
   s_auto_vram_promote_quiet = 0;
   s_promote_bda = 0;
   s_promote_active_bda = 0;
   s_bda_promo_hits = 16384U;
   s_vb_promo_budget_B = 0;
   s_vb_promo_quiet_budget_B = 0;
   s_vb_promo_reserve_B = 0;
   s_vb_promo_hits = 256U;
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
static pthread_rwlock_t g_gart_diag_lock = PTHREAD_RWLOCK_INITIALIZER;
static struct list_head g_gart_diag_list = { &g_gart_diag_list, &g_gart_diag_list };
static uint64_t g_diag_cmd_up_B = 0;
static uint64_t g_diag_push_up_B = 0;
static uint64_t g_diag_desc_up_B = 0;
static uint64_t g_diag_push_pb_B = 0;
static uint64_t g_diag_cmd_bar1_B = 0;
static uint64_t g_diag_copy_buf_in_B = 0;
static uint64_t g_diag_copy_buf_out_B = 0;
static uint64_t g_diag_copy_img_in_B = 0;
static uint64_t g_diag_copy_img_out_B = 0;
static uint64_t g_diag_last_dump_ns = 0;
static uint64_t g_diag_last_shadow_up_B = 0;

static inline bool
diag_metro_enabled(void)
{
   static int s_m = -1;
   if (unlikely(s_m < 0)) {
      const char *e = getenv("NVGPU_DIAG_METRO");
      s_m = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
   }
   return s_m != 0 || s_vram_shadow_log > 0;
}

static void
gart_diag_track_add(struct nvkmd_nvgpu_mem *mem)
{
   pthread_rwlock_wrlock(&g_gart_diag_lock);
   if (!mem->gart_diag_linked) {
      list_addtail(&mem->gart_diag_link, &g_gart_diag_list);
      mem->gart_diag_linked = true;
   }
   pthread_rwlock_unlock(&g_gart_diag_lock);
}

static void
gart_diag_track_del(struct nvkmd_nvgpu_mem *mem)
{
   pthread_rwlock_wrlock(&g_gart_diag_lock);
   if (mem->gart_diag_linked) {
      list_del(&mem->gart_diag_link);
      mem->gart_diag_linked = false;
   }
   pthread_rwlock_unlock(&g_gart_diag_lock);
}

void
nvkmd_nvgpu_diag_record_cmd_up(uint64_t bytes)
{
   if (unlikely(diag_metro_enabled()) && bytes > 0)
      __atomic_fetch_add(&g_diag_cmd_up_B, bytes, __ATOMIC_RELAXED);
}

void
nvkmd_nvgpu_diag_record_push_up(uint64_t bytes)
{
   if (unlikely(diag_metro_enabled()) && bytes > 0)
      __atomic_fetch_add(&g_diag_push_up_B, bytes, __ATOMIC_RELAXED);
}

void
nvkmd_nvgpu_diag_record_desc_up(uint64_t bytes)
{
   if (unlikely(diag_metro_enabled()) && bytes > 0)
      __atomic_fetch_add(&g_diag_desc_up_B, bytes, __ATOMIC_RELAXED);
}

void
nvkmd_nvgpu_diag_record_push_pb(uint64_t bytes)
{
   if (unlikely(diag_metro_enabled()) && bytes > 0)
      __atomic_fetch_add(&g_diag_push_pb_B, bytes, __ATOMIC_RELAXED);
}

void
nvkmd_nvgpu_diag_record_cmd_bar1(uint64_t bytes)
{
   if (unlikely(diag_metro_enabled()) && bytes > 0)
      __atomic_fetch_add(&g_diag_cmd_bar1_B, bytes, __ATOMIC_RELAXED);
}

static void bar1_wc_burst_write(void *dst_wc, const void *src_wb, size_t len);

void
nvkmd_nvgpu_bar1_wc_write(void *dst_wc, const void *src_wb, size_t len)
{
   bar1_wc_burst_write(dst_wc, src_wb, len);
}

bool
nvkmd_nvgpu_bar1_has_headroom(struct nvkmd_dev *_dev, uint64_t size_B)
{
   if (!_dev || _dev->ops != &nvkmd_nvgpu_dev_ops)
      return false;
   const uint64_t bar_size_B = _dev->pdev->dev_info.bar_size_B;
   if (bar_size_B < (1ULL << 30))
      return false;
   const uint64_t cap_B = MIN2(bar_size_B - (512ULL << 20), (1536ULL << 20));
   return nvgpu_vk_get_bar1_used_active() + size_B <= cap_B;
}

void
nvkmd_nvgpu_diag_record_copy(uint64_t src_va, uint64_t dst_va,
                             uint64_t bytes, bool is_image)
{
   if (likely(!diag_metro_enabled()) || bytes == 0)
      return;
   bool src_gart = false, dst_gart = false;
   pthread_rwlock_rdlock(&g_gart_diag_lock);
   list_for_each_entry(struct nvkmd_nvgpu_mem, gm, &g_gart_diag_list, gart_diag_link) {
      if (!gm->base.va)
         continue;
      const uint64_t a = gm->base.va->addr;
      const uint64_t e = a + gm->base.size_B;
      if (!src_gart && src_va >= a && src_va < e)
         src_gart = true;
      if (!dst_gart && dst_va >= a && dst_va < e)
         dst_gart = true;
      if (src_gart && dst_gart)
         break;
   }
   pthread_rwlock_unlock(&g_gart_diag_lock);
   if (src_gart && !dst_gart) {
      __atomic_fetch_add(is_image ? &g_diag_copy_img_in_B : &g_diag_copy_buf_in_B,
                         bytes, __ATOMIC_RELAXED);
   } else if (!src_gart && dst_gart) {
      __atomic_fetch_add(is_image ? &g_diag_copy_img_out_B : &g_diag_copy_buf_out_B,
                         bytes, __ATOMIC_RELAXED);
   }
}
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

/* Game-agnostic in-place hot geom & write-quiet UPLOAD GART -> GDDR7 auto-promoter */
#define NVK_VB_PROMO_MAX_CANDS 256U
struct vb_promo_cand {
   struct nvkmd_nvgpu_mem *mem;
   void *probe_map;
   uint64_t va_start;
   uint64_t va_end;
   uint64_t size_B;
   uint64_t promo_sample_hash;
   uint32_t hits;
   uint32_t bda_hits;
   uint32_t alloc_seq;
   uint32_t probe_seq;
   uint8_t  probe_fails;
   uint8_t  is_quiet_promo;
   uint8_t  bda_probe_ready;
   uint8_t  is_active_ring_promo;
   uint32_t state; /* 0=empty, 1=tracking, 2=pending, 3=probing_quiet, 4=promoting */
};
static pthread_mutex_t g_vb_promo_lock = PTHREAD_MUTEX_INITIALIZER;
static struct vb_promo_cand g_vb_promo_cands[NVK_VB_PROMO_MAX_CANDS];
static uint32_t g_vb_promo_active = 0U;
static uint32_t g_vb_promo_pending = 0U;
static uint32_t g_vb_demote_pending = 0U;
static uint32_t g_bda_probe_candidates = 0U;
static uint32_t g_vb_promo_probing_count = 0U;
static uint64_t g_vb_promo_bytes = 0ULL;
static uint64_t g_vb_quiet_promo_bytes = 0ULL;
static uint64_t g_vb_promo_geom_peak_B = 0ULL;
static uint64_t g_vb_promo_bda_peak_B = 0ULL;
static uint32_t g_vb_promo_geom_count = 0U;
static uint32_t g_vb_promo_bda_count = 0U;
static uint32_t g_vb_demote_count = 0U;
static uint64_t g_vb_promo_min_va = UINT64_MAX;
static uint64_t g_vb_promo_max_va = 0ULL;
static uint32_t g_vb_promo_high_water = 0U;
static uint32_t g_vb_promo_gen = 1U;
static uint32_t g_vb_submit_seq = 0U;

static bool shadow_exc_ensure_started(void);
static void nvk_demoted_register_range(uintptr_t base, size_t len);
static void nvk_demoted_unregister_range(uintptr_t base, size_t len);

static uint64_t
promo_hash_sample(const void *ptr, uint64_t size_B)
{
   const uint8_t *p = (const uint8_t *)ptr;
   uint64_t h = 14695981039346656037ULL;
   if (!p || size_B < 8ULL)
      return h;
   const uint64_t max_off = size_B - 8ULL;
   const uint64_t samples = 64ULL;
   for (uint64_t i = 0; i < samples; i++) {
      uint64_t off = ((max_off / samples) * i) & ~7ULL;
      uint64_t v = 0;
      memcpy(&v, p + off, 8);
      h ^= v;
      h *= 1099511628211ULL;
   }
   return h;
}

static void
vb_promo_refresh_active_locked(void)
{
   uint32_t active = 0U;
   uint32_t probing = 0U;
   uint32_t hw = 0U;
   uint64_t min_va = UINT64_MAX;
   uint64_t max_va = 0ULL;
   const bool allow_active = (s_auto_vram_promote != 0 &&
                              g_vb_promo_bytes < s_vb_promo_budget_B);
   for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
      uint32_t st = __atomic_load_n(&g_vb_promo_cands[i].state, __ATOMIC_RELAXED);
      if (st != 0U)
         hw = i + 1U;
      if (st == 3U)
         probing++;
      if (allow_active && (st == 1U || st == 3U)) {
         active = 1U;
         if (g_vb_promo_cands[i].va_start < min_va)
            min_va = g_vb_promo_cands[i].va_start;
         if (g_vb_promo_cands[i].va_end > max_va)
            max_va = g_vb_promo_cands[i].va_end;
      }
   }
   __atomic_store_n(&g_vb_promo_probing_count, probing, __ATOMIC_RELEASE);
   __atomic_store_n(&g_vb_promo_min_va, min_va, __ATOMIC_RELEASE);
   __atomic_store_n(&g_vb_promo_max_va, max_va, __ATOMIC_RELEASE);
   __atomic_store_n(&g_vb_promo_high_water, hw, __ATOMIC_RELEASE);
   __atomic_fetch_add(&g_vb_promo_gen, 1U, __ATOMIC_RELEASE);
   __atomic_store_n(&g_vb_promo_active, active, __ATOMIC_RELEASE);
}

static bool
nvk_vb_probe_handle_fault(uintptr_t fault_addr)
{
   bool handled = false;
   pthread_mutex_lock(&g_vb_promo_lock);
   const uint32_t hw = g_vb_promo_high_water;
   for (uint32_t i = 0; i < hw; i++) {
      struct vb_promo_cand *c = &g_vb_promo_cands[i];
      if (!c->mem || !c->probe_map)
         continue;
      const uint32_t st = __atomic_load_n(&c->state, __ATOMIC_ACQUIRE);
      if (st == 4U) {
         const uintptr_t base = (uintptr_t)c->probe_map;
         if (fault_addr < base || fault_addr >= base + c->size_B)
            continue;
         (void)mprotect(c->probe_map, (size_t)c->size_B, PROT_READ | PROT_WRITE);
         handled = true;
         break;
      }
      if (st != 3U && st != 2U)
         continue;
      const uintptr_t base = (uintptr_t)c->probe_map;
      if (fault_addr < base || fault_addr >= base + c->size_B)
         continue;

      (void)mprotect(c->probe_map, (size_t)c->size_B, PROT_READ | PROT_WRITE);
      c->probe_map = NULL;
      c->probe_fails++;
      c->is_quiet_promo = 0;
      c->is_active_ring_promo = 0;
      c->alloc_seq = __atomic_load_n(&g_vb_submit_seq, __ATOMIC_RELAXED) + 512U;
      if (st == 2U && __atomic_load_n(&g_vb_promo_pending, __ATOMIC_RELAXED) > 0U)
         __atomic_fetch_sub(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
      __atomic_store_n(&c->state, 1U, __ATOMIC_RELEASE);
      vb_promo_refresh_active_locked();
      handled = true;
      break;
   }
   pthread_mutex_unlock(&g_vb_promo_lock);
   return handled;
}

void
nvkmd_nvgpu_record_geom_va(uint64_t va, uint32_t weight)
{
   if (__atomic_load_n(&g_vb_promo_active, __ATOMIC_RELAXED) == 0U ||
       va == 0ULL || weight == 0U)
      return;
   if (va < __atomic_load_n(&g_vb_promo_min_va, __ATOMIC_RELAXED) ||
       va >= __atomic_load_n(&g_vb_promo_max_va, __ATOMIC_RELAXED))
      return;

   static _Thread_local struct {
      uint64_t miss_mb;
      uint64_t hit_mb;
      uint32_t slot;
      uint32_t gen;
   } tl_vb_cache;

   const uint64_t mb = va >> 20;
   const uint32_t gen = __atomic_load_n(&g_vb_promo_gen, __ATOMIC_ACQUIRE);
   if (tl_vb_cache.gen == gen) {
      if (mb == tl_vb_cache.miss_mb)
         return;
      if (mb == tl_vb_cache.hit_mb && tl_vb_cache.slot < NVK_VB_PROMO_MAX_CANDS) {
         struct vb_promo_cand *c = &g_vb_promo_cands[tl_vb_cache.slot];
         uint32_t st = __atomic_load_n(&c->state, __ATOMIC_ACQUIRE);
         if ((st == 1U || st == 3U) && va >= c->va_start && va < c->va_end) {
            uint32_t cur = __atomic_load_n(&c->hits, __ATOMIC_RELAXED);
            if (cur < s_vb_promo_hits) {
               uint32_t h = __atomic_fetch_add(&c->hits, weight, __ATOMIC_RELAXED) + weight;
               if (h >= s_vb_promo_hits &&
                   (int32_t)(__atomic_load_n(&g_vb_submit_seq, __ATOMIC_RELAXED) - c->alloc_seq) >= 32) {
                  if (__atomic_compare_exchange_n(&c->state, &st, 2U, false,
                                                  __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                     c->is_quiet_promo = 0;
                     __atomic_fetch_add(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
                  }
               }
            } else if ((int32_t)(__atomic_load_n(&g_vb_submit_seq, __ATOMIC_RELAXED) - c->alloc_seq) >= 32) {
               if (__atomic_compare_exchange_n(&c->state, &st, 2U, false,
                                               __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                  c->is_quiet_promo = 0;
                  __atomic_fetch_add(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
               }
            }
            return;
         }
      }
   } else {
      tl_vb_cache.gen = gen;
      tl_vb_cache.miss_mb = ~0ULL;
      tl_vb_cache.hit_mb = ~0ULL;
   }

   const uint32_t hw = __atomic_load_n(&g_vb_promo_high_water, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < hw; i++) {
      struct vb_promo_cand *c = &g_vb_promo_cands[i];
      uint32_t st = __atomic_load_n(&c->state, __ATOMIC_ACQUIRE);
      if (st != 1U && st != 3U)
         continue;
      const uint64_t start = c->va_start;
      const uint64_t end = c->va_end;
      if (va >= start && va < end) {
         tl_vb_cache.hit_mb = mb;
         tl_vb_cache.slot = i;
         uint32_t h = __atomic_fetch_add(&c->hits, weight, __ATOMIC_RELAXED) + weight;
         if (h >= s_vb_promo_hits &&
             (int32_t)(__atomic_load_n(&g_vb_submit_seq, __ATOMIC_RELAXED) - c->alloc_seq) >= 32) {
            if (__atomic_compare_exchange_n(&c->state, &st, 2U, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
               c->is_quiet_promo = 0;
               __atomic_fetch_add(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
            }
         }
         return;
      }
   }
   tl_vb_cache.miss_mb = mb;
}

void
nvkmd_nvgpu_record_vb_va(uint64_t va)
{
   nvkmd_nvgpu_record_geom_va(va, 1U);
}

void
nvkmd_nvgpu_record_bda_va(uint64_t va, uint32_t weight)
{
   if (s_promote_bda == 0 ||
       __atomic_load_n(&g_vb_promo_active, __ATOMIC_RELAXED) == 0U ||
       va == 0ULL || weight == 0U)
      return;
   if (va < __atomic_load_n(&g_vb_promo_min_va, __ATOMIC_RELAXED) ||
       va >= __atomic_load_n(&g_vb_promo_max_va, __ATOMIC_RELAXED))
      return;

   static _Thread_local struct {
      uint64_t miss_mb;
      uint64_t hit_mb;
      uint32_t slot;
      uint32_t gen;
   } tl_bda_cache;

   const uint64_t mb = va >> 20;
   const uint32_t gen = __atomic_load_n(&g_vb_promo_gen, __ATOMIC_ACQUIRE);
   if (tl_bda_cache.gen == gen) {
      if (mb == tl_bda_cache.miss_mb)
         return;
      if (mb == tl_bda_cache.hit_mb && tl_bda_cache.slot < NVK_VB_PROMO_MAX_CANDS) {
         struct vb_promo_cand *c = &g_vb_promo_cands[tl_bda_cache.slot];
         uint32_t st = __atomic_load_n(&c->state, __ATOMIC_ACQUIRE);
         if (st == 1U && va >= c->va_start && va < c->va_end) {
            if (c->probe_fails < 2U) {
               uint32_t h = __atomic_fetch_add(&c->bda_hits, weight, __ATOMIC_RELAXED) + weight;
               if (h >= s_bda_promo_hits &&
                   __atomic_exchange_n(&c->bda_probe_ready, 1U, __ATOMIC_ACQ_REL) == 0U)
                  __atomic_fetch_add(&g_bda_probe_candidates, 1U, __ATOMIC_RELEASE);
            }
            return;
         }
      }
   } else {
      tl_bda_cache.gen = gen;
      tl_bda_cache.miss_mb = ~0ULL;
      tl_bda_cache.hit_mb = ~0ULL;
   }

   const uint32_t hw = __atomic_load_n(&g_vb_promo_high_water, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < hw; i++) {
      struct vb_promo_cand *c = &g_vb_promo_cands[i];
      uint32_t st = __atomic_load_n(&c->state, __ATOMIC_ACQUIRE);
      if (st != 1U && st != 3U)
         continue;
      if (va >= c->va_start && va < c->va_end) {
         tl_bda_cache.hit_mb = mb;
         tl_bda_cache.slot = i;
         if (st == 1U && c->probe_fails < 2U) {
            uint32_t h = __atomic_fetch_add(&c->bda_hits, weight, __ATOMIC_RELAXED) + weight;
            if (h >= s_bda_promo_hits &&
                __atomic_exchange_n(&c->bda_probe_ready, 1U, __ATOMIC_ACQ_REL) == 0U)
               __atomic_fetch_add(&g_bda_probe_candidates, 1U, __ATOMIC_RELEASE);
         }
         return;
      }
   }
   tl_bda_cache.miss_mb = mb;
}

void
nvkmd_nvgpu_note_queue_submit(struct nvkmd_dev *dev)
{
   const uint32_t seq = __atomic_fetch_add(&g_vb_submit_seq, 1U, __ATOMIC_RELAXED) + 1U;
   if (unlikely((seq & 16383U) == 0U))
      nvkmd_nvgpu_diag_dump_shadow_summary();
   if (s_auto_vram_promote == 0 || (seq & 7U) != 0U)
      return;
   const bool have_bda_work = (s_promote_bda != 0 &&
                               (__atomic_load_n(&g_bda_probe_candidates, __ATOMIC_RELAXED) > 0U ||
                                __atomic_load_n(&g_vb_promo_probing_count, __ATOMIC_RELAXED) > 0U));
   const bool shm_mode = (s_shadow_export_shm != 0);
   const bool have_blind_work = (s_auto_vram_promote_quiet != 0 && (seq & 31U) == 0U);
   const bool have_active_bda_work = (s_promote_active_bda != 0 && !shm_mode && (seq & 31U) == 0U);
   if (!have_bda_work && !have_blind_work && !have_active_bda_work)
      return;
   if (g_vb_quiet_promo_bytes >= s_vb_promo_quiet_budget_B ||
       g_vb_promo_bytes >= s_vb_promo_budget_B)
      return;

   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev);
   if (shm_mode) {
      if (nvdev->ext_promo_attach_fn == NULL)
         return;
   } else if (!shadow_exc_ensure_started()) {
      return;
   }

   pthread_mutex_lock(&g_vb_promo_lock);
   const uint32_t hw = g_vb_promo_high_water;
   bool probing_any = false;
   bool need_refresh = false;
   for (uint32_t i = 0; i < hw; i++) {
      struct vb_promo_cand *c = &g_vb_promo_cands[i];
      if (__atomic_load_n(&c->state, __ATOMIC_RELAXED) != 3U)
         continue;
      probing_any = true;
      const uint32_t req_quiet = (c->bda_hits >= s_bda_promo_hits) ? 64U : 128U;
      if (c->mem && c->mem->base.dev == dev &&
          (uint32_t)(seq - c->probe_seq) >= req_quiet) {
         if (shm_mode) {
            uint64_t h = promo_hash_sample(c->mem->gart_cpu_ptr, c->size_B);
            if (h != c->promo_sample_hash) {
               c->probe_fails++;
               c->is_quiet_promo = 0U;
               c->alloc_seq = seq + 512U;
               __atomic_store_n(&c->state, 1U, __ATOMIC_RELEASE);
               need_refresh = true;
               continue;
            }
         }
         c->is_quiet_promo = 1U;
         __atomic_store_n(&c->state, 2U, __ATOMIC_RELEASE);
         __atomic_fetch_add(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
         need_refresh = true;
      }
   }

   if (!probing_any &&
       g_vb_quiet_promo_bytes < s_vb_promo_quiet_budget_B &&
       g_vb_promo_bytes < s_vb_promo_budget_B) {
      int best_idx = -1;
      uint32_t best_bda = 0U;
      if (s_promote_bda != 0 && __atomic_load_n(&g_bda_probe_candidates, __ATOMIC_RELAXED) > 0U) {
         for (uint32_t i = 0; i < hw; i++) {
            struct vb_promo_cand *c = &g_vb_promo_cands[i];
            if (__atomic_load_n(&c->state, __ATOMIC_RELAXED) != 1U)
               continue;
            struct nvkmd_nvgpu_mem *m = c->mem;
            if (!m || m->base.dev != dev || !m->is_gart || m->is_bar1 || m->is_vram_shadow)
               continue;
            if (c->size_B < (512ULL << 10) || c->probe_fails >= 2U)
               continue;
            if (__atomic_load_n(&c->hits, __ATOMIC_RELAXED) >= s_vb_promo_hits)
               continue;
            if (shm_mode && c->size_B > (256ULL << 20))
               continue;
            if (c->bda_hits < s_bda_promo_hits)
               continue;
            if ((int32_t)(seq - c->alloc_seq) < 32)
               continue;
            if (!shm_mode && (m->gart_client_map == NULL || m->gart_client_map_count != 1U))
               continue;
            if (shm_mode && m->gart_cpu_ptr == NULL)
               continue;
            if (g_vb_quiet_promo_bytes + c->size_B > s_vb_promo_quiet_budget_B)
               continue;
            if (c->bda_hits > best_bda) {
               best_bda = c->bda_hits;
               best_idx = (int)i;
            }
         }
      }

      if (best_idx < 0 && s_auto_vram_promote_quiet != 0 && (seq & 63U) == 0U) {
         for (uint32_t i = 0; i < hw; i++) {
            struct vb_promo_cand *c = &g_vb_promo_cands[i];
            if (__atomic_load_n(&c->state, __ATOMIC_RELAXED) != 1U)
               continue;
            struct nvkmd_nvgpu_mem *m = c->mem;
            if (!m || m->base.dev != dev || !m->is_gart || m->is_bar1 || m->is_vram_shadow)
               continue;
            if (c->size_B < (2ULL << 20) || c->probe_fails >= 2U)
               continue;
            if (shm_mode && c->size_B > (256ULL << 20))
               continue;
            if ((int32_t)(seq - c->alloc_seq) < 256)
               continue;
            if (!shm_mode && (m->gart_client_map == NULL || m->gart_client_map_count != 1U))
               continue;
            if (shm_mode && m->gart_cpu_ptr == NULL)
               continue;
            if (g_vb_quiet_promo_bytes + c->size_B > s_vb_promo_quiet_budget_B)
               continue;
            best_idx = (int)i;
            break;
         }
      }

      if (best_idx < 0 && s_promote_active_bda != 0 && !shm_mode && (seq & 31U) == 0U) {
         uint32_t best_active_bda = 0U;
         for (uint32_t i = 0; i < hw; i++) {
            struct vb_promo_cand *c = &g_vb_promo_cands[i];
            if (__atomic_load_n(&c->state, __ATOMIC_RELAXED) != 1U)
               continue;
            struct nvkmd_nvgpu_mem *m = c->mem;
            if (!m || m->base.dev != dev || !m->is_gart || m->is_bar1 || m->is_vram_shadow)
               continue;
            if (c->size_B < (512ULL << 10) || c->size_B > (128ULL << 20))
               continue;
            if (__atomic_load_n(&c->hits, __ATOMIC_RELAXED) >= s_vb_promo_hits)
               continue;
            if (c->probe_fails < 1U || c->bda_hits < 4096U)
               continue;
            if (m->gart_client_map == NULL || m->gart_client_map_count != 1U)
               continue;
            if (g_vb_quiet_promo_bytes + c->size_B > s_vb_promo_quiet_budget_B)
               continue;
            if (c->bda_hits > best_active_bda) {
               best_active_bda = c->bda_hits;
               best_idx = (int)i;
            }
         }
         if (best_idx >= 0) {
            struct vb_promo_cand *c = &g_vb_promo_cands[best_idx];
            if (__atomic_exchange_n(&c->bda_probe_ready, 0U, __ATOMIC_ACQ_REL) != 0U &&
                __atomic_load_n(&g_bda_probe_candidates, __ATOMIC_RELAXED) > 0U)
               __atomic_fetch_sub(&g_bda_probe_candidates, 1U, __ATOMIC_RELEASE);
            c->is_quiet_promo = 1U;
            c->is_active_ring_promo = 1U;
            c->probe_map = NULL;
            __atomic_store_n(&c->state, 2U, __ATOMIC_RELEASE);
            __atomic_fetch_add(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
            need_refresh = true;
            best_idx = -1;
         }
      }

      if (best_idx >= 0) {
         struct vb_promo_cand *c = &g_vb_promo_cands[best_idx];
         struct nvkmd_nvgpu_mem *m = c->mem;
         if (__atomic_exchange_n(&c->bda_probe_ready, 0U, __ATOMIC_ACQ_REL) != 0U &&
             __atomic_load_n(&g_bda_probe_candidates, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_bda_probe_candidates, 1U, __ATOMIC_RELEASE);
         c->probe_seq = seq;
         c->is_active_ring_promo = 0U;
         if (shm_mode) {
            c->probe_map = NULL;
            c->promo_sample_hash = promo_hash_sample(m->gart_cpu_ptr, c->size_B);
            __atomic_store_n(&c->state, 3U, __ATOMIC_RELEASE);
            need_refresh = true;
         } else {
            c->probe_map = m->gart_client_map;
            __atomic_store_n(&c->state, 3U, __ATOMIC_RELEASE);
            nvk_demoted_register_range((uintptr_t)c->probe_map, (size_t)c->size_B);
            if (mprotect(c->probe_map, (size_t)c->size_B, PROT_READ) != 0) {
               nvk_demoted_unregister_range((uintptr_t)c->probe_map, (size_t)c->size_B);
               c->probe_map = NULL;
               c->probe_fails++;
               __atomic_store_n(&c->state, 1U, __ATOMIC_RELEASE);
            } else {
               need_refresh = true;
            }
         }
      }
   }
   if (need_refresh)
      vb_promo_refresh_active_locked();
   pthread_mutex_unlock(&g_vb_promo_lock);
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
         g_nvk_demoted_ranges[i].refs = 1U;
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
   size_t i = 0;
   while (i < g_nvk_demoted_range_cnt) {
      if (g_nvk_demoted_ranges[i].base < end && base < g_nvk_demoted_ranges[i].end) {
         g_nvk_demoted_ranges[i] = g_nvk_demoted_ranges[--g_nvk_demoted_range_cnt];
      } else {
         i++;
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
               const uint32_t chunk = (uint32_t)((fault_addr - base) >> s_shadow_chunk_shift);
               const uint32_t eff_cooldown = shadow_eff_cooldown(mem);
               const uint32_t eff_win_cfg = mem->use_active_cooldown
                                               ? shadow_active_ring_win()
                                               : s_vram_shadow_fault_window;
               if (eff_cooldown > 0 && mem->shadow_ref_ptr != NULL &&
                   mem->shadow_hot_bits != NULL && mem->shadow_hot_idle != NULL) {
                  const uint32_t win = mem->shadow_vram_zeroed ? eff_win_cfg : 1u;
                  const uint32_t win_start = chunk & ~(win - 1u);
                  const uint32_t win_end = MIN2(mem->shadow_num_chunks, win_start + win);
                  const uint64_t off = (uint64_t)win_start << s_shadow_chunk_shift;
                  const uint64_t end = MIN2(mem->base.size_B,
                                            (uint64_t)win_end << s_shadow_chunk_shift);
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
                  const uint32_t win = (mem->shadow_vram_zeroed || mem->shadow_ref_ptr == NULL)
                                          ? s_vram_shadow_fault_window : 1u;
                  const uint32_t win_start = chunk & ~(win - 1u);
                  const uint32_t win_end = MIN2(mem->shadow_num_chunks, win_start + win);
                  const uint64_t off = (uint64_t)win_start << s_shadow_chunk_shift;
                  const uint64_t end = MIN2(mem->base.size_B,
                                            (uint64_t)win_end << s_shadow_chunk_shift);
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

         if (!handled && nvk_vb_probe_handle_fault((uintptr_t)fault_addr)) {
            handled = true;
            ret = KERN_SUCCESS;
         }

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
   const uint32_t first = (uint32_t)(offset_B >> s_shadow_chunk_shift);
   const uint32_t last = (uint32_t)((end_B - 1) >> s_shadow_chunk_shift);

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
   if (!mem->is_vram_shadow)
      return;
   struct nvk_shadow_ext_meta *ext = mem->shadow_ext_meta_ptr;
   if (!ext) {
      if (mem->shadow_shm_fd < 0 || !mem->gart_cpu_ptr ||
          mem->shadow_ext_meta_off == 0)
         return;
      ext = (struct nvk_shadow_ext_meta *)((uint8_t *)mem->gart_cpu_ptr + mem->shadow_ext_meta_off);
   }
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
      if (mem->shadow_ext_from_promo_tbl &&
          !(mem->promo_dirty_submits == 0U && added >= mem->shadow_num_chunks))
         mem->promo_fault_count += added;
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
      if (mem->base.dev != dev)
         continue;
      struct nvk_shadow_ext_meta *ext = mem->shadow_ext_meta_ptr;
      if (!ext) {
         if (mem->shadow_shm_fd < 0 || !mem->gart_cpu_ptr ||
             mem->shadow_ext_meta_off == 0)
            continue;
         ext = (struct nvk_shadow_ext_meta *)((uint8_t *)mem->gart_cpu_ptr + mem->shadow_ext_meta_off);
      }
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
   while (len >= 64U) {
      __m128i v0 = _mm_loadu_si128((const __m128i *)(s + 0));
      __m128i v1 = _mm_loadu_si128((const __m128i *)(s + 16));
      __m128i v2 = _mm_loadu_si128((const __m128i *)(s + 32));
      __m128i v3 = _mm_loadu_si128((const __m128i *)(s + 48));
      _mm_stream_si128((__m128i *)(d + 0), v0);
      _mm_stream_si128((__m128i *)(d + 16), v1);
      _mm_stream_si128((__m128i *)(d + 32), v2);
      _mm_stream_si128((__m128i *)(d + 48), v3);
      d += 64;
      s += 64;
      len -= 64;
   }
   _mm_sfence();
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
   const bool prof = prof_submit_on();

   if (use_ref && ref_base != NULL) {
      int64_t t0 = prof ? os_time_get_nano() : 0;
      memcpy(ref_base + span_start, src_base + span_start, (size_t)rem);
      if (prof)
         __atomic_fetch_add(&g_prof_memcpy1_ns, (uint64_t)(os_time_get_nano() - t0), __ATOMIC_RELAXED);
   }

   if (prof) {
      __atomic_fetch_add(&g_prof_spans, 1ULL, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_prof_bytes, rem, __ATOMIC_RELAXED);
   }

   const uint8_t *upload_base = (ref_base != NULL) ? ref_base : src_base;
   if (mem->bar1_wc_ptr != NULL && s_shadow_bar1_write != 0) {
      bar1_wc_burst_write((uint8_t *)mem->bar1_wc_ptr + span_start,
                          upload_base + span_start, (size_t)rem);
      nvgpu_vk_bar1_mark_dirty(nvkmd_nvgpu_dev(mem->base.dev)->nvgpu);
      *total_uploaded += (size_t)rem;
      return VK_SUCCESS;
   }
   VkResult result = VK_SUCCESS;
   while (rem > 0 && result == VK_SUCCESS) {
      const size_t avail = (*batch_bytes < NVK_VRAM_SHADOW_SYNC_BATCH_B)
                              ? (NVK_VRAM_SHADOW_SYNC_BATCH_B - *batch_bytes)
                              : NVK_VRAM_SHADOW_SYNC_BATCH_B;
      const size_t slice = (size_t)MIN2(rem, (uint64_t)avail);
      int64_t tu0 = prof ? os_time_get_nano() : 0;
      result = upload_fn(ctx, mem->base.va->addr + off,
                         upload_base + off, slice);
      if (prof)
         __atomic_fetch_add(&g_prof_upload_fn_ns, (uint64_t)(os_time_get_nano() - tu0), __ATOMIC_RELAXED);
      if (result != VK_SUCCESS)
         break;
      off += slice;
      rem -= slice;
      *batch_bytes += slice;
      *total_uploaded += slice;
      if (*batch_bytes >= NVK_VRAM_SHADOW_SYNC_BATCH_B && sync_fn) {
         int64_t ts0 = prof ? os_time_get_nano() : 0;
         result = sync_fn(ctx);
         if (prof)
            __atomic_fetch_add(&g_prof_sync_fn_ns, (uint64_t)(os_time_get_nano() - ts0), __ATOMIC_RELAXED);
         *batch_bytes = 0;
      }
   }
   return result;
}

struct shadow_par_diff_ctx {
   const uint8_t *src_base;
   uint8_t *ref_base;
   uint64_t size_B;
   const uint32_t *chunks;
   const uint8_t *force_full;
   uint64_t *dirty_masks;
   uint32_t count;
   uint32_t tasks;
};

static inline bool
shadow_block_equal(const uint8_t *a, const uint8_t *b, size_t len)
{
   size_t i = 0;
#if defined(__x86_64__)
   for (; i + 64u <= len; i += 64u) {
      __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(a + i)),
                                 _mm_loadu_si128((const __m128i *)(b + i)));
      __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(a + i + 16u)),
                                 _mm_loadu_si128((const __m128i *)(b + i + 16u)));
      __m128i d2 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(a + i + 32u)),
                                 _mm_loadu_si128((const __m128i *)(b + i + 32u)));
      __m128i d3 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(a + i + 48u)),
                                 _mm_loadu_si128((const __m128i *)(b + i + 48u)));
      __m128i d = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
      uint64_t lo = (uint64_t)_mm_cvtsi128_si64(d);
      uint64_t hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(d, 8));
      if ((lo | hi) != 0ULL)
         return false;
   }
#elif defined(__aarch64__)
   for (; i + 64u <= len; i += 64u) {
      uint64x2_t d0 = veorq_u64(vld1q_u64((const uint64_t *)(a + i)),
                                vld1q_u64((const uint64_t *)(b + i)));
      uint64x2_t d1 = veorq_u64(vld1q_u64((const uint64_t *)(a + i + 16u)),
                                vld1q_u64((const uint64_t *)(b + i + 16u)));
      uint64x2_t d2 = veorq_u64(vld1q_u64((const uint64_t *)(a + i + 32u)),
                                vld1q_u64((const uint64_t *)(b + i + 32u)));
      uint64x2_t d3 = veorq_u64(vld1q_u64((const uint64_t *)(a + i + 48u)),
                                vld1q_u64((const uint64_t *)(b + i + 48u)));
      uint64x2_t d = vorrq_u64(vorrq_u64(d0, d1), vorrq_u64(d2, d3));
      if ((vgetq_lane_u64(d, 0) | vgetq_lane_u64(d, 1)) != 0ULL)
         return false;
   }
#endif
   for (; i + 8u <= len; i += 8u) {
      uint64_t va, vb;
      memcpy(&va, a + i, 8);
      memcpy(&vb, b + i, 8);
      if (va != vb)
         return false;
   }
   if (i < len && memcmp(a + i, b + i, len - i) != 0)
      return false;
   return true;
}

static inline bool
shadow_diff_copy_subblock(const uint8_t *src, uint8_t *ref, size_t len)
{
   size_t i = 0;
#if defined(__x86_64__)
   for (; i + 64u <= len; i += 64u) {
      __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(src + i)),
                                 _mm_loadu_si128((const __m128i *)(ref + i)));
      __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(src + i + 16u)),
                                 _mm_loadu_si128((const __m128i *)(ref + i + 16u)));
      __m128i d2 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(src + i + 32u)),
                                 _mm_loadu_si128((const __m128i *)(ref + i + 32u)));
      __m128i d3 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(src + i + 48u)),
                                 _mm_loadu_si128((const __m128i *)(ref + i + 48u)));
      __m128i d = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
      uint64_t lo = (uint64_t)_mm_cvtsi128_si64(d);
      uint64_t hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(d, 8));
      if ((lo | hi) != 0ULL) {
         memcpy(ref + i, src + i, len - i);
         return true;
      }
   }
#elif defined(__aarch64__)
   for (; i + 64u <= len; i += 64u) {
      uint64x2_t d0 = veorq_u64(vld1q_u64((const uint64_t *)(src + i)),
                                vld1q_u64((const uint64_t *)(ref + i)));
      uint64x2_t d1 = veorq_u64(vld1q_u64((const uint64_t *)(src + i + 16u)),
                                vld1q_u64((const uint64_t *)(ref + i + 16u)));
      uint64x2_t d2 = veorq_u64(vld1q_u64((const uint64_t *)(src + i + 32u)),
                                vld1q_u64((const uint64_t *)(ref + i + 32u)));
      uint64x2_t d3 = veorq_u64(vld1q_u64((const uint64_t *)(src + i + 48u)),
                                vld1q_u64((const uint64_t *)(ref + i + 48u)));
      uint64x2_t d = vorrq_u64(vorrq_u64(d0, d1), vorrq_u64(d2, d3));
      if ((vgetq_lane_u64(d, 0) | vgetq_lane_u64(d, 1)) != 0ULL) {
         memcpy(ref + i, src + i, len - i);
         return true;
      }
   }
#endif
   if (i < len && memcmp(src + i, ref + i, len - i) != 0) {
      memcpy(ref + i, src + i, len - i);
      return true;
   }
   return false;
}

static void
shadow_par_diff_worker(void *vctx, size_t task_idx)
{
   struct shadow_par_diff_ctx *c = vctx;
   const uint32_t start = (uint32_t)((task_idx * c->count) / c->tasks);
   const uint32_t end = (uint32_t)(((task_idx + 1u) * c->count) / c->tasks);

   for (uint32_t i = start; i < end; i++) {
      const uint32_t ch = c->chunks[i];
      const uint64_t chunk_off = (uint64_t)ch << s_shadow_chunk_shift;
      const uint64_t chunk_end = MIN2(c->size_B, chunk_off + s_shadow_chunk_B);
      const uint32_t num_subs = (uint32_t)((chunk_end - chunk_off + NVK_VRAM_SHADOW_SUBBLOCK_B - 1) /
                                           NVK_VRAM_SHADOW_SUBBLOCK_B);
      if (c->force_full[i]) {
         memcpy(c->ref_base + chunk_off, c->src_base + chunk_off, (size_t)(chunk_end - chunk_off));
         c->dirty_masks[i] = (num_subs >= 64u) ? ~0ULL : ((1ULL << num_subs) - 1ULL);
         continue;
      }
      uint64_t mask = 0ULL;
      for (uint64_t blk_off = chunk_off; blk_off < chunk_end;
           blk_off += NVK_VRAM_SHADOW_DIFF_BLOCK_B) {
         const uint64_t blk_end = MIN2(chunk_end, blk_off + NVK_VRAM_SHADOW_DIFF_BLOCK_B);
         if (shadow_block_equal(c->src_base + blk_off, c->ref_base + blk_off,
                                (size_t)(blk_end - blk_off)))
            continue;
         for (uint64_t sub_off = blk_off; sub_off < blk_end;
              sub_off += NVK_VRAM_SHADOW_SUBBLOCK_B) {
            const uint64_t sub_len = MIN2(NVK_VRAM_SHADOW_SUBBLOCK_B, blk_end - sub_off);
            if (shadow_diff_copy_subblock(c->src_base + sub_off, c->ref_base + sub_off,
                                          (size_t)sub_len)) {
               const uint32_t s = (uint32_t)((sub_off - chunk_off) / NVK_VRAM_SHADOW_SUBBLOCK_B);
               mask |= (1ULL << s);
            }
         }
      }
      c->dirty_masks[i] = mask;
   }
}

static bool
shadow_par_diff_enabled(void)
{
   static int s_par = -1;
   if (unlikely(s_par < 0)) {
      const char *v = getenv("NVK_SHADOW_PAR_DIFF");
      if (v && v[0] == '0' && v[1] == '\0')
         s_par = 0;
      else if (v && v[0] == '1' && v[1] == '\0')
         s_par = 1;
      else
#if defined(__x86_64__)
         s_par = 0; /* Rosetta GCD dispatch loses to single-threaded SSE2 up to >=4 MiB under load */
#else
         s_par = 1;
#endif
   }
   return s_par != 0;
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
   const bool prof = prof_submit_on();
   const int64_t td0 = prof ? os_time_get_nano() : 0;
   const uint64_t m1_0 = prof ? __atomic_load_n(&g_prof_memcpy1_ns, __ATOMIC_RELAXED) : 0;
   const uint64_t uf_0 = prof ? __atomic_load_n(&g_prof_upload_fn_ns, __ATOMIC_RELAXED) : 0;
   const uint64_t sf_0 = prof ? __atomic_load_n(&g_prof_sync_fn_ns, __ATOMIC_RELAXED) : 0;

   /* Collect active chunk indices; for >= 4 chunks (256 KiB), fan out fused
    * 1 KiB memcmp + ref_base snapshot copy across Apple Silicon P-cores via GCD. */
   uint32_t active_chunks[1024];
   uint8_t active_ff[1024];
   uint64_t dirty_masks[1024];
   uint32_t active_cnt = 0;
   const bool can_par = shadow_par_diff_enabled() && nchunks <= ARRAY_SIZE(active_chunks);
   if (can_par) {
      const uint32_t nwords = mem->shadow_dirty_words;
      for (uint32_t w = 0; w < nwords; w++) {
         uint64_t bits = scan_bits[w];
         while (bits) {
            uint32_t b = (uint32_t)__builtin_ctzll(bits);
            bits &= bits - 1ULL;
            uint32_t c = (w << 6) + b;
            if (c >= nchunks)
               break;
            active_chunks[active_cnt] = c;
            const uint64_t bit = 1ULL << b;
            active_ff[active_cnt] =
               ((force_full_bits != NULL) &&
                ((force_full_bits[w] & bit) != 0ULL) &&
                !vram_zeroed &&
                (mem->shadow_synced_bits == NULL ||
                 (mem->shadow_synced_bits[w] & bit) == 0ULL)) ? 1u : 0u;
            active_cnt++;
         }
      }
   }

   if (can_par && active_cnt >= 64u) {
      const uint32_t tasks = MIN2(4u, MAX2(2u, active_cnt / 32u));
      if (prof) {
         __atomic_fetch_add(&g_prof_diff_chunks, (uint64_t)active_cnt, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_prof_par_calls, 1ULL, __ATOMIC_RELAXED);
      }
      struct shadow_par_diff_ctx pctx = {
         .src_base = src_base,
         .ref_base = ref_base,
         .size_B = mem->base.size_B,
         .chunks = active_chunks,
         .force_full = active_ff,
         .dirty_masks = dirty_masks,
         .count = active_cnt,
         .tasks = tasks,
      };
      dispatch_apply_f(tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       &pctx, shadow_par_diff_worker);

      for (uint32_t i = 0; i < active_cnt && result == VK_SUCCESS; i++) {
         const uint32_t c = active_chunks[i];
         const uint64_t mask = dirty_masks[i];
         if (mask == 0ULL) {
            if (have_span) {
               result = shadow_upload_span(mem, span_start, span_end, false,
                                           upload_fn, sync_fn, ctx,
                                           batch_bytes, total_uploaded);
               have_span = false;
            }
            continue;
         }
         const uint32_t w = c >> 6;
         const uint64_t bit = 1ULL << (c & 63u);
         if (changed_bits_out)
            changed_bits_out[w] |= bit;
         if (mem->shadow_synced_bits)
            mem->shadow_synced_bits[w] |= bit;

         const uint64_t chunk_off = (uint64_t)c << s_shadow_chunk_shift;
         const uint64_t chunk_end = MIN2(mem->base.size_B, chunk_off + s_shadow_chunk_B);
         if (have_span && span_end != chunk_off) {
            result = shadow_upload_span(mem, span_start, span_end, false,
                                        upload_fn, sync_fn, ctx,
                                        batch_bytes, total_uploaded);
            have_span = false;
            if (result != VK_SUCCESS)
               break;
         }
         const uint32_t full_subs = (uint32_t)(s_shadow_chunk_B / NVK_VRAM_SHADOW_SUBBLOCK_B);
         const uint64_t full_mask = (full_subs >= 64u) ? ~0ULL : ((1ULL << full_subs) - 1ULL);
         if (mask == full_mask && chunk_end - chunk_off == s_shadow_chunk_B) {
            if (!have_span) {
               span_start = chunk_off;
               span_end = chunk_end;
               have_span = true;
            } else {
               span_end = chunk_end;
            }
            continue;
         }
         uint64_t m = mask;
         while (m && result == VK_SUCCESS) {
            const uint32_t s0 = (uint32_t)__builtin_ctzll(m);
            uint64_t shifted = m >> s0;
            uint32_t run = (~shifted == 0ULL) ? (64u - s0) : (uint32_t)__builtin_ctzll(~shifted);
            const uint64_t r_start = chunk_off + (uint64_t)s0 * NVK_VRAM_SHADOW_SUBBLOCK_B;
            const uint64_t r_end = MIN2(chunk_end, r_start + (uint64_t)run * NVK_VRAM_SHADOW_SUBBLOCK_B);
            if (have_span && span_end == r_start) {
               span_end = r_end;
            } else {
               if (have_span) {
                  result = shadow_upload_span(mem, span_start, span_end, false,
                                              upload_fn, sync_fn, ctx,
                                              batch_bytes, total_uploaded);
               }
               span_start = r_start;
               span_end = r_end;
               have_span = true;
            }
            if (s0 + run >= 64u)
               break;
            m &= ~(((1ULL << run) - 1ULL) << s0);
         }
      }

      if (have_span && result == VK_SUCCESS) {
         result = shadow_upload_span(mem, span_start, span_end, false,
                                     upload_fn, sync_fn, ctx,
                                     batch_bytes, total_uploaded);
      }

      if (prof) {
         uint64_t tot = (uint64_t)(os_time_get_nano() - td0);
         uint64_t sub = (__atomic_load_n(&g_prof_memcpy1_ns, __ATOMIC_RELAXED) - m1_0) +
                        (__atomic_load_n(&g_prof_upload_fn_ns, __ATOMIC_RELAXED) - uf_0) +
                        (__atomic_load_n(&g_prof_sync_fn_ns, __ATOMIC_RELAXED) - sf_0);
         if (tot > sub)
            __atomic_fetch_add(&g_prof_diff_ns, tot - sub, __ATOMIC_RELAXED);
      }
      return result;
   }

   const uint32_t nwords = mem->shadow_dirty_words;
   uint64_t scanned_chunks = 0;
   for (uint32_t w = 0; w < nwords && result == VK_SUCCESS; w++) {
      uint64_t bits = scan_bits[w];
      if (bits == 0ULL) {
         if (have_span) {
            result = shadow_upload_span(mem, span_start, span_end, false,
                                        upload_fn, sync_fn, ctx,
                                        batch_bytes, total_uploaded);
            have_span = false;
         }
         continue;
      }
      while (bits && result == VK_SUCCESS) {
         const uint32_t b = (uint32_t)__builtin_ctzll(bits);
         bits &= bits - 1ULL;
         const uint32_t c = (w << 6) + b;
         if (c >= nchunks)
            break;
         scanned_chunks++;
         const uint64_t bit = 1ULL << b;
         const uint64_t chunk_off = (uint64_t)c << s_shadow_chunk_shift;
         const uint64_t chunk_end = MIN2(mem->base.size_B,
                                         chunk_off + s_shadow_chunk_B);
         if (have_span && span_end != chunk_off) {
            result = shadow_upload_span(mem, span_start, span_end, false,
                                        upload_fn, sync_fn, ctx,
                                        batch_bytes, total_uploaded);
            have_span = false;
            if (result != VK_SUCCESS)
               break;
         }
         const bool force_full = (force_full_bits != NULL) &&
                                 ((force_full_bits[w] & bit) != 0ULL) &&
                                 !vram_zeroed &&
                                 (mem->shadow_synced_bits == NULL ||
                                  (mem->shadow_synced_bits[w] & bit) == 0ULL);

         if (force_full) {
            if (ref_base != NULL) {
               int64_t t0 = prof ? os_time_get_nano() : 0;
               memcpy(ref_base + chunk_off, src_base + chunk_off, (size_t)(chunk_end - chunk_off));
               if (prof)
                  __atomic_fetch_add(&g_prof_memcpy1_ns, (uint64_t)(os_time_get_nano() - t0), __ATOMIC_RELAXED);
            }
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
         for (uint64_t blk_off = chunk_off; blk_off < chunk_end && result == VK_SUCCESS;
              blk_off += NVK_VRAM_SHADOW_DIFF_BLOCK_B) {
            const uint64_t blk_end = MIN2(chunk_end, blk_off + NVK_VRAM_SHADOW_DIFF_BLOCK_B);
            if (shadow_block_equal(src_base + blk_off, ref_base + blk_off,
                                   (size_t)(blk_end - blk_off))) {
               if (have_span) {
                  result = shadow_upload_span(mem, span_start, span_end, false,
                                              upload_fn, sync_fn, ctx,
                                              batch_bytes, total_uploaded);
                  have_span = false;
               }
               continue;
            }
            for (uint64_t sub_off = blk_off; sub_off < blk_end && result == VK_SUCCESS;
                 sub_off += NVK_VRAM_SHADOW_SUBBLOCK_B) {
               const uint64_t sub_len = MIN2(NVK_VRAM_SHADOW_SUBBLOCK_B, blk_end - sub_off);
               if (shadow_diff_copy_subblock(src_base + sub_off, ref_base + sub_off, (size_t)sub_len)) {
                  if (!have_span) {
                     span_start = sub_off;
                     span_end = sub_off + sub_len;
                     have_span = true;
                  } else {
                     span_end = sub_off + sub_len;
                  }
                  chunk_changed = true;
               } else if (have_span) {
                  result = shadow_upload_span(mem, span_start, span_end, false,
                                              upload_fn, sync_fn, ctx,
                                              batch_bytes, total_uploaded);
                  have_span = false;
               }
            }
         }
         if (chunk_changed) {
            if (changed_bits_out)
               changed_bits_out[w] |= bit;
            if (mem->shadow_synced_bits)
               mem->shadow_synced_bits[w] |= bit;
         }
      }
   }
   if (prof && scanned_chunks > 0)
      __atomic_fetch_add(&g_prof_diff_chunks, scanned_chunks, __ATOMIC_RELAXED);

   if (have_span && result == VK_SUCCESS) {
      result = shadow_upload_span(mem, span_start, span_end, false,
                                  upload_fn, sync_fn, ctx,
                                  batch_bytes, total_uploaded);
   }

   if (prof) {
      uint64_t tot = (uint64_t)(os_time_get_nano() - td0);
      uint64_t sub = (__atomic_load_n(&g_prof_memcpy1_ns, __ATOMIC_RELAXED) - m1_0) +
                     (__atomic_load_n(&g_prof_upload_fn_ns, __ATOMIC_RELAXED) - uf_0) +
                     (__atomic_load_n(&g_prof_sync_fn_ns, __ATOMIC_RELAXED) - sf_0);
      if (tot > sub)
         __atomic_fetch_add(&g_prof_diff_ns, tot - sub, __ATOMIC_RELAXED);
   }

   return result;
}

static void
vb_promo_maybe_queue_demote(struct nvkmd_nvgpu_mem *mem, size_t uploaded_B)
{
   if (mem->promoted_gart_iova == 0ULL)
      return;
   const bool active_ring = mem->use_active_cooldown;
   const bool quiet_auto_demote = mem->is_quiet_promoted && !active_ring;
   const bool opt_in_demote = (s_vb_demote_submits > 0U && s_vb_demote_faults > 0U);
   pthread_mutex_lock(&mem->shadow_lock);
   if (mem->promoted_gart_iova != 0ULL && !mem->promo_demote_queued) {
      mem->promo_dirty_submits++;
      mem->promo_uploaded_bytes += (uint64_t)uploaded_B;
      bool should_demote = false;
      static int s_demote_churn = -1;
      if (unlikely(s_demote_churn < 0)) {
         const char *v = getenv("NVK_VRAM_DEMOTE_CHURN");
         s_demote_churn = (v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' ||
                                 v[0] == 't' || v[0] == 'T')) ? 1 : 0;
      }
      if (active_ring) {
         if (s_demote_churn) {
            if (mem->promo_dirty_submits >= 32U &&
                ((uint64_t)mem->promo_fault_count >=
                    (uint64_t)mem->promo_dirty_submits * 48ULL ||
                 mem->promo_uploaded_bytes >= mem->base.size_B * 8ULL)) {
               should_demote = true;
            }
         } else {
            if (mem->promo_dirty_submits >= 64U &&
                ((uint64_t)mem->promo_fault_count >=
                    (uint64_t)mem->promo_dirty_submits * 48ULL ||
                 (mem->promo_uploaded_bytes >= mem->base.size_B * 32ULL &&
                  mem->promo_uploaded_bytes >= (uint64_t)mem->promo_dirty_submits * (512ULL << 10)))) {
               should_demote = true;
            }
         }
      } else if (opt_in_demote) {
         if (mem->promo_dirty_submits >= s_vb_demote_submits &&
             (uint64_t)mem->promo_fault_count >=
                (uint64_t)mem->promo_dirty_submits * (uint64_t)s_vb_demote_faults) {
            should_demote = true;
         }
      } else if (s_demote_churn) {
         /* Keep static/low-churn buffers in GDDR7 VRAM forever; demote sustained
          * streaming rings back to L2-cached GART_RO once they rewrite >= 16x their
          * size while averaging >= 32 KiB/submit or >= 3 faults/submit over >= 96 submits. */
         if (mem->promo_dirty_submits >= 96U &&
             mem->promo_uploaded_bytes >= mem->base.size_B * 16ULL &&
             (mem->promo_uploaded_bytes >= (uint64_t)mem->promo_dirty_submits * (32ULL << 10) ||
              (uint64_t)mem->promo_fault_count >= (uint64_t)mem->promo_dirty_submits * 3ULL)) {
            should_demote = true;
         }
      } else if (quiet_auto_demote) {
         /* BDA/quiet buffer: only demote genuine high-rate streaming rings
          * (>= 32x size and >= 512 KiB/submit average over >= 64 dirty submits),
          * never nearly static buffers accumulating lifetime bytes. */
         if (mem->promo_dirty_submits >= 64U &&
             mem->promo_uploaded_bytes >= mem->base.size_B * 32ULL &&
             mem->promo_uploaded_bytes >= (uint64_t)mem->promo_dirty_submits * (512ULL << 10)) {
            should_demote = true;
         }
      } else {
         /* Geom-promoted buffer: retain dynamic VB/CB buffers with moderate per-submit
          * deltas, only demoting pure high-churn streaming rings rewriting >= 32x
          * their size at >= geom_demote_kb KiB/submit average over >= 96 dirty submits. */
         static int64_t s_geom_demote_kb = -1;
         if (unlikely(s_geom_demote_kb < 0)) {
            const char *ev = getenv("NVK_VRAM_DEMOTE_GEOM_KB");
            if (ev && ev[0] != '\0') {
               char *end = NULL;
               unsigned long long v = strtoull(ev, &end, 10);
               s_geom_demote_kb = (end != ev) ? (int64_t)v : 256;
            } else {
               s_geom_demote_kb = 256;
            }
         }
         if (s_geom_demote_kb > 0 &&
             mem->promo_dirty_submits >= 96U &&
             mem->promo_uploaded_bytes >= mem->base.size_B * 32ULL &&
             mem->promo_uploaded_bytes >= (uint64_t)mem->promo_dirty_submits * ((uint64_t)s_geom_demote_kb << 10)) {
            should_demote = true;
         }
      }
      if (should_demote) {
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
         const uint32_t eff_cooldown = shadow_eff_cooldown(mem);
         const bool use_hot_diff = (eff_cooldown > 0 &&
                                    mem->shadow_ref_ptr != NULL &&
                                    mem->shadow_hot_bits != NULL &&
                                    mem->shadow_hot_idle != NULL &&
                                    (__atomic_load_n(&mem->shadow_client_map, __ATOMIC_ACQUIRE) != NULL ||
                                     __atomic_load_n(&mem->shadow_hot_count, __ATOMIC_ACQUIRE) > 0));

         if (!use_hot_diff) {
            /* Legacy / cross-process thunk path: snapshot dirty_bits, re-arm PROT_READ,
             * upload coalesced full 64 KiB chunks (updating shadow_ref_ptr if present). */
            uint64_t stack_bits[32];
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
                     const uint32_t gap_chunks = (uint32_t)(s_mprotect_gap_B >> s_shadow_chunk_shift);
                     uint32_t c = 0;
                     while (c < nchunks) {
                        if (!(copy[c >> 6] & (1ULL << (c & 63u)))) {
                           c++;
                           continue;
                        }
                        uint32_t start = c;
                        uint32_t run_end = c + 1u;
                        c++;
                        while (c < nchunks) {
                           if (copy[c >> 6] & (1ULL << (c & 63u))) {
                              run_end = c + 1u;
                              c++;
                           } else if (gap_chunks > 0u && c - run_end < gap_chunks) {
                              c++;
                           } else {
                              break;
                           }
                        }
                        uint64_t off = (uint64_t)start << s_shadow_chunk_shift;
                        uint64_t end = MIN2(mem->base.size_B, (uint64_t)run_end << s_shadow_chunk_shift);
                        int64_t tm0 = prof_submit_on() ? os_time_get_nano() : 0;
                        mprotect(cmap + off, (size_t)(end - off), PROT_READ);
                        if (prof_submit_on()) {
                           __atomic_fetch_add(&g_prof_mprotect_ns, (uint64_t)(os_time_get_nano() - tm0), __ATOMIC_RELAXED);
                           __atomic_fetch_add(&g_prof_mprotect_calls, 1ULL, __ATOMIC_RELAXED);
                        }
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
                        uint64_t off = (uint64_t)start << s_shadow_chunk_shift;
                        uint64_t end = MIN2(mem->base.size_B, (uint64_t)c << s_shadow_chunk_shift);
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
                     vb_promo_maybe_queue_demote(mem, total_uploaded - before);
                  }
               }

               if (copy != stack_bits)
                  free(copy);
            }
         } else {
            /* Adaptive hot-chunk cooldown + 1 KiB SIMD snapshot diff path:
             * Pre-diff cooling re-arms PROT_READ BEFORE scanning so cooled chunks
             * are diffed exactly ONCE (zero pass-2 re-diff, 100% race-free). */
            uint64_t stack_buf[5 * 32];
            const size_t words_bytes = (size_t)nwords * sizeof(uint64_t);
            uint64_t *scratch = (nwords <= 32)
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
               uint32_t cool_count = 0;

               memset(cool_bits, 0, words_bytes);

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
                  /* Retire any hot chunks that reached eff_cooldown on the prior submit
                   * BEFORE diffing so one single scan catches all pre-mprotect writes.
                   * When using aligned fault windows, retire each window only once all
                   * hot chunks in that window are cold so every window re-arms in 1
                   * coalesced mprotect(PROT_READ). */
                  const uint32_t win = mem->use_active_cooldown
                                          ? shadow_active_ring_win()
                                          : s_vram_shadow_fault_window;
                  if (mem->shadow_client_map != NULL && win > 1u) {
                     const uint64_t win_mask_base =
                        (win >= 64u) ? ~0ULL : ((1ULL << win) - 1ULL);
                     for (uint32_t ws = 0; ws < nchunks; ws += win) {
                        const uint32_t ww = ws >> 6;
                        const uint32_t wb = ws & 63u;
                        const uint64_t wmask = win_mask_base << wb;
                        uint64_t hb = mem->shadow_hot_bits[ww] & wmask;
                        if (hb == 0ULL)
                           continue;
                        uint64_t t = hb;
                        bool all_cold = true;
                        uint32_t cnt = 0;
                        while (t) {
                           uint32_t b = (uint32_t)__builtin_ctzll(t);
                           t &= t - 1ULL;
                           uint32_t c = (ww << 6) + b;
                           if (c >= nchunks)
                              break;
                           if (mem->shadow_hot_idle[c] < eff_cooldown) {
                              all_cold = false;
                              break;
                           }
                           cnt++;
                        }
                        if (all_cold && cnt > 0) {
                           cool_bits[ww] |= hb;
                           cool_count += cnt;
                        }
                     }
                  } else {
                     for (uint32_t w = 0; w < nwords; w++) {
                        uint64_t bits = mem->shadow_hot_bits[w];
                        while (bits) {
                           uint32_t b = (uint32_t)__builtin_ctzll(bits);
                           bits &= bits - 1ULL;
                           uint32_t c = (w << 6) + b;
                           if (c >= nchunks)
                              break;
                           if (mem->shadow_hot_idle[c] >= eff_cooldown ||
                               mem->shadow_client_map == NULL) {
                              cool_bits[w] |= (1ULL << b);
                              cool_count++;
                           }
                        }
                     }
                  }
                  if (cool_count > 0) {
                     if (mem->shadow_client_map != NULL) {
                        uint8_t *cmap = (uint8_t *)mem->shadow_client_map;
                        const uint32_t gap_chunks = (uint32_t)(s_mprotect_gap_B >> s_shadow_chunk_shift);
                        uint32_t c = 0;
                        while (c < nchunks) {
                           if (!(cool_bits[c >> 6] & (1ULL << (c & 63u)))) {
                              c++;
                              continue;
                           }
                           uint32_t start = c;
                           uint32_t run_end = c + 1u;
                           c++;
                           while (c < nchunks) {
                              const uint32_t cw = c >> 6;
                              const uint64_t cb = 1ULL << (c & 63u);
                              if (cool_bits[cw] & cb) {
                                 run_end = c + 1u;
                                 c++;
                              } else if ((mem->shadow_hot_bits[cw] & cb) != 0ULL) {
                                 /* Still hot (RW): must not merge across it! */
                                 break;
                              } else if (gap_chunks > 0u && c - run_end < gap_chunks) {
                                 c++;
                              } else {
                                 break;
                              }
                           }
                           uint64_t off = (uint64_t)start << s_shadow_chunk_shift;
                           uint64_t end = MIN2(mem->base.size_B, (uint64_t)run_end << s_shadow_chunk_shift);
                           int64_t tm0 = prof_submit_on() ? os_time_get_nano() : 0;
                           mprotect(cmap + off, (size_t)(end - off), PROT_READ);
                           if (prof_submit_on()) {
                              __atomic_fetch_add(&g_prof_mprotect_ns, (uint64_t)(os_time_get_nano() - tm0), __ATOMIC_RELAXED);
                              __atomic_fetch_add(&g_prof_mprotect_calls, 1ULL, __ATOMIC_RELAXED);
                           }
                        }
                     }
                     for (uint32_t w = 0; w < nwords; w++) {
                        uint64_t cb = cool_bits[w];
                        if (!cb)
                           continue;
                        mem->shadow_hot_bits[w] &= ~cb;
                        while (cb) {
                           uint32_t b = (uint32_t)__builtin_ctzll(cb);
                           cb &= cb - 1ULL;
                           uint32_t c = (w << 6) + b;
                           if (c < nchunks)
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
                  if (mem->shadow_hot_count > 0) {
                     memcpy(hot_copy, mem->shadow_hot_bits, words_bytes);
                     hot_any = true;
                  } else {
                     memset(hot_copy, 0, words_bytes);
                  }
               } else {
                  memset(hot_copy, 0, words_bytes);
               }
               pthread_mutex_unlock(&mem->shadow_lock);

               memset(changed_bits, 0, words_bytes);
               for (uint32_t w = 0; w < nwords; w++) {
                  scan_bits[w] = dirty_copy[w] | hot_copy[w] | cool_bits[w];
                  if (scan_bits[w] != 0ULL)
                     scan_any = true;
               }

               if (scan_any) {
                  const size_t before = total_uploaded;
                  result = shadow_diff_and_upload_chunks(mem, scan_bits, dirty_copy,
                                                         changed_bits,
                                                         upload_fn, sync_fn, ctx,
                                                         &batch_bytes, &total_uploaded);

                  if (result == VK_SUCCESS && hot_any) {
                     const uint32_t win = mem->use_active_cooldown
                                             ? shadow_active_ring_win()
                                             : s_vram_shadow_fault_window;
                     pthread_mutex_lock(&mem->shadow_lock);
                     for (uint32_t w = 0; w < nwords; w++) {
                        uint64_t hb = hot_copy[w] & mem->shadow_hot_bits[w];
                        uint64_t ch = changed_bits[w];
                        while (hb) {
                           uint32_t b = (uint32_t)__builtin_ctzll(hb);
                           hb &= hb - 1ULL;
                           uint32_t c = (w << 6) + b;
                           if (c >= nchunks)
                              break;
                           if (ch & (1ULL << b)) {
                              mem->shadow_hot_idle[c] = 0;
                           } else {
                              uint32_t nxt = (uint32_t)mem->shadow_hot_idle[c] + 1u;
                              mem->shadow_hot_idle[c] = (uint16_t)MIN2(nxt, 65535u);
                           }
                        }
                     }
                     /* Window-aligned fast-cool behind a forward-moving ring cursor:
                      * retire whole clean aligned win-chunk windows together in one
                      * mprotect(PROT_READ) instead of shattering into 64 KiB syscalls.
                      * Skip when hot working set is <= 4 MiB so small rings stay fault-free. */
                     if (win > 1u && mem->shadow_hot_count > 16u) {
                        const uint64_t win_mask_base =
                           (win >= 64u) ? ~0ULL : ((1ULL << win) - 1ULL);
                        for (uint32_t ws = 0; ws < nchunks; ws += win) {
                           const uint32_t we = MIN2(nchunks, ws + win);
                           const uint32_t ww = ws >> 6;
                           const uint32_t wb = ws & 63u;
                           const uint64_t wmask = win_mask_base << wb;
                           uint64_t hcool = hot_copy[ww] & mem->shadow_hot_bits[ww] & wmask;
                           if (hcool == 0ULL)
                              continue;
                           if ((changed_bits[ww] & wmask) != 0ULL)
                              continue;
                           if (we >= nchunks)
                              continue;
                           const uint32_t nw = we >> 6;
                           const uint32_t nb = we & 63u;
                           const uint32_t ncnt = MIN2(win, nchunks - we);
                           const uint64_t nmask =
                              ((ncnt >= 64u) ? ~0ULL : ((1ULL << ncnt) - 1ULL)) << nb;
                           if ((changed_bits[nw] & nmask) == 0ULL)
                              continue;
                           while (hcool) {
                              uint32_t b = (uint32_t)__builtin_ctzll(hcool);
                              hcool &= hcool - 1ULL;
                              uint32_t c = (ww << 6) + b;
                              if (c < nchunks)
                                 mem->shadow_hot_idle[c] = (uint16_t)MIN2(eff_cooldown, 65535u);
                           }
                        }
                     }
                     pthread_mutex_unlock(&mem->shadow_lock);
                  }
                  if (total_uploaded > before) {
                     synced_bufs++;
                     vb_promo_maybe_queue_demote(mem, total_uploaded - before);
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
   if (va == 0) return "-";
   if (!diag_depth_mem_on()) {
#ifdef __APPLE__
      pthread_rwlock_rdlock(&g_gart_diag_lock);
      list_for_each_entry(struct nvkmd_nvgpu_mem, gm, &g_gart_diag_list, gart_diag_link) {
         if (gm->base.dev == dev && gm->base.va &&
             va >= gm->base.va->addr && va < gm->base.va->addr + gm->base.size_B) {
            pthread_rwlock_unlock(&g_gart_diag_lock);
            return "GART";
         }
      }
      pthread_rwlock_unlock(&g_gart_diag_lock);

      pthread_rwlock_rdlock(&g_shadow_rwlock);
      list_for_each_entry(struct nvkmd_nvgpu_mem, sm, &g_shadow_list, shadow_link) {
         if (sm->base.dev == dev && sm->base.va &&
             va >= sm->base.va->addr && va < sm->base.va->addr + sm->base.size_B) {
            pthread_rwlock_unlock(&g_shadow_rwlock);
            return "SHADOW-VRAM";
         }
      }
      pthread_rwlock_unlock(&g_shadow_rwlock);
      return "VRAM";
#else
      (void)dev;
      return "-";
#endif
   }
   (void)dev;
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
      (uint32_t)((size_B + s_shadow_chunk_B - 1) >> s_shadow_chunk_shift);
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
   if (prefer_vram_upload && size_B >= s_shadow_chunk_B) {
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

   /* Align all >= 2 MB allocations to 2 MB and all >= 64 KB allocations to 64 KB
    * (without inflating size_B) so both phys_or_iova and GPU VA hit the 2 MB PD0
    * and 64 KB PT_64K fast paths in nvgpu_mmu_map_ex(). */
   if (size_B >= (2ULL << 20)) {
      align_B = MAX2(align_B, 2ULL << 20);
   } else if (size_B >= 65536ULL) {
      align_B = MAX2(align_B, 65536ULL);
   }

   struct nvkmd_nvgpu_mem *mem = CALLOC_STRUCT(nvkmd_nvgpu_mem);
   if (mem == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   mem->shadow_shm_fd = -1;

   mem->pte_kind = pte_kind;
   mem->tile_mode = tile_mode;
   mem->alloc_obj_type = log_obj ? (uint8_t)log_obj->type : 0;

   if ((want_bar1 || try_opp_bar1) &&
       nvgpu_vk_alloc_bar1(dev->nvgpu, size_B, align_B,
                           &mem->phys_or_iova, &mem->bar1_wc_ptr) == 0) {
      mem->is_bar1 = true;
      mem->is_gart = false;
      use_gart = false;
#ifdef __APPLE__
      const bool want_bar1_shadow = s_bar1_client_shadow != 0 &&
                                    (flags & NVKMD_MEM_ALLOW_BAR1_SHADOW) != 0 &&
                                    size_B >= 16384ULL &&
                                    shadow_exc_ensure_started();
      if (want_bar1_shadow && nvkmd_init_shadow_backing(mem, size_B)) {
         /* mem->gart_cpu_ptr holds Normal-WB host shadow; mem->bar1_wc_ptr holds WC BAR1. */
         mem->bar1_shadowed = true;
         nvgpu_vk_bar1_adjust_direct(dev->nvgpu, -1);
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
         } else if (align_B > 65536ULL &&
                    nvgpu_vk_alloc_gart(dev->nvgpu, size_B, 65536ULL,
                                        &mem->phys_or_iova, &mem->gart_cpu_ptr) == 0) {
            allocated_gart = true;
         } else if (allow_vram_shadow && size_B >= s_shadow_chunk_B) {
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
   if (mem->is_gart)
      gart_diag_track_add(mem);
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
   } else if (s_auto_vram_promote != 0 &&
              allow_vram_shadow && mem->is_gart && !mem->is_bar1 &&
              size_B >= (512ULL << 10) && size_B <= (128ULL << 20)) {
      pthread_mutex_lock(&g_vb_promo_lock);
      for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
         if (g_vb_promo_cands[i].state == 0U) {
            g_vb_promo_cands[i].mem = mem;
            g_vb_promo_cands[i].probe_map = NULL;
            g_vb_promo_cands[i].va_start = mem->base.va->addr;
            g_vb_promo_cands[i].va_end = mem->base.va->addr + size_B;
            g_vb_promo_cands[i].size_B = size_B;
            g_vb_promo_cands[i].promo_sample_hash = 0ULL;
            g_vb_promo_cands[i].alloc_seq = __atomic_load_n(&g_vb_submit_seq, __ATOMIC_RELAXED);
            g_vb_promo_cands[i].probe_seq = 0U;
            g_vb_promo_cands[i].probe_fails = 0U;
            g_vb_promo_cands[i].is_quiet_promo = 0U;
            g_vb_promo_cands[i].bda_probe_ready = 0U;
            g_vb_promo_cands[i].is_active_ring_promo = 0U;
            __atomic_store_n(&g_vb_promo_cands[i].hits, 0U, __ATOMIC_RELAXED);
            __atomic_store_n(&g_vb_promo_cands[i].bda_hits, 0U, __ATOMIC_RELAXED);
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

   if (prof_submit_on() && mem->is_gart) {
      if (flags & NVKMD_MEM_SHARED)
         __atomic_fetch_add(&g_prof_gart_shared_B, (int64_t)size_B, __ATOMIC_RELAXED);
      else if (flags & NVKMD_MEM_LOCAL)
         __atomic_fetch_add(&g_prof_gart_local_map_B, (int64_t)size_B, __ATOMIC_RELAXED);
      else if (size_B < (512ULL << 10))
         __atomic_fetch_add(&g_prof_gart_small_B, (int64_t)size_B, __ATOMIC_RELAXED);
      else
         __atomic_fetch_add(&g_prof_gart_large_B, (int64_t)size_B, __ATOMIC_RELAXED);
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

   if (prof_submit_on() && mem->is_gart) {
      if (flags & NVKMD_MEM_SHARED)
         __atomic_fetch_add(&g_prof_gart_shared_B, (int64_t)size_B, __ATOMIC_RELAXED);
      else if (flags & NVKMD_MEM_LOCAL)
         __atomic_fetch_add(&g_prof_gart_local_map_B, (int64_t)size_B, __ATOMIC_RELAXED);
      else if (size_B < (512ULL << 10))
         __atomic_fetch_add(&g_prof_gart_small_B, (int64_t)size_B, __ATOMIC_RELAXED);
      else
         __atomic_fetch_add(&g_prof_gart_large_B, (int64_t)size_B, __ATOMIC_RELAXED);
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
   if (mem->is_gart)
      gart_diag_track_del(mem);
   pthread_mutex_lock(&g_vb_promo_lock);
   for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
      if (g_vb_promo_cands[i].mem == mem) {
         if (g_vb_promo_cands[i].probe_map != NULL) {
            (void)mprotect(g_vb_promo_cands[i].probe_map, (size_t)g_vb_promo_cands[i].size_B,
                           PROT_READ | PROT_WRITE);
            g_vb_promo_cands[i].probe_map = NULL;
         }
         if (__atomic_exchange_n(&g_vb_promo_cands[i].bda_probe_ready, 0U, __ATOMIC_ACQ_REL) != 0U &&
             __atomic_load_n(&g_bda_probe_candidates, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_bda_probe_candidates, 1U, __ATOMIC_RELEASE);
         uint32_t prev_st = __atomic_exchange_n(&g_vb_promo_cands[i].state, 0U, __ATOMIC_ACQ_REL);
         g_vb_promo_cands[i].mem = NULL;
         g_vb_promo_cands[i].va_start = 0ULL;
         g_vb_promo_cands[i].va_end = 0ULL;
         g_vb_promo_cands[i].size_B = 0ULL;
         g_vb_promo_cands[i].promo_sample_hash = 0ULL;
         g_vb_promo_cands[i].is_quiet_promo = 0U;
         g_vb_promo_cands[i].is_active_ring_promo = 0U;
         __atomic_store_n(&g_vb_promo_cands[i].bda_hits, 0U, __ATOMIC_RELAXED);
         if (prev_st == 2U && __atomic_load_n(&g_vb_promo_pending, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
      }
   }
   if (mem->gart_client_map) {
      nvk_demoted_unregister_range((uintptr_t)mem->gart_client_map, (size_t)mem->base.size_B);
   }
   if (mem->promoted_gart_iova != 0ULL) {
      g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, mem->base.size_B);
      if (mem->is_quiet_promoted)
         g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, mem->base.size_B);
   }
   vb_promo_refresh_active_locked();
   pthread_mutex_unlock(&g_vb_promo_lock);

   if (dev->ext_promo_detach_fn != NULL) {
      uint32_t slot = mem->shadow_ext_from_promo_tbl ? mem->promo_tbl_slot : UINT32_MAX;
      dev->ext_promo_detach_fn(&dev->base, mem, slot, true);
      if (mem->shadow_ext_from_promo_tbl) {
         mem->shadow_ext_from_promo_tbl = false;
         mem->shadow_ext_meta_ptr = NULL;
         mem->promo_tbl_slot = UINT32_MAX;
         __atomic_fetch_sub(&g_shadow_ext_count, 1U, __ATOMIC_RELEASE);
      }
   }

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
      nvkmd_nvgpu_va_cache_evict_phys(dev, mem->promoted_gart_iova, mem->base.size_B, true);
      if (prof_submit_on())
         __atomic_fetch_sub(&g_prof_gart_promoted_B, (int64_t)mem->base.size_B, __ATOMIC_RELAXED);
      nvgpu_vk_free_gart(dev->nvgpu, mem->promoted_gart_iova, mem->base.size_B);
      mem->promoted_gart_iova = 0ULL;
   }
#endif
   nvkmd_nvgpu_va_cache_evict_phys(dev, mem->phys_or_iova, mem->base.size_B, mem->is_gart);
   if (mem->imported_export_id != 0) {
      NVGPUVkImportedMem imp = { .export_id = mem->imported_export_id };
      nvgpu_vk_mem_release_imported(dev->nvgpu, &imp);
   } else if (mem->is_bar1) {
      if (mem->bar1_shadowed)
         nvgpu_vk_bar1_adjust_direct(dev->nvgpu, +1);
      nvgpu_vk_free_bar1(dev->nvgpu, mem->phys_or_iova, mem->base.size_B);
   } else if (mem->is_gart) {
      if (prof_submit_on()) {
         if (mem->base.flags & NVKMD_MEM_SHARED)
            __atomic_fetch_sub(&g_prof_gart_shared_B, (int64_t)mem->base.size_B, __ATOMIC_RELAXED);
         else if (mem->base.flags & NVKMD_MEM_LOCAL)
            __atomic_fetch_sub(&g_prof_gart_local_map_B, (int64_t)mem->base.size_B, __ATOMIC_RELAXED);
         else if (mem->base.size_B < (512ULL << 10))
            __atomic_fetch_sub(&g_prof_gart_small_B, (int64_t)mem->base.size_B, __ATOMIC_RELAXED);
         else
            __atomic_fetch_sub(&g_prof_gart_large_B, (int64_t)mem->base.size_B, __ATOMIC_RELAXED);
      }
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
   if (mem->is_bar1 && !mem->is_vram_shadow && map) {
      nvk_bar1_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
   }
   if (map && mem->gart_client_map_count > 0U) {
      pthread_mutex_lock(&g_vb_promo_lock);
      for (uint32_t i = 0; i < g_vb_promo_high_water; i++) {
         if (g_vb_promo_cands[i].mem == mem && g_vb_promo_cands[i].probe_map == map) {
            (void)mprotect(map, (size_t)mem->base.size_B, PROT_READ | PROT_WRITE);
            g_vb_promo_cands[i].probe_map = NULL;
            if (__atomic_load_n(&g_vb_promo_cands[i].state, __ATOMIC_RELAXED) == 3U) {
               __atomic_store_n(&g_vb_promo_cands[i].state, 1U, __ATOMIC_RELEASE);
            } else if (__atomic_load_n(&g_vb_promo_cands[i].state, __ATOMIC_RELAXED) == 2U &&
                       g_vb_promo_cands[i].is_quiet_promo) {
               g_vb_promo_cands[i].is_quiet_promo = 0U;
               __atomic_store_n(&g_vb_promo_cands[i].state, 1U, __ATOMIC_RELEASE);
               if (__atomic_load_n(&g_vb_promo_pending, __ATOMIC_RELAXED) > 0U)
                  __atomic_fetch_sub(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
            }
            vb_promo_refresh_active_locked();
            break;
         }
      }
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
   if (map) {
      nvk_demoted_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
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
   if (mem->is_bar1 && !mem->is_vram_shadow && map) {
      nvk_bar1_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
   }
   if (map && mem->gart_client_map_count > 0U) {
      pthread_mutex_lock(&g_vb_promo_lock);
      for (uint32_t i = 0; i < g_vb_promo_high_water; i++) {
         if (g_vb_promo_cands[i].mem == mem && g_vb_promo_cands[i].probe_map == map) {
            (void)mprotect(map, (size_t)mem->base.size_B, PROT_READ | PROT_WRITE);
            g_vb_promo_cands[i].probe_map = NULL;
            if (__atomic_load_n(&g_vb_promo_cands[i].state, __ATOMIC_RELAXED) == 3U) {
               __atomic_store_n(&g_vb_promo_cands[i].state, 1U, __ATOMIC_RELEASE);
            } else if (__atomic_load_n(&g_vb_promo_cands[i].state, __ATOMIC_RELAXED) == 2U &&
                       g_vb_promo_cands[i].is_quiet_promo) {
               g_vb_promo_cands[i].is_quiet_promo = 0U;
               __atomic_store_n(&g_vb_promo_cands[i].state, 1U, __ATOMIC_RELEASE);
               if (__atomic_load_n(&g_vb_promo_pending, __ATOMIC_RELAXED) > 0U)
                  __atomic_fetch_sub(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
            }
            vb_promo_refresh_active_locked();
            break;
         }
      }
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
   if (map) {
      nvk_demoted_unregister_range((uintptr_t)map, (size_t)mem->base.size_B);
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
static void
vb_promo_release_slot(int slot)
{
   if (slot < 0 || slot >= (int)NVK_VB_PROMO_MAX_CANDS)
      return;
   pthread_mutex_lock(&g_vb_promo_lock);
   struct vb_promo_cand *c = &g_vb_promo_cands[slot];
   if (__atomic_load_n(&c->state, __ATOMIC_RELAXED) == 4U) {
      c->mem = NULL;
      c->probe_map = NULL;
      c->va_start = 0ULL;
      c->va_end = 0ULL;
      c->size_B = 0ULL;
      c->promo_sample_hash = 0ULL;
      c->is_quiet_promo = 0U;
      c->is_active_ring_promo = 0U;
      __atomic_store_n(&c->state, 0U, __ATOMIC_RELEASE);
      vb_promo_refresh_active_locked();
   }
   pthread_mutex_unlock(&g_vb_promo_lock);
}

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

   if (!nvkmd_nvgpu_has_pending_vram_promotions()) {
      pthread_mutex_unlock(&g_shadow_sync_lock);
      return VK_SUCCESS;
   }

   if (sync_queue_fn != NULL) {
      VkResult sres = sync_queue_fn(ctx);
      if (sres == VK_NOT_READY) {
         pthread_mutex_unlock(&g_shadow_sync_lock);
         return VK_SUCCESS;
      }
      if (sres != VK_SUCCESS) {
         pthread_mutex_unlock(&g_shadow_sync_lock);
         return sres;
      }
      queue_synced = true;
   }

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
      const double up_mb = mem->promo_uploaded_bytes / (1024.0 * 1024.0);
      __atomic_store_n(&mem->promo_demote_queued, false, __ATOMIC_RELEASE);
      if (__atomic_load_n(&g_vb_demote_pending, __ATOMIC_RELAXED) > 0U)
         __atomic_fetch_sub(&g_vb_demote_pending, 1U, __ATOMIC_RELEASE);
      pthread_mutex_unlock(&mem->shadow_lock);

      if (mem->shadow_ext_from_promo_tbl && nvdev->ext_promo_detach_fn != NULL) {
         nvdev->ext_promo_detach_fn(dev, mem, mem->promo_tbl_slot, false);
         mem->shadow_ext_from_promo_tbl = false;
         mem->shadow_ext_meta_ptr = NULL;
         mem->promo_tbl_slot = UINT32_MAX;
         __atomic_fetch_sub(&g_shadow_ext_count, 1U, __ATOMIC_RELEASE);
      }

      const uint64_t gart_iova = mem->promoted_gart_iova;
      const uint64_t old_vram_pa = mem->phys_or_iova;
      nvkmd_nvgpu_va_cache_evict_phys(nvdev, old_vram_pa, size_B, false);
      if (nvgpu_vk_va_bind_mode(nvdev->nvgpu, mem->base.va->addr, gart_iova, size_B,
                                true, mem->gart_cache_mode, mem->pte_kind, true) != 0) {
         fprintf(stderr, "[nvk-promote] demote va_bind_mode failed va=0x%" PRIx64 "\n",
                 mem->base.va->addr);
         nvkmd_mem_unref(&mem->base);
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         break;
      }
      nvgpu_vk_tlb_invalidate(nvdev->nvgpu);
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
      gart_diag_track_add(mem);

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
      if (mem->is_quiet_promoted) {
         g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, size_B);
         mem->is_quiet_promoted = false;
      }
      mem->use_active_cooldown = false;
      g_vb_demote_count++;
      vb_promo_refresh_active_locked();
      pthread_mutex_unlock(&g_vb_promo_lock);

      fprintf(stderr,
              "[nvk-promote] Demoted high-churn ring slab va=0x%" PRIx64
              " (%.1f MiB, %u dirty_submits, %u faults, %.1f MiB uploaded) -> GART_RO\n",
              mem->base.va->addr, size_B / (1024.0 * 1024.0), subs, flts, up_mb);

      nvkmd_mem_unref(&mem->base);
   }

   /* Phase B: Promote hot GART VB/IB buffers in place to GDDR7 VRAM_SHADOW. */
   for (; result == VK_SUCCESS;) {
      struct nvkmd_nvgpu_mem *mem = NULL;
      uint64_t size_B = 0;
      uint32_t bind_hits = 0;
      void *client_map = NULL;
      void *probe_map = NULL;
      bool is_quiet = false;
      bool is_active_ring = false;
      bool reserved = false;
      int promo_slot = -1;

      pthread_mutex_lock(&g_vb_promo_lock);
      for (uint32_t i = 0; i < NVK_VB_PROMO_MAX_CANDS; i++) {
         struct vb_promo_cand *c = &g_vb_promo_cands[i];
         if (__atomic_load_n(&c->state, __ATOMIC_ACQUIRE) != 2U)
            continue;
         struct nvkmd_nvgpu_mem *cand = c->mem;
         if (!cand || cand->base.dev != dev)
            continue;
         probe_map = c->probe_map;
         if (__atomic_exchange_n(&c->bda_probe_ready, 0U, __ATOMIC_ACQ_REL) != 0U &&
             __atomic_load_n(&g_bda_probe_candidates, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_bda_probe_candidates, 1U, __ATOMIC_RELEASE);
         is_quiet = (c->is_quiet_promo != 0U);
         is_active_ring = (c->is_active_ring_promo != 0U);
         size_B = c->size_B;
         bind_hits = is_quiet ? c->bda_hits : c->hits;
         if (__atomic_load_n(&g_vb_promo_pending, __ATOMIC_RELAXED) > 0U)
            __atomic_fetch_sub(&g_vb_promo_pending, 1U, __ATOMIC_RELEASE);
         if (nvkmd_mem_try_ref(&cand->base)) {
            const bool quiet_ok = !is_quiet ||
                                  (g_vb_quiet_promo_bytes + size_B <= s_vb_promo_quiet_budget_B);
            const bool shm_mode = (s_shadow_export_shm != 0);
            const bool map_ok = shm_mode
                                   ? (nvdev->ext_promo_attach_fn != NULL && size_B <= (256ULL << 20))
                                   : (cand->gart_client_map != NULL && cand->gart_client_map_count == 1U);
            if (cand->is_gart && !cand->is_bar1 && !cand->is_vram_shadow &&
                map_ok && cand->base.va != NULL && cand->gart_cpu_ptr != NULL &&
                g_vb_promo_bytes + size_B <= s_vb_promo_budget_B && quiet_ok) {
               g_vb_promo_bytes += size_B;
               if (is_quiet)
                  g_vb_quiet_promo_bytes += size_B;
               if (probe_map)
                  (void)mprotect(probe_map, (size_t)size_B, PROT_READ | PROT_WRITE);
               c->mem = cand;
               c->probe_map = probe_map;
               c->size_B = size_B;
               __atomic_store_n(&c->state, 4U, __ATOMIC_RELEASE);
               promo_slot = (int)i;
               client_map = shm_mode ? NULL : cand->gart_client_map;
               mem = cand;
               reserved = true;
               vb_promo_refresh_active_locked();
               break;
            }
            if (probe_map)
               (void)mprotect(probe_map, (size_t)size_B, PROT_READ | PROT_WRITE);
            probe_map = NULL;
            nvkmd_mem_unref(&cand->base);
         } else if (probe_map) {
            (void)mprotect(probe_map, (size_t)size_B, PROT_READ | PROT_WRITE);
            probe_map = NULL;
         }
         c->mem = NULL;
         c->probe_map = NULL;
         c->va_start = 0ULL;
         c->va_end = 0ULL;
         c->size_B = 0ULL;
         c->promo_sample_hash = 0ULL;
         c->is_quiet_promo = 0U;
         c->is_active_ring_promo = 0U;
         __atomic_store_n(&c->state, 0U, __ATOMIC_RELEASE);
         vb_promo_refresh_active_locked();
      }
      pthread_mutex_unlock(&g_vb_promo_lock);

      if (!mem)
         break;

      if (s_shadow_export_shm == 0 && !shadow_exc_ensure_started()) {
         vb_promo_release_slot(promo_slot);
         if (reserved) {
            pthread_mutex_lock(&g_vb_promo_lock);
            g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
            if (is_quiet)
               g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, size_B);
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
            vb_promo_release_slot(promo_slot);
            pthread_mutex_lock(&g_vb_promo_lock);
            g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
            if (is_quiet)
               g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, size_B);
            vb_promo_refresh_active_locked();
            pthread_mutex_unlock(&g_vb_promo_lock);
            nvkmd_mem_unref(&mem->base);
            continue;
         }
      }

      uint64_t vram_pa = 0;
      const uint64_t align_B = MAX2(mem->base.bind_align_B, 2ULL << 20);
      if (nvgpu_vk_alloc_vram(nvdev->nvgpu, size_B, align_B, &vram_pa) != 0) {
         vb_promo_release_slot(promo_slot);
         pthread_mutex_lock(&g_vb_promo_lock);
         g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
         if (is_quiet)
            g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, size_B);
         vb_promo_refresh_active_locked();
         pthread_mutex_unlock(&g_vb_promo_lock);
         nvkmd_mem_unref(&mem->base);
         continue;
      }

      const uint32_t nchunks =
         (uint32_t)((size_B + s_shadow_chunk_B - 1) >> s_shadow_chunk_shift);
      const uint32_t nwords = (nchunks + 63u) >> 6;
      const bool want_hot = (s_vram_shadow_cooldown > 0u || is_active_ring);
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
         vb_promo_release_slot(promo_slot);
         pthread_mutex_lock(&g_vb_promo_lock);
         g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
         if (is_quiet)
            g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, size_B);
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
            vb_promo_release_slot(promo_slot);
            pthread_mutex_lock(&g_vb_promo_lock);
            g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
            if (is_quiet)
               g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, size_B);
            vb_promo_refresh_active_locked();
            pthread_mutex_unlock(&g_vb_promo_lock);
            nvkmd_mem_unref(&mem->base);
            break;
         }
         queue_synced = true;
      }

      struct nvk_shadow_ext_meta *ext_meta = NULL;
      uint32_t tbl_slot = UINT32_MAX;
      if (s_shadow_export_shm != 0) {
         if (nvdev->ext_promo_attach_fn != NULL) {
            mem->is_quiet_promoted = is_quiet;
            ext_meta = nvdev->ext_promo_attach_fn(dev, mem, nchunks, nwords, &tbl_slot);
         }
         if (!ext_meta) {
            mem->is_quiet_promoted = false;
            if (ref_ptr)
               munmap(ref_ptr, (size_t)size_B);
            free(hot_idle);
            free(hot_bits);
            free(synced_bits);
            free(bits);
            nvgpu_vk_free_vram(nvdev->nvgpu, vram_pa, size_B);
            vb_promo_release_slot(promo_slot);
            pthread_mutex_lock(&g_vb_promo_lock);
            g_vb_promo_bytes -= MIN2(g_vb_promo_bytes, size_B);
            if (is_quiet)
               g_vb_quiet_promo_bytes -= MIN2(g_vb_quiet_promo_bytes, size_B);
            vb_promo_refresh_active_locked();
            pthread_mutex_unlock(&g_vb_promo_lock);
            nvkmd_mem_unref(&mem->base);
            continue;
         }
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
      mem->promo_uploaded_bytes = 0ULL;
      mem->promo_demote_queued = false;
      mem->is_quiet_promoted = is_quiet;
      mem->use_active_cooldown = is_active_ring;
      mem->shadow_client_map = client_map;
      if (ext_meta) {
         mem->shadow_ext_meta_ptr = ext_meta;
         mem->promo_tbl_slot = tbl_slot;
         mem->shadow_ext_from_promo_tbl = true;
         __atomic_fetch_add(&g_shadow_ext_count, 1U, __ATOMIC_RELEASE);
      }

      pthread_rwlock_wrlock(&g_shadow_rwlock);
      pthread_mutex_lock(&mem->shadow_lock);
      list_addtail(&mem->shadow_link, &g_shadow_list);
      g_shadow_alloc_count++;
      g_shadow_alloc_bytes += size_B;
      mem->is_vram_shadow = true;
      if (client_map)
         mprotect(client_map, (size_t)size_B, PROT_READ);
      if (ref_ptr)
         memcpy(ref_ptr, mem->gart_cpu_ptr, (size_t)size_B);
      pthread_mutex_unlock(&mem->shadow_lock);
      pthread_rwlock_unlock(&g_shadow_rwlock);

      vb_promo_release_slot(promo_slot);
      promo_slot = -1;

      const uint8_t *src_ptr = ref_ptr ? (const uint8_t *)ref_ptr : (const uint8_t *)mem->gart_cpu_ptr;

      nvkmd_nvgpu_va_cache_evict_phys(nvdev, mem->promoted_gart_iova, size_B, true);
      if (nvgpu_vk_va_bind_mode(nvdev->nvgpu, mem->base.va->addr, vram_pa, size_B,
                                false, NVGPU_VK_GART_UNCACHED, mem->pte_kind, true) != 0) {
         fprintf(stderr, "[nvk-promote] va_bind_mode failed va=0x%" PRIx64 " (%.1f MiB)\n",
                 mem->base.va->addr, size_B / (1024.0 * 1024.0));
         nvkmd_mem_unref(&mem->base);
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         break;
      }
      nvgpu_vk_tlb_invalidate(nvdev->nvgpu);
      nvgpu_vk_flush_binds(nvdev->nvgpu);
      mem->phys_or_iova = vram_pa;
      mem->is_gart = false;
      gart_diag_track_del(mem);
      if (prof_submit_on()) {
         __atomic_fetch_sub(&g_prof_gart_large_B, (int64_t)size_B, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_prof_gart_promoted_B, (int64_t)size_B, __ATOMIC_RELAXED);
      }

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

      pthread_mutex_lock(&g_vb_promo_lock);
      if (is_quiet) {
         g_vb_promo_bda_count++;
         if (g_vb_quiet_promo_bytes > g_vb_promo_bda_peak_B)
            g_vb_promo_bda_peak_B = g_vb_quiet_promo_bytes;
      } else {
         g_vb_promo_geom_count++;
         uint64_t geom_now = (g_vb_promo_bytes > g_vb_quiet_promo_bytes)
                                ? (g_vb_promo_bytes - g_vb_quiet_promo_bytes) : 0ULL;
         if (geom_now > g_vb_promo_geom_peak_B)
            g_vb_promo_geom_peak_B = geom_now;
      }
      pthread_mutex_unlock(&g_vb_promo_lock);

      fprintf(stderr,
              "[nvk-promote] Promoted %s GART buffer va=0x%" PRIx64
              " (%.1f MiB, %u %s%s) -> GDDR7 VRAM\n",
              is_active_ring ? "active ring" : (is_quiet ? "bda/quiet" : "hot geom"),
              mem->base.va->addr, size_B / (1024.0 * 1024.0), bind_hits,
              is_quiet ? "bda_hits" : "binds",
              ext_meta ? ", shm" : "");

      nvkmd_mem_unref(&mem->base);
      if (result != VK_SUCCESS)
         break;
   }

   pthread_mutex_unlock(&g_shadow_sync_lock);
   return result;
}

void
nvkmd_nvgpu_set_ext_promo_callbacks(struct nvkmd_dev *dev,
                                    nvkmd_nvgpu_ext_promo_attach_fn attach_fn,
                                    nvkmd_nvgpu_ext_promo_detach_fn detach_fn)
{
   if (!dev)
      return;
   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev);
   nvdev->ext_promo_attach_fn = attach_fn;
   nvdev->ext_promo_detach_fn = detach_fn;
}

void
nvkmd_nvgpu_prof_shadow_take(struct nvkmd_shadow_prof_stats *out)
{
   out->diff_ns = __atomic_exchange_n(&g_prof_diff_ns, 0, __ATOMIC_RELAXED);
   out->memcpy1_ns = __atomic_exchange_n(&g_prof_memcpy1_ns, 0, __ATOMIC_RELAXED);
   out->upload_fn_ns = __atomic_exchange_n(&g_prof_upload_fn_ns, 0, __ATOMIC_RELAXED);
   out->sync_fn_ns = __atomic_exchange_n(&g_prof_sync_fn_ns, 0, __ATOMIC_RELAXED);
   out->mprotect_ns = __atomic_exchange_n(&g_prof_mprotect_ns, 0, __ATOMIC_RELAXED);
   out->spans = __atomic_exchange_n(&g_prof_spans, 0, __ATOMIC_RELAXED);
   out->bytes = __atomic_exchange_n(&g_prof_bytes, 0, __ATOMIC_RELAXED);
   out->mprotect_calls = __atomic_exchange_n(&g_prof_mprotect_calls, 0, __ATOMIC_RELAXED);
   out->diff_chunks = __atomic_exchange_n(&g_prof_diff_chunks, 0, __ATOMIC_RELAXED);
   out->par_calls = __atomic_exchange_n(&g_prof_par_calls, 0, __ATOMIC_RELAXED);
   const uint64_t flt = __atomic_load_n(&g_shadow_fault_count, __ATOMIC_RELAXED);
   out->faults = flt - g_prof_last_faults;
   g_prof_last_faults = flt;
   out->gart_local_map_B = (uint64_t)MAX2(__atomic_load_n(&g_prof_gart_local_map_B, __ATOMIC_RELAXED), 0);
   out->gart_small_B = (uint64_t)MAX2(__atomic_load_n(&g_prof_gart_small_B, __ATOMIC_RELAXED), 0);
   out->gart_large_B = (uint64_t)MAX2(__atomic_load_n(&g_prof_gart_large_B, __ATOMIC_RELAXED), 0);
   out->gart_promoted_B = (uint64_t)MAX2(__atomic_load_n(&g_prof_gart_promoted_B, __ATOMIC_RELAXED), 0);
   out->gart_shared_B = (uint64_t)MAX2(__atomic_load_n(&g_prof_gart_shared_B, __ATOMIC_RELAXED), 0);
}

void
nvkmd_nvgpu_diag_dump_shadow_summary(void)
{
   if (s_vram_shadow_log <= 0 && !getenv("NVGPU_DIAG_METRO"))
      return;
   const uint64_t bytes = __atomic_load_n(&g_shadow_bytes_uploaded, __ATOMIC_RELAXED);
   const uint64_t syncs = __atomic_load_n(&g_shadow_sync_calls, __ATOMIC_RELAXED);
   const uint64_t faults = __atomic_load_n(&g_shadow_fault_count, __ATOMIC_RELAXED);
   const uint64_t allocs = __atomic_load_n(&g_shadow_alloc_count, __ATOMIC_RELAXED);
   fprintf(stderr,
           "[nvk-shadow-summary] allocs=%" PRIu64 " syncs=%" PRIu64
           " uploaded=%.2f MiB faults=%" PRIu64
           " promo_geom=%u(peak %.1f MiB) promo_bda=%u(peak %.1f MiB) demotes=%u\n",
           allocs, syncs, bytes / (1024.0 * 1024.0), faults,
           g_vb_promo_geom_count, g_vb_promo_geom_peak_B / (1024.0 * 1024.0),
           g_vb_promo_bda_count, g_vb_promo_bda_peak_B / (1024.0 * 1024.0),
           g_vb_demote_count);
   struct {
      uint64_t va;
      uint64_t up;
      uint32_t sub;
      uint32_t flt;
   } stop[4] = {0};
   pthread_rwlock_rdlock(&g_shadow_rwlock);
   list_for_each_entry(struct nvkmd_nvgpu_mem, m, &g_shadow_list, shadow_link) {
      if (m->promoted_gart_iova == 0ULL || m->promo_uploaded_bytes == 0ULL || !m->base.va)
         continue;
      const uint64_t up = m->promo_uploaded_bytes;
      for (int k = 0; k < 4; k++) {
         if (up > stop[k].up) {
            for (int j = 3; j > k; j--)
               stop[j] = stop[j - 1];
            stop[k].va = m->base.va->addr;
            stop[k].up = up;
            stop[k].sub = m->promo_dirty_submits;
            stop[k].flt = m->promo_fault_count;
            break;
         }
      }
   }
   pthread_rwlock_unlock(&g_shadow_rwlock);
   if (stop[0].up > 0ULL) {
      fprintf(stderr, "[nvk-shadow-top]");
      for (int k = 0; k < 4 && stop[k].up > 0ULL; k++) {
         fprintf(stderr, "%s va=0x%" PRIx64 " up=%.1fM sub=%u flt=%u",
                 k == 0 ? "" : " |", stop[k].va,
                 stop[k].up / (1024.0 * 1024.0), stop[k].sub, stop[k].flt);
      }
      fprintf(stderr, "\n");
   }
   struct {
      uint64_t va;
      uint64_t sz;
      uint32_t hits;
      uint32_t bda;
      uint8_t fails;
   } top[8] = {0};
   uint32_t unpromo_cnt = 0;
   uint64_t unpromo_bytes = 0;
   pthread_mutex_lock(&g_vb_promo_lock);
   const uint32_t hw = g_vb_promo_high_water;
   for (uint32_t i = 0; i < hw; i++) {
      const struct vb_promo_cand *c = &g_vb_promo_cands[i];
      if (!c->mem || c->state == 0U)
         continue;
      unpromo_cnt++;
      unpromo_bytes += c->size_B;
      uint64_t score = (uint64_t)c->bda_hits + (uint64_t)c->hits * 64ULL;
      for (int k = 0; k < 8; k++) {
         uint64_t cur = (uint64_t)top[k].bda + (uint64_t)top[k].hits * 64ULL;
         if (top[k].sz == 0 || score > cur || (score == cur && c->size_B > top[k].sz)) {
            for (int m = 7; m > k; m--)
               top[m] = top[m - 1];
            top[k].va = c->va_start;
            top[k].sz = c->size_B;
            top[k].hits = c->hits;
            top[k].bda = c->bda_hits;
            top[k].fails = c->probe_fails;
            break;
         }
      }
   }
   pthread_mutex_unlock(&g_vb_promo_lock);
   if (unpromo_cnt > 0) {
      fprintf(stderr, "[nvk-unpromoted] count=%u total=%.1f MiB",
              unpromo_cnt, unpromo_bytes / (1024.0 * 1024.0));
      for (int k = 0; k < 8 && top[k].sz > 0; k++) {
         fprintf(stderr, " | va=0x%" PRIx64 " sz=%.1fM h=%u b=%u f=%u",
                 top[k].va, top[k].sz / (1024.0 * 1024.0),
                 top[k].hits, top[k].bda, (unsigned)top[k].fails);
      }
      fprintf(stderr, "\n");
   }
   nvkmd_nvgpu_va_cache_dump_stats();
   {
      uint64_t b_coh = 0, b_ro = 0, b_rw = 0;
      uint64_t b_local = 0, b_shared = 0, b_allow_sh = 0, b_small = 0, b_large = 0;
      uint32_t c_coh = 0, c_ro = 0, c_rw = 0, c_tot = 0;
      uint64_t coh_devmem_map = 0, coh_devmem_unmap = 0, coh_cmdpool = 0, coh_qpool = 0, coh_dev = 0, coh_other = 0;
      uint32_t n_devmem_map = 0, n_devmem_unmap = 0, n_cmdpool = 0, n_qpool = 0, n_dev = 0, n_other = 0;
      struct {
         uint64_t va;
         uint64_t sz;
         uint32_t flags;
         uint8_t mode;
         uint8_t mapped;
         uint8_t obj;
      } gtop[8] = {0};
      pthread_rwlock_rdlock(&g_gart_diag_lock);
      list_for_each_entry(struct nvkmd_nvgpu_mem, gm, &g_gart_diag_list, gart_diag_link) {
         const uint64_t sz = gm->base.size_B;
         c_tot++;
         if (gm->gart_cache_mode == NVGPU_VK_GART_CACHED_RO) { b_ro += sz; c_ro++; }
         else if (gm->gart_cache_mode == NVGPU_VK_GART_CACHED_RW) { b_rw += sz; c_rw++; }
         else {
            b_coh += sz; c_coh++;
            switch (gm->alloc_obj_type) {
            case VK_OBJECT_TYPE_DEVICE_MEMORY:
               if (gm->gart_client_map_count > 0) { coh_devmem_map += sz; n_devmem_map++; }
               else { coh_devmem_unmap += sz; n_devmem_unmap++; }
               break;
            case VK_OBJECT_TYPE_COMMAND_POOL: coh_cmdpool += sz; n_cmdpool++; break;
            case VK_OBJECT_TYPE_QUERY_POOL:   coh_qpool += sz; n_qpool++; break;
            case VK_OBJECT_TYPE_DEVICE:       coh_dev += sz; n_dev++; break;
            default:                          coh_other += sz; n_other++; break;
            }
         }
         if (gm->base.flags & NVKMD_MEM_SHARED) b_shared += sz;
         else if (gm->base.flags & NVKMD_MEM_LOCAL) b_local += sz;
         if (gm->base.flags & NVKMD_MEM_ALLOW_VRAM_SHADOW) b_allow_sh += sz;
         if (sz < (512ULL << 10)) b_small += sz;
         else b_large += sz;
         for (int k = 0; k < 8; k++) {
            if (sz > gtop[k].sz) {
               for (int j = 7; j > k; j--) gtop[j] = gtop[j - 1];
               gtop[k].va = gm->base.va ? gm->base.va->addr : 0ULL;
               gtop[k].sz = sz;
               gtop[k].flags = gm->base.flags;
               gtop[k].mode = gm->gart_cache_mode;
               gtop[k].mapped = gm->gart_client_map_count > 0 ? 1 : 0;
               gtop[k].obj = gm->alloc_obj_type;
               break;
            }
         }
      }
      pthread_rwlock_unlock(&g_gart_diag_lock);
      if (c_tot > 0) {
         fprintf(stderr,
                 "[nvk-gart-diag] live=%u total=%.1fM (coh=%u:%.1fM ro=%u:%.1fM rw=%u:%.1fM | "
                 "local=%.1fM shared=%.1fM allow_sh=%.1fM small<512K=%.1fM large=%.1fM)\n",
                 c_tot, (b_coh + b_ro + b_rw) / (1024.0 * 1024.0),
                 c_coh, b_coh / (1024.0 * 1024.0),
                 c_ro, b_ro / (1024.0 * 1024.0),
                 c_rw, b_rw / (1024.0 * 1024.0),
                 b_local / (1024.0 * 1024.0), b_shared / (1024.0 * 1024.0),
                 b_allow_sh / (1024.0 * 1024.0), b_small / (1024.0 * 1024.0),
                 b_large / (1024.0 * 1024.0));
         fprintf(stderr,
                 "[nvk-gart-coh-by-caller] devmem_map=%u:%.1fM devmem_unmap=%u:%.1fM "
                 "cmdpool=%u:%.1fM querypool=%u:%.1fM device=%u:%.1fM other=%u:%.1fM\n",
                 n_devmem_map, coh_devmem_map / (1024.0 * 1024.0),
                 n_devmem_unmap, coh_devmem_unmap / (1024.0 * 1024.0),
                 n_cmdpool, coh_cmdpool / (1024.0 * 1024.0),
                 n_qpool, coh_qpool / (1024.0 * 1024.0),
                 n_dev, coh_dev / (1024.0 * 1024.0),
                 n_other, coh_other / (1024.0 * 1024.0));
         fprintf(stderr, "[nvk-gart-top]");
         for (int k = 0; k < 8 && gtop[k].sz > 0; k++) {
            const char *ms = gtop[k].mode == NVGPU_VK_GART_CACHED_RO ? "RO"
                           : (gtop[k].mode == NVGPU_VK_GART_CACHED_RW ? "RW" : "COH");
            fprintf(stderr, "%s va=0x%" PRIx64 " sz=%.1fM %s fl=0x%x map=%u obj=%u",
                    k == 0 ? "" : " |", gtop[k].va,
                    gtop[k].sz / (1024.0 * 1024.0), ms, gtop[k].flags,
                    (unsigned)gtop[k].mapped, (unsigned)gtop[k].obj);
         }
         fprintf(stderr, "\n");
      }
      const uint64_t now_ns = (uint64_t)os_time_get_nano();
      const uint64_t prev_ns = __atomic_exchange_n(&g_diag_last_dump_ns, now_ns, __ATOMIC_RELAXED);
      const uint64_t cmd_up = __atomic_exchange_n(&g_diag_cmd_up_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t push_up = __atomic_exchange_n(&g_diag_push_up_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t desc_up = __atomic_exchange_n(&g_diag_desc_up_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t push_pb = __atomic_exchange_n(&g_diag_push_pb_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t cmd_bar1 = __atomic_exchange_n(&g_diag_cmd_bar1_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t cb_in  = __atomic_exchange_n(&g_diag_copy_buf_in_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t cb_out = __atomic_exchange_n(&g_diag_copy_buf_out_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t ci_in  = __atomic_exchange_n(&g_diag_copy_img_in_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t ci_out = __atomic_exchange_n(&g_diag_copy_img_out_B, 0ULL, __ATOMIC_RELAXED);
      const uint64_t d_sh   = bytes - __atomic_exchange_n(&g_diag_last_shadow_up_B, bytes, __ATOMIC_RELAXED);
      if (prev_ns > 0 && now_ns > prev_ns) {
         const double dt = (double)(now_ns - prev_ns) / 1e9;
         const double s_mb = 1.0 / (1024.0 * 1024.0 * dt);
         fprintf(stderr,
                 "[nvk-usb4-dma] dt=%.1fs | H2G: shadow=%.1f cmd_up=%.1f push_up=%.1f desc_up=%.1f push_pb=%.1f cmd_bar1=%.1f copy_buf=%.1f copy_img=%.1f MB/s | "
                 "G2H: copy_buf=%.1f copy_img=%.1f MB/s\n",
                 dt, d_sh * s_mb, cmd_up * s_mb, push_up * s_mb, desc_up * s_mb, push_pb * s_mb, cmd_bar1 * s_mb, cb_in * s_mb, ci_in * s_mb,
                 cb_out * s_mb, ci_out * s_mb);
      }
   }
}
#else
void nvkmd_nvgpu_record_vb_va(uint64_t va) { (void)va; }
void nvkmd_nvgpu_record_geom_va(uint64_t va, uint32_t weight) { (void)va; (void)weight; }
void nvkmd_nvgpu_record_bda_va(uint64_t va, uint32_t weight) { (void)va; (void)weight; }
void nvkmd_nvgpu_note_queue_submit(struct nvkmd_dev *dev) { (void)dev; }
bool nvkmd_nvgpu_has_pending_vram_promotions(void) { return false; }
void nvkmd_nvgpu_diag_dump_shadow_summary(void) {}
void nvkmd_nvgpu_diag_record_cmd_up(uint64_t bytes) { (void)bytes; }
void nvkmd_nvgpu_diag_record_push_up(uint64_t bytes) { (void)bytes; }
void nvkmd_nvgpu_diag_record_desc_up(uint64_t bytes) { (void)bytes; }
void nvkmd_nvgpu_diag_record_push_pb(uint64_t bytes) { (void)bytes; }
void nvkmd_nvgpu_diag_record_cmd_bar1(uint64_t bytes) { (void)bytes; }
void nvkmd_nvgpu_bar1_wc_write(void *dst_wc, const void *src_wb, size_t len) { memcpy(dst_wc, src_wb, len); }
bool nvkmd_nvgpu_bar1_has_headroom(struct nvkmd_dev *dev, uint64_t size_B) { (void)dev; (void)size_B; return false; }
void nvkmd_nvgpu_diag_record_copy(uint64_t src_va, uint64_t dst_va,
                                  uint64_t bytes, bool is_image)
{
   (void)src_va; (void)dst_va; (void)bytes; (void)is_image;
}
void nvkmd_nvgpu_set_ext_promo_callbacks(struct nvkmd_dev *dev,
                                    nvkmd_nvgpu_ext_promo_attach_fn attach_fn,
                                    nvkmd_nvgpu_ext_promo_detach_fn detach_fn)
{
   (void)dev; (void)attach_fn; (void)detach_fn;
}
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
