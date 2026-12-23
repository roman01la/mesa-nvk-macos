/*
 * BAR1 Device-GRE Unaligned Access & DC ZVA Emulator (macOS x86_64 Rosetta 2 + arm64)
 *
 * XNU's arm64 pmap maps all non-DRAM physical addresses (including PCIe MMIO BAR1)
 * requested with kIOMapWriteCombineCache (VM_WIMG_WCOMB) as ARM64 Device-GRE
 * (CACHE_ATTRINDX_POSTED_COMBINED_REORDERED). Device-GRE gives full hardware
 * write-combining for naturally aligned stores, but faults on unaligned multi-byte
 * / SIMD accesses (e.g. memcpy tail movdqu / stp q) and on ARM64 DC ZVA (bzero).
 *
 * Keeping the fault handler strictly scoped to registered live BAR1 virtual ranges,
 * naturally aligned writes stay at 100% zero-copy hardware WC speed while unaligned
 * accesses complete safely using peeled volatile uint8_t / uint64_t transfers.
 */

#ifndef NVGPU_BAR1_ALIGN_EMU_H
#define NVGPU_BAR1_ALIGN_EMU_H

#include <mach/mach.h>
#include <mach/thread_status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) && __has_include(<ptrauth.h>)
#include <ptrauth.h>
#endif

static uint64_t g_bar1_emu_count = 0;
static uint64_t g_bar1_emu_read_count = 0;
static uint64_t g_bar1_emu_write_count = 0;
static uint64_t g_bar1_emu_bytes = 0;
static uint64_t g_bar1_emu_last_pc = 0;
static uint64_t g_bar1_emu_last_faddr = 0;
static uint64_t g_bar1_emu_prev_log_count = 0;
static uint64_t g_bar1_emu_last_log_ns = 0;

static inline uint64_t bar1_emu_get_count(void) {
   return __atomic_load_n(&g_bar1_emu_count, __ATOMIC_RELAXED);
}

static inline void bar1_emu_maybe_log_periodic(const char *tag) {
   struct timespec tp;
   if (clock_gettime(CLOCK_MONOTONIC_RAW, &tp) != 0) return;
   uint64_t now_ns = (uint64_t)tp.tv_sec * 1000000000ULL + (uint64_t)tp.tv_nsec;
   uint64_t last_ns = __atomic_load_n(&g_bar1_emu_last_log_ns, __ATOMIC_RELAXED);
   if (last_ns == 0ULL) {
      __atomic_compare_exchange_n(&g_bar1_emu_last_log_ns, &last_ns, now_ns, false,
                                  __ATOMIC_RELAXED, __ATOMIC_RELAXED);
      return;
   }
   uint64_t dt_ns = now_ns - last_ns;
   if (dt_ns < 1000000000ULL) return;
   if (!__atomic_compare_exchange_n(&g_bar1_emu_last_log_ns, &last_ns, now_ns, false,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      return;
   uint64_t cur_cnt = __atomic_load_n(&g_bar1_emu_count, __ATOMIC_RELAXED);
   uint64_t prev_cnt = __atomic_exchange_n(&g_bar1_emu_prev_log_count, cur_cnt, __ATOMIC_RELAXED);
   if (cur_cnt <= prev_cnt) return;
   uint64_t rd = __atomic_load_n(&g_bar1_emu_read_count, __ATOMIC_RELAXED);
   uint64_t wr = __atomic_load_n(&g_bar1_emu_write_count, __ATOMIC_RELAXED);
   uint64_t bytes = __atomic_load_n(&g_bar1_emu_bytes, __ATOMIC_RELAXED);
   uint64_t lpc = __atomic_load_n(&g_bar1_emu_last_pc, __ATOMIC_RELAXED);
   uint64_t laddr = __atomic_load_n(&g_bar1_emu_last_faddr, __ATOMIC_RELAXED);
   fprintf(stderr,
           "[bar1-emu-stat:%s] dt=%.2fs faults=%llu (total=%llu rd=%llu wr=%llu bytes=%.2fMB) last_pc=0x%llx last_addr=0x%llx\n",
           tag, (double)dt_ns / 1e9,
           (unsigned long long)(cur_cnt - prev_cnt),
           (unsigned long long)cur_cnt,
           (unsigned long long)rd,
           (unsigned long long)wr,
           (double)bytes / (1024.0 * 1024.0),
           (unsigned long long)lpc,
           (unsigned long long)laddr);
}

/* ============================================================================
 * Naturally aligned volatile Device-GRE access primitives (noinline so Clang
 * never turns them into movdqu / stp q / DC ZVA).
 * ============================================================================ */
__attribute__((noinline))
static void bar1_emu_safe_write(uintptr_t dst, const void *src, size_t len) {
   __atomic_fetch_add(&g_bar1_emu_write_count, 1ULL, __ATOMIC_RELAXED);
   __atomic_fetch_add(&g_bar1_emu_bytes, (uint64_t)len, __ATOMIC_RELAXED);
   const uint8_t *s = (const uint8_t *)src;
   while (len > 0 && (dst & 7U) != 0) {
      *(volatile uint8_t *)dst = *s++;
      dst++;
      len--;
   }
   while (len >= 8U) {
      uint64_t v;
      memcpy(&v, s, 8);
      *(volatile uint64_t *)dst = v;
      dst += 8;
      s += 8;
      len -= 8;
   }
   while (len > 0) {
      *(volatile uint8_t *)dst = *s++;
      dst++;
      len--;
   }
}

__attribute__((noinline))
static void bar1_emu_safe_read(void *dst, uintptr_t src, size_t len) {
   __atomic_fetch_add(&g_bar1_emu_read_count, 1ULL, __ATOMIC_RELAXED);
   __atomic_fetch_add(&g_bar1_emu_bytes, (uint64_t)len, __ATOMIC_RELAXED);
   uint8_t *d = (uint8_t *)dst;
   while (len > 0 && (src & 7U) != 0) {
      *d++ = *(volatile const uint8_t *)src;
      src++;
      len--;
   }
   while (len >= 8U) {
      uint64_t v = *(volatile const uint64_t *)src;
      memcpy(d, &v, 8);
      src += 8;
      d += 8;
      len -= 8;
   }
   while (len > 0) {
      *d++ = *(volatile const uint8_t *)src;
      src++;
      len--;
   }
}

__attribute__((noinline))
static void bar1_emu_safe_fill(uintptr_t dst, uint64_t elem, size_t elem_bytes, size_t count) {
   if (count == 0 || elem_bytes == 0) return;
   size_t total = count * elem_bytes;
   __atomic_fetch_add(&g_bar1_emu_write_count, 1ULL, __ATOMIC_RELAXED);
   __atomic_fetch_add(&g_bar1_emu_bytes, (uint64_t)total, __ATOMIC_RELAXED);
   uint64_t pat = 0;
   if (elem_bytes == 1) {
      pat = (elem & 0xFFULL) * 0x0101010101010101ULL;
   } else if (elem_bytes == 2) {
      pat = (elem & 0xFFFFULL) * 0x0001000100010001ULL;
   } else if (elem_bytes == 4) {
      uint64_t v = elem & 0xFFFFFFFFULL;
      pat = v | (v << 32);
   } else {
      pat = elem;
   }
   uint8_t pbytes[8];
   memcpy(pbytes, &pat, 8);
   size_t phase = 0;
   while (total > 0 && (dst & 7U) != 0) {
      *(volatile uint8_t *)dst = pbytes[phase & 7U];
      dst++;
      phase++;
      total--;
   }
   if (total >= 8U) {
      uint64_t rpat;
      uint8_t rbytes[8];
      for (size_t i = 0; i < 8; i++)
         rbytes[i] = pbytes[(phase + i) & 7U];
      memcpy(&rpat, rbytes, 8);
      while (total >= 8U) {
         *(volatile uint64_t *)dst = rpat;
         dst += 8;
         total -= 8;
      }
   }
   while (total > 0) {
      *(volatile uint8_t *)dst = pbytes[phase & 7U];
      dst++;
      phase++;
      total--;
   }
}

static inline bool bar1_emu_range_ok(uintptr_t ea, size_t len, uintptr_t faddr,
                                     uintptr_t map_base, uintptr_t map_end) {
   if (ea < map_base || ea > map_end || len > (map_end - ea))
      return false;
   return (faddr >= ea && faddr < ea + len);
}

#if defined(__x86_64__)
/* ============================================================================
 * x86_64 (Rosetta 2) Device-GRE Unaligned Instruction Emulator
 * ============================================================================ */
static bool bar1_x86_decode_modrm(const uint8_t *ip, size_t pos, size_t max_len,
                                  uint64_t *const gpr[16], uint64_t rip,
                                  bool rex_r, bool rex_x, bool rex_b,
                                  bool addr32, size_t imm_bytes,
                                  uint32_t *out_reg, uint32_t *out_mod,
                                  uintptr_t *out_ea, size_t *out_len) {
   if (pos >= max_len) return false;
   uint8_t modrm = ip[pos++];
   uint8_t mod = (modrm >> 6) & 3U;
   uint8_t reg = ((modrm >> 3) & 7U) | (rex_r ? 8U : 0U);
   uint8_t rm_low = modrm & 7U;
   uint8_t rm = rm_low | (rex_b ? 8U : 0U);

   *out_reg = reg;
   *out_mod = mod;
   if (mod == 3U) return false; /* register-to-register cannot fault on BAR1 */

   uint64_t ea = 0;
   bool rip_rel = false;
   int32_t disp = 0;
   if (rm_low == 4U) {
      if (pos >= max_len) return false;
      uint8_t sib = ip[pos++];
      uint8_t scale = (sib >> 6) & 3U;
      uint8_t idx = ((sib >> 3) & 7U) | (rex_x ? 8U : 0U);
      uint8_t base_low = sib & 7U;
      uint8_t base = base_low | (rex_b ? 8U : 0U);
      if (mod == 0U && base_low == 5U) {
         if (pos + 4 > max_len) return false;
         memcpy(&disp, ip + pos, 4);
         pos += 4;
         ea = (uint64_t)(int64_t)disp;
      } else {
         ea = *gpr[base];
      }
      if (idx != 4U)
         ea += (*gpr[idx]) << scale;
   } else if (mod == 0U && rm_low == 5U) {
      if (pos + 4 > max_len) return false;
      memcpy(&disp, ip + pos, 4);
      pos += 4;
      rip_rel = true;
   } else {
      ea = *gpr[rm];
   }

   if (mod == 1U) {
      if (pos + 1 > max_len) return false;
      int8_t d8 = (int8_t)ip[pos++];
      ea += (uint64_t)(int64_t)d8;
   } else if (mod == 2U) {
      if (pos + 4 > max_len) return false;
      memcpy(&disp, ip + pos, 4);
      pos += 4;
      ea += (uint64_t)(int64_t)disp;
   }

   size_t total_len = pos + imm_bytes;
   if (total_len > 15U) return false;
   if (rip_rel)
      ea = rip + total_len + (int64_t)disp;
   if (addr32)
      ea &= 0xFFFFFFFFULL;

   *out_ea = (uintptr_t)ea;
   *out_len = total_len;
   return true;
}

static inline uint8_t *bar1_x86_gpr8_ptr(uint64_t *const gpr[16], uint32_t reg, bool has_rex) {
   if (!has_rex && reg >= 4U && reg <= 7U)
      return ((uint8_t *)gpr[reg - 4U]) + 1; /* AH, CH, DH, BH */
   return (uint8_t *)gpr[reg];
}

static bool bar1_emu_x86_xmm_rw(mach_port_t thread, uint32_t reg, bool is_avx_len,
                                bool is_vex, bool is_load, bool load_zero_hi64,
                                bool load_dup64, uintptr_t ea, size_t xlen,
                                size_t full_off_hi) {
   if (is_avx_len || is_vex) {
      x86_avx_state64_t avx;
      mach_msg_type_number_t cnt = x86_AVX_STATE64_COUNT;
      kern_return_t kr = thread_get_state(thread, x86_AVX_STATE64, (thread_state_t)&avx, &cnt);
      if (kr == KERN_SUCCESS) {
         uint8_t *xmm = (uint8_t *)(&avx.__fpu_xmm0 + reg);
         uint8_t *ymmh = (uint8_t *)(&avx.__fpu_ymmh0 + reg);
         if (is_load) {
            uint8_t tmp[32];
            memset(tmp, 0, sizeof(tmp));
            if (load_dup64) {
               bar1_emu_safe_read(tmp, ea, 8);
               memcpy(tmp + 8, tmp, 8);
               memcpy(xmm, tmp, 16);
               memset(ymmh, 0, 16);
            } else if (load_zero_hi64) {
               bar1_emu_safe_read(tmp, ea, xlen);
               memcpy(xmm, tmp, 16);
               memset(ymmh, 0, 16);
            } else if (full_off_hi > 0) {
               bar1_emu_safe_read(xmm + full_off_hi, ea, xlen);
               if (is_vex) memset(ymmh, 0, 16);
            } else if (xlen == 4U) {
               bar1_emu_safe_read(xmm, ea, 4);
               if (is_vex) memset(ymmh, 0, 16);
            } else if (xlen == 8U) {
               bar1_emu_safe_read(xmm, ea, 8);
               if (is_vex) memset(ymmh, 0, 16);
            } else if (xlen == 16U) {
               bar1_emu_safe_read(tmp, ea, 16);
               memcpy(xmm, tmp, 16);
               if (is_vex) memset(ymmh, 0, 16);
            } else { /* 32B YMM */
               bar1_emu_safe_read(tmp, ea, 32);
               memcpy(xmm, tmp, 16);
               memcpy(ymmh, tmp + 16, 16);
            }
            return thread_set_state(thread, x86_AVX_STATE64, (thread_state_t)&avx, cnt) == KERN_SUCCESS;
         } else {
            uint8_t tmp[32];
            if (xlen <= 16U) {
               memcpy(tmp, xmm + full_off_hi, xlen);
            } else {
               memcpy(tmp, xmm, 16);
               memcpy(tmp + 16, ymmh, 16);
            }
            bar1_emu_safe_write(ea, tmp, xlen);
            return true;
         }
      }
      if (is_avx_len)
         return false; /* 256-bit op requires AVX state */
   }

   x86_float_state64_t fs;
   mach_msg_type_number_t cnt = x86_FLOAT_STATE64_COUNT;
   if (thread_get_state(thread, x86_FLOAT_STATE64, (thread_state_t)&fs, &cnt) != KERN_SUCCESS)
      return false;
   uint8_t *xmm = (uint8_t *)(&fs.__fpu_xmm0 + reg);
   if (is_load) {
      uint8_t tmp[16];
      memset(tmp, 0, sizeof(tmp));
      if (load_dup64) {
         bar1_emu_safe_read(tmp, ea, 8);
         memcpy(tmp + 8, tmp, 8);
         memcpy(xmm, tmp, 16);
      } else if (load_zero_hi64) {
         bar1_emu_safe_read(tmp, ea, xlen);
         memcpy(xmm, tmp, 16);
      } else {
         bar1_emu_safe_read(xmm + full_off_hi, ea, xlen);
      }
      return thread_set_state(thread, x86_FLOAT_STATE64, (thread_state_t)&fs, cnt) == KERN_SUCCESS;
   } else {
      bar1_emu_safe_write(ea, xmm + full_off_hi, xlen);
      return true;
   }
}

static bool bar1_emu_try_x86_64(mach_port_t thread, uintptr_t faddr,
                                uintptr_t map_base, uintptr_t map_end) {
   x86_thread_state64_t ts;
   mach_msg_type_number_t cnt = x86_THREAD_STATE64_COUNT;
   if (thread_get_state(thread, x86_THREAD_STATE64, (thread_state_t)&ts, &cnt) != KERN_SUCCESS)
      return false;

   uint64_t *const gpr[16] = {
      &ts.__rax, &ts.__rcx, &ts.__rdx, &ts.__rbx,
      &ts.__rsp, &ts.__rbp, &ts.__rsi, &ts.__rdi,
      &ts.__r8,  &ts.__r9,  &ts.__r10, &ts.__r11,
      &ts.__r12, &ts.__r13, &ts.__r14, &ts.__r15
   };

   const uint64_t orig_rip = ts.__rip;
   const uint8_t *ip = (const uint8_t *)(uintptr_t)ts.__rip;
   size_t pos = 0;
   const size_t max_len = 15U;
   bool has_66 = false, has_f2 = false, has_f3 = false, addr32 = false;
   bool has_rex = false, rex_w = false, rex_r = false, rex_x = false, rex_b = false;
   bool is_vex = false, vex_l = false;
   uint8_t mm = 0;

   while (pos < max_len) {
      uint8_t b = ip[pos];
      if (b == 0x66) { has_66 = true; pos++; }
      else if (b == 0xF2) { has_f2 = true; pos++; }
      else if (b == 0xF3) { has_f3 = true; pos++; }
      else if (b == 0x67) { addr32 = true; pos++; }
      else if (b == 0x2E || b == 0x3E || b == 0x26 || b == 0x36) { pos++; }
      else if (b == 0x64 || b == 0x65 || b == 0xF0) { return false; } /* FS/GS/LOCK */
      else break;
   }
   if (pos >= max_len) return false;

   if (ip[pos] == 0xC5 && pos + 2 < max_len) {
      uint8_t b1 = ip[pos + 1];
      is_vex = true;
      rex_r = !(b1 & 0x80U);
      vex_l = (b1 & 0x04U) != 0;
      uint8_t pp = b1 & 3U;
      has_66 = (pp == 1U);
      has_f3 = (pp == 2U);
      has_f2 = (pp == 3U);
      mm = 1U;
      pos += 2;
   } else if (ip[pos] == 0xC4 && pos + 3 < max_len) {
      uint8_t b1 = ip[pos + 1];
      uint8_t b2 = ip[pos + 2];
      is_vex = true;
      rex_r = !(b1 & 0x80U);
      rex_x = !(b1 & 0x40U);
      rex_b = !(b1 & 0x20U);
      mm = b1 & 0x1FU;
      rex_w = (b2 & 0x80U) != 0;
      vex_l = (b2 & 0x04U) != 0;
      uint8_t pp = b2 & 3U;
      has_66 = (pp == 1U);
      has_f3 = (pp == 2U);
      has_f2 = (pp == 3U);
      pos += 3;
   } else {
      if (ip[pos] >= 0x40U && ip[pos] <= 0x4FU) {
         uint8_t r = ip[pos++];
         has_rex = true;
         rex_w = (r & 0x08U) != 0;
         rex_r = (r & 0x04U) != 0;
         rex_x = (r & 0x02U) != 0;
         rex_b = (r & 0x01U) != 0;
      }
      if (pos >= max_len) return false;
      if (ip[pos] == 0x0FU) {
         pos++;
         if (pos >= max_len) return false;
         if (ip[pos] == 0x38U) {
            pos++;
            mm = 2U;
         } else {
            mm = 1U;
         }
      }
   }
   if (pos >= max_len) return false;
   uint8_t op = ip[pos++];

   size_t insn_len = 0;
   uint32_t reg = 0, mod = 0;
   uintptr_t ea = 0;
   bool write_ts = false;

   if (mm == 0U && !is_vex) {
      /* String instructions: STOSB/W/D/Q, MOVSB/W/D/Q */
      if (op == 0xAAU || op == 0xABU) {
         size_t elem = (op == 0xAAU) ? 1U : (rex_w ? 8U : (has_66 ? 2U : 4U));
         size_t rcnt = has_f3 ? (size_t)ts.__rcx : 1U;
         bool df = ((ts.__rflags >> 10) & 1U) != 0;
         if (rcnt == 0) {
            ts.__rip += pos;
            write_ts = true;
         } else if (!df && bar1_emu_range_ok((uintptr_t)ts.__rdi, rcnt * elem, faddr, map_base, map_end)) {
            bar1_emu_safe_fill((uintptr_t)ts.__rdi, ts.__rax, elem, rcnt);
            ts.__rdi += rcnt * elem;
            if (has_f3) ts.__rcx = 0;
            ts.__rip += pos;
            write_ts = true;
         } else if (df && bar1_emu_range_ok(faddr, elem, faddr, map_base, map_end)) {
            bar1_emu_safe_fill((uintptr_t)ts.__rdi, ts.__rax, elem, 1U);
            ts.__rdi -= elem;
            if (has_f3) ts.__rcx -= 1U;
            ts.__rip += pos;
            write_ts = true;
         }
      } else if (op == 0xA4U || op == 0xA5U) {
         size_t elem = (op == 0xA4U) ? 1U : (rex_w ? 8U : (has_66 ? 2U : 4U));
         size_t rcnt = has_f3 ? (size_t)ts.__rcx : 1U;
         bool df = ((ts.__rflags >> 10) & 1U) != 0;
         if (rcnt == 0) {
            ts.__rip += pos;
            write_ts = true;
         } else if (!df) {
            size_t total = rcnt * elem;
            uintptr_t src = (uintptr_t)ts.__rsi;
            uintptr_t dst = (uintptr_t)ts.__rdi;
            bool dst_bar = bar1_emu_range_ok(dst, total, faddr, map_base, map_end);
            bool src_bar = bar1_emu_range_ok(src, total, faddr, map_base, map_end);
            if (dst_bar || src_bar) {
               uint8_t buf[256];
               size_t rem = total;
               while (rem > 0) {
                  size_t ch = rem < sizeof(buf) ? rem : sizeof(buf);
                  if (src >= map_base && src + ch <= map_end)
                     bar1_emu_safe_read(buf, src, ch);
                  else
                     memcpy(buf, (const void *)src, ch);
                  if (dst >= map_base && dst + ch <= map_end)
                     bar1_emu_safe_write(dst, buf, ch);
                  else
                     memcpy((void *)dst, buf, ch);
                  src += ch;
                  dst += ch;
                  rem -= ch;
               }
               ts.__rsi += total;
               ts.__rdi += total;
               if (has_f3) ts.__rcx = 0;
               ts.__rip += pos;
               write_ts = true;
            }
         } else {
            uintptr_t src = (uintptr_t)ts.__rsi;
            uintptr_t dst = (uintptr_t)ts.__rdi;
            uint8_t tmp[8];
            if (src >= map_base && src + elem <= map_end)
               bar1_emu_safe_read(tmp, src, elem);
            else
               memcpy(tmp, (const void *)src, elem);
            if (dst >= map_base && dst + elem <= map_end)
               bar1_emu_safe_write(dst, tmp, elem);
            else
               memcpy((void *)dst, tmp, elem);
            ts.__rsi -= elem;
            ts.__rdi -= elem;
            if (has_f3) ts.__rcx -= 1U;
            ts.__rip += pos;
            write_ts = true;
         }
      } else if (op == 0x88U || op == 0x8AU) {
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, 1, faddr, map_base, map_end)) return false;
         uint8_t *r8 = bar1_x86_gpr8_ptr(gpr, reg, has_rex);
         if (op == 0x88U) bar1_emu_safe_write(ea, r8, 1);
         else bar1_emu_safe_read(r8, ea, 1);
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x89U || op == 0x8BU) {
         size_t w = rex_w ? 8U : (has_66 ? 2U : 4U);
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, w, faddr, map_base, map_end)) return false;
         if (op == 0x89U) {
            uint64_t v = *gpr[reg];
            bar1_emu_safe_write(ea, &v, w);
         } else {
            uint64_t v = 0;
            bar1_emu_safe_read(&v, ea, w);
            if (w == 2U) *gpr[reg] = (*gpr[reg] & ~0xFFFFULL) | (v & 0xFFFFULL);
            else if (w == 4U) *gpr[reg] = v & 0xFFFFFFFFULL;
            else *gpr[reg] = v;
         }
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0xC6U) {
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 1, &reg, &mod, &ea, &insn_len))
            return false;
         if ((reg & 7U) != 0 || !bar1_emu_range_ok(ea, 1, faddr, map_base, map_end)) return false;
         uint8_t imm = ip[insn_len - 1];
         bar1_emu_safe_write(ea, &imm, 1);
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0xC7U) {
         size_t w = rex_w ? 8U : (has_66 ? 2U : 4U);
         size_t imm_sz = has_66 && !rex_w ? 2U : 4U;
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, imm_sz, &reg, &mod, &ea, &insn_len))
            return false;
         if ((reg & 7U) != 0 || !bar1_emu_range_ok(ea, w, faddr, map_base, map_end)) return false;
         uint64_t val = 0;
         if (imm_sz == 2U) {
            uint16_t i16; memcpy(&i16, ip + insn_len - 2, 2);
            val = i16;
         } else {
            int32_t i32; memcpy(&i32, ip + insn_len - 4, 4);
            val = rex_w ? (uint64_t)(int64_t)i32 : (uint64_t)(uint32_t)i32;
         }
         bar1_emu_safe_write(ea, &val, w);
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x63U && rex_w) { /* movsxd r64, m32 */
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, 4, faddr, map_base, map_end)) return false;
         int32_t v = 0;
         bar1_emu_safe_read(&v, ea, 4);
         *gpr[reg] = (uint64_t)(int64_t)v;
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x86U || op == 0x87U) { /* xchg r, m */
         size_t w = (op == 0x86U) ? 1U : (rex_w ? 8U : (has_66 ? 2U : 4U));
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, w, faddr, map_base, map_end)) return false;
         if (op == 0x86U) {
            uint8_t *r8 = bar1_x86_gpr8_ptr(gpr, reg, has_rex);
            uint8_t old = 0;
            bar1_emu_safe_read(&old, ea, 1);
            bar1_emu_safe_write(ea, r8, 1);
            *r8 = old;
         } else {
            uint64_t old = 0, nv = *gpr[reg];
            bar1_emu_safe_read(&old, ea, w);
            bar1_emu_safe_write(ea, &nv, w);
            if (w == 2U) *gpr[reg] = (*gpr[reg] & ~0xFFFFULL) | (old & 0xFFFFULL);
            else if (w == 4U) *gpr[reg] = old & 0xFFFFFFFFULL;
            else *gpr[reg] = old;
         }
         ts.__rip += insn_len;
         write_ts = true;
      }
   } else if (mm == 1U) {
      if (!is_vex && (op == 0xB6U || op == 0xB7U || op == 0xBEU || op == 0xBFU)) {
         size_t src_w = (op == 0xB6U || op == 0xBEU) ? 1U : 2U;
         bool is_sx = (op == 0xBEU || op == 0xBFU);
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, src_w, faddr, map_base, map_end)) return false;
         uint64_t v = 0;
         bar1_emu_safe_read(&v, ea, src_w);
         if (is_sx)
            v = (src_w == 1U) ? (uint64_t)(int64_t)(int8_t)v : (uint64_t)(int64_t)(int16_t)v;
         if (!rex_w && has_66) *gpr[reg] = (*gpr[reg] & ~0xFFFFULL) | (v & 0xFFFFULL);
         else if (!rex_w) *gpr[reg] = v & 0xFFFFFFFFULL;
         else *gpr[reg] = v;
         ts.__rip += insn_len;
         write_ts = true;
      } else if (!is_vex && op == 0xC3U) { /* movnti */
         size_t w = rex_w ? 8U : 4U;
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, w, faddr, map_base, map_end)) return false;
         uint64_t v = *gpr[reg];
         bar1_emu_safe_write(ea, &v, w);
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x10U || op == 0x11U) { /* movups/upd/movss/movsd */
         bool is_load = (op == 0x10U);
         size_t xlen = has_f3 ? 4U : (has_f2 ? 8U : (vex_l ? 32U : 16U));
         bool zhi = is_load && (has_f3 || has_f2) && !is_vex;
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, xlen, faddr, map_base, map_end)) return false;
         if (!bar1_emu_x86_xmm_rw(thread, reg, vex_l, is_vex, is_load, zhi, false, ea, xlen, 0))
            return false;
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x28U || op == 0x29U || op == 0x2BU || op == 0xF0U) {
         bool is_load = (op == 0x28U || op == 0xF0U);
         size_t xlen = vex_l ? 32U : 16U;
         if (op == 0xF0U && !has_f2) return false;
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, xlen, faddr, map_base, map_end)) return false;
         if (!bar1_emu_x86_xmm_rw(thread, reg, vex_l, is_vex, is_load, false, false, ea, xlen, 0))
            return false;
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x6FU || op == 0x7FU || op == 0xE7U) { /* movdqa/dqu/ntdq / mmx movq */
         bool is_load = (op == 0x6FU);
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (has_66 || has_f3) {
            size_t xlen = vex_l ? 32U : 16U;
            if (!bar1_emu_range_ok(ea, xlen, faddr, map_base, map_end)) return false;
            if (!bar1_emu_x86_xmm_rw(thread, reg, vex_l, is_vex, is_load, false, false, ea, xlen, 0))
               return false;
         } else { /* legacy MMX 64-bit */
            if (!bar1_emu_range_ok(ea, 8, faddr, map_base, map_end)) return false;
            x86_float_state64_t fs;
            mach_msg_type_number_t fcnt = x86_FLOAT_STATE64_COUNT;
            if (thread_get_state(thread, x86_FLOAT_STATE64, (thread_state_t)&fs, &fcnt) != KERN_SUCCESS)
               return false;
            uint8_t *mmr = (uint8_t *)(&fs.__fpu_stmm0 + (reg & 7U));
            if (is_load) {
               bar1_emu_safe_read(mmr, ea, 8);
               if (thread_set_state(thread, x86_FLOAT_STATE64, (thread_state_t)&fs, fcnt) != KERN_SUCCESS)
                  return false;
            } else {
               bar1_emu_safe_write(ea, mmr, 8);
            }
         }
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x12U || op == 0x13U || op == 0x16U || op == 0x17U || op == 0xD6U) {
         bool is_load = (op == 0x12U || op == 0x16U);
         bool dup64 = (op == 0x12U && has_f2);
         size_t off_hi = (op == 0x16U || op == 0x17U) ? 8U : 0U;
         if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
            return false;
         if (!bar1_emu_range_ok(ea, 8, faddr, map_base, map_end)) return false;
         if (!bar1_emu_x86_xmm_rw(thread, reg, false, is_vex, is_load, false, dup64, ea, 8, off_hi))
            return false;
         ts.__rip += insn_len;
         write_ts = true;
      } else if (op == 0x6EU || op == 0x7EU) { /* movd/movq r/m <-> xmm */
         if (op == 0x6EU && has_66) {
            size_t xlen = rex_w ? 8U : 4U;
            if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
               return false;
            if (!bar1_emu_range_ok(ea, xlen, faddr, map_base, map_end)) return false;
            if (!bar1_emu_x86_xmm_rw(thread, reg, false, is_vex, true, true, false, ea, xlen, 0))
               return false;
            ts.__rip += insn_len;
            write_ts = true;
         } else if (op == 0x7EU && (has_66 || has_f3)) {
            bool is_load = has_f3;
            size_t xlen = is_load ? 8U : (rex_w ? 8U : 4U);
            if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
               return false;
            if (!bar1_emu_range_ok(ea, xlen, faddr, map_base, map_end)) return false;
            if (!bar1_emu_x86_xmm_rw(thread, reg, false, is_vex, is_load, is_load, false, ea, xlen, 0))
               return false;
            ts.__rip += insn_len;
            write_ts = true;
         }
      }
   } else if (mm == 2U && op == 0x2AU && has_66) { /* movntdqa */
      size_t xlen = vex_l ? 32U : 16U;
      if (!bar1_x86_decode_modrm(ip, pos, max_len, gpr, ts.__rip, rex_r, rex_x, rex_b, addr32, 0, &reg, &mod, &ea, &insn_len))
         return false;
      if (!bar1_emu_range_ok(ea, xlen, faddr, map_base, map_end)) return false;
      if (!bar1_emu_x86_xmm_rw(thread, reg, vex_l, is_vex, true, false, false, ea, xlen, 0))
         return false;
      ts.__rip += insn_len;
      write_ts = true;
   }

   if (!write_ts) return false;
   if (thread_set_state(thread, x86_THREAD_STATE64, (thread_state_t)&ts, cnt) != KERN_SUCCESS)
      return false;
   __atomic_store_n(&g_bar1_emu_last_pc, orig_rip, __ATOMIC_RELAXED);
   __atomic_store_n(&g_bar1_emu_last_faddr, (uint64_t)faddr, __ATOMIC_RELAXED);
   __atomic_fetch_add(&g_bar1_emu_count, 1ULL, __ATOMIC_RELAXED);
   return true;
}

static inline bool bar1_emu_handle_fault(mach_port_t thread, uintptr_t faddr,
                                         uintptr_t map_base, uintptr_t map_end) {
   return bar1_emu_try_x86_64(thread, faddr, map_base, map_end);
}

#elif defined(__aarch64__)
/* ============================================================================
 * Native ARM64 Device-GRE Unaligned Access & DC ZVA Emulator
 * ============================================================================ */
static inline uint64_t bar1_arm_get_x(const arm_thread_state64_t *ts, uint32_t r, bool is_base) {
   if (r < 29U) return ts->__x[r];
   if (r == 29U) return (uint64_t)arm_thread_state64_get_fp(*ts);
   if (r == 30U) return (uint64_t)arm_thread_state64_get_lr(*ts);
   return is_base ? (uint64_t)arm_thread_state64_get_sp(*ts) : 0ULL;
}

static inline void bar1_arm_set_x(arm_thread_state64_t *ts, uint32_t r, uint64_t val, bool is_base) {
   if (r < 29U) { ts->__x[r] = val; return; }
   if (r == 29U) { arm_thread_state64_set_fp(*ts, (void *)(uintptr_t)val); return; }
   if (r == 30U) { arm_thread_state64_set_lr_fptr(*ts, (void *)(uintptr_t)val); return; }
   if (is_base) arm_thread_state64_set_sp(*ts, (void *)(uintptr_t)val);
}

static inline uint64_t bar1_arm_sext(uint64_t v, unsigned bits) {
   uint64_t m = 1ULL << (bits - 1U);
   return (v ^ m) - m;
}

static bool bar1_emu_try_arm64(mach_port_t thread, uintptr_t faddr,
                               uintptr_t map_base, uintptr_t map_end) {
   arm_thread_state64_t ts;
   mach_msg_type_number_t cnt = ARM_THREAD_STATE64_COUNT;
   if (thread_get_state(thread, ARM_THREAD_STATE64, (thread_state_t)&ts, &cnt) != KERN_SUCCESS)
      return false;

   uintptr_t pc = (uintptr_t)arm_thread_state64_get_pc(ts);
   if ((pc & 3U) != 0) return false;
   uint32_t insn = *(const uint32_t *)pc;
   bool handled = false;

   if ((insn & 0xFFFFFFE0U) == 0xD50B7420U) {
      /* DC ZVA, Xt */
      uint64_t dczid = 0;
      __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));
      size_t zva_sz = (size_t)4U << (dczid & 0xFU);
      uint32_t rt = insn & 0x1FU;
      uintptr_t zbase = (uintptr_t)bar1_arm_get_x(&ts, rt, false) & ~(uintptr_t)(zva_sz - 1U);
      if (bar1_emu_range_ok(zbase, zva_sz, faddr, map_base, map_end)) {
         bar1_emu_safe_fill(zbase, 0ULL, 8U, zva_sz / 8U);
         handled = true;
      }
   } else if ((insn & 0x3A000000U) == 0x28000000U) {
      /* Load/Store Pair: STP/LDP/LDPSW (GPR & SIMD&FP) */
      bool is_simd = ((insn >> 26) & 1U) != 0;
      bool is_load = ((insn >> 22) & 1U) != 0;
      uint32_t opc = (insn >> 30) & 3U;
      uint32_t mode = (insn >> 23) & 3U; /* 1=post, 2=signed off, 3=pre */
      if (mode == 0U) return false;
      uint32_t rt = insn & 0x1FU;
      uint32_t rn = (insn >> 5) & 0x1FU;
      uint32_t rt2 = (insn >> 10) & 0x1FU;
      int64_t imm7 = (int64_t)bar1_arm_sext((insn >> 15) & 0x7FU, 7);
      size_t esz = is_simd ? (4U << opc) : ((opc == 2U) ? 8U : 4U);
      if (esz > 16U) return false;
      int64_t off = imm7 * (int64_t)esz;
      uintptr_t base = (uintptr_t)bar1_arm_get_x(&ts, rn, true);
      uintptr_t ea = (mode == 1U) ? base : (uintptr_t)((int64_t)base + off);
      if (!bar1_emu_range_ok(ea, esz * 2U, faddr, map_base, map_end)) return false;

      if (is_simd) {
         arm_neon_state64_t ns;
         mach_msg_type_number_t ncnt = ARM_NEON_STATE64_COUNT;
         if (thread_get_state(thread, ARM_NEON_STATE64, (thread_state_t)&ns, &ncnt) != KERN_SUCCESS)
            return false;
         if (is_load) {
            uint8_t b0[16] = {0}, b1[16] = {0};
            bar1_emu_safe_read(b0, ea, esz);
            bar1_emu_safe_read(b1, ea + esz, esz);
            memcpy(&ns.__v[rt], b0, 16);
            memcpy(&ns.__v[rt2], b1, 16);
            if (thread_set_state(thread, ARM_NEON_STATE64, (thread_state_t)&ns, ncnt) != KERN_SUCCESS)
               return false;
         } else {
            bar1_emu_safe_write(ea, &ns.__v[rt], esz);
            bar1_emu_safe_write(ea + esz, &ns.__v[rt2], esz);
         }
      } else {
         if (is_load) {
            uint64_t v0 = 0, v1 = 0;
            bar1_emu_safe_read(&v0, ea, esz);
            bar1_emu_safe_read(&v1, ea + esz, esz);
            if (opc == 1U) { /* LDPSW */
               v0 = (uint64_t)(int64_t)(int32_t)v0;
               v1 = (uint64_t)(int64_t)(int32_t)v1;
            }
            bar1_arm_set_x(&ts, rt, v0, false);
            bar1_arm_set_x(&ts, rt2, v1, false);
         } else {
            uint64_t v0 = bar1_arm_get_x(&ts, rt, false);
            uint64_t v1 = bar1_arm_get_x(&ts, rt2, false);
            bar1_emu_safe_write(ea, &v0, esz);
            bar1_emu_safe_write(ea + esz, &v1, esz);
         }
      }
      if (mode == 1U || mode == 3U)
         bar1_arm_set_x(&ts, rn, (uint64_t)((int64_t)base + off), true);
      handled = true;
   } else if ((insn & 0x3B000000U) == 0x39000000U ||
              (insn & 0x3B200000U) == 0x38000000U ||
              (insn & 0x3B200800U) == 0x38200800U) {
      /* Single-register Load/Store: unsigned imm12, unscaled/pre/post imm9, or reg offset */
      bool is_simd = ((insn >> 26) & 1U) != 0;
      uint32_t size = (insn >> 30) & 3U;
      uint32_t opc = (insn >> 22) & 3U;
      uint32_t rt = insn & 0x1FU;
      uint32_t rn = (insn >> 5) & 0x1FU;
      bool is_load = false;
      bool is_sx = false;
      bool sx_64 = false;
      size_t esz = 1U << size;

      if (is_simd) {
         if (size == 0U && (opc & 2U) != 0U) esz = 16U; /* Q */
         is_load = (opc & 1U) != 0U;
      } else {
         if (opc == 0U) is_load = false;
         else if (opc == 1U) is_load = true;
         else if (opc == 2U) { is_load = true; is_sx = true; sx_64 = true; }
         else { is_load = true; is_sx = true; sx_64 = false; }
      }

      uintptr_t base = (uintptr_t)bar1_arm_get_x(&ts, rn, true);
      uintptr_t ea = base;
      bool wb = false;
      int64_t wb_off = 0;

      if ((insn & 0x3B000000U) == 0x39000000U) {
         uint64_t imm12 = (insn >> 10) & 0xFFFU;
         ea = base + imm12 * esz;
      } else if ((insn & 0x3B200800U) == 0x38200800U) {
         uint32_t rm = (insn >> 16) & 0x1FU;
         uint32_t opt = (insn >> 13) & 7U;
         bool sbit = ((insn >> 12) & 1U) != 0;
         uint64_t off_v = bar1_arm_get_x(&ts, rm, false);
         if (opt == 2U) off_v = (uint64_t)(uint32_t)off_v;
         else if (opt == 6U) off_v = (uint64_t)(int64_t)(int32_t)off_v;
         else if (opt == 7U) off_v = (uint64_t)(int64_t)(int32_t)off_v;
         else if (opt != 3U) return false;
         if (sbit) off_v <<= (size == 0U && esz == 16U ? 4U : size);
         ea = base + (uintptr_t)off_v;
      } else {
         uint32_t idx_mode = (insn >> 10) & 3U; /* 0=unscaled, 1=post, 3=pre */
         if (idx_mode == 2U) return false;
         int64_t imm9 = (int64_t)bar1_arm_sext((insn >> 12) & 0x1FFU, 9);
         ea = (idx_mode == 1U) ? base : (uintptr_t)((int64_t)base + imm9);
         if (idx_mode == 1U || idx_mode == 3U) { wb = true; wb_off = imm9; }
      }

      if (!bar1_emu_range_ok(ea, esz, faddr, map_base, map_end)) return false;

      if (is_simd) {
         arm_neon_state64_t ns;
         mach_msg_type_number_t ncnt = ARM_NEON_STATE64_COUNT;
         if (thread_get_state(thread, ARM_NEON_STATE64, (thread_state_t)&ns, &ncnt) != KERN_SUCCESS)
            return false;
         if (is_load) {
            uint8_t b[16] = {0};
            bar1_emu_safe_read(b, ea, esz);
            memcpy(&ns.__v[rt], b, 16);
            if (thread_set_state(thread, ARM_NEON_STATE64, (thread_state_t)&ns, ncnt) != KERN_SUCCESS)
               return false;
         } else {
            bar1_emu_safe_write(ea, &ns.__v[rt], esz);
         }
      } else {
         if (is_load) {
            uint64_t v = 0;
            bar1_emu_safe_read(&v, ea, esz);
            if (is_sx) {
               if (esz == 1U) v = (uint64_t)(int64_t)(int8_t)v;
               else if (esz == 2U) v = (uint64_t)(int64_t)(int16_t)v;
               else if (esz == 4U) v = (uint64_t)(int64_t)(int32_t)v;
               if (!sx_64) v &= 0xFFFFFFFFULL;
            }
            bar1_arm_set_x(&ts, rt, v, false);
         } else {
            uint64_t v = bar1_arm_get_x(&ts, rt, false);
            bar1_emu_safe_write(ea, &v, esz);
         }
      }
      if (wb) bar1_arm_set_x(&ts, rn, (uint64_t)((int64_t)base + wb_off), true);
      handled = true;
   }

   if (!handled) return false;
   arm_thread_state64_set_pc_fptr(ts, (void *)(pc + 4U));
   if (thread_set_state(thread, ARM_THREAD_STATE64, (thread_state_t)&ts, cnt) != KERN_SUCCESS)
      return false;
   __atomic_store_n(&g_bar1_emu_last_pc, (uint64_t)pc, __ATOMIC_RELAXED);
   __atomic_store_n(&g_bar1_emu_last_faddr, (uint64_t)faddr, __ATOMIC_RELAXED);
   __atomic_fetch_add(&g_bar1_emu_count, 1ULL, __ATOMIC_RELAXED);
   return true;
}

static inline bool bar1_emu_handle_fault(mach_port_t thread, uintptr_t faddr,
                                         uintptr_t map_base, uintptr_t map_end) {
   return bar1_emu_try_arm64(thread, faddr, map_base, map_end);
}
#else
static inline bool bar1_emu_handle_fault(mach_port_t thread, uintptr_t faddr,
                                         uintptr_t map_base, uintptr_t map_end) {
   (void)thread; (void)faddr; (void)map_base; (void)map_end;
   return false;
}
#endif

#endif /* NVGPU_BAR1_ALIGN_EMU_H */
