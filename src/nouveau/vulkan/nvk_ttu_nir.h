/* SPDX-License-Identifier: MIT */
#ifndef NVK_TTU_NIR_H
#define NVK_TTU_NIR_H

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"

/* Native GB205 closest opaque triangle protocol. Keep inputs outside
 * TTUOPEN..TTULD.CLOSE, including the bit-60 TLAS tag. */
struct nvk_ttu_hit {
   nir_def *hit, *t, *prim, *instance, *bary, *direct, *frontface;
};

static inline struct nvk_ttu_hit
nvk_ttu_trace(nir_builder *b, nir_def *tlas_root, nir_def *origin,
              nir_def *dir, nir_def *tmin, nir_def *tmax,
              nir_def *cull_mask, nir_def *terminate_first,
              nir_def *face_cull)
{
   nir_def *term = nir_bcsel(b, terminate_first, nir_imm_int(b, 0x20), nir_imm_int(b, 0));
   /* GB205 HW face-cull bits in cfg0.x / cfg8.x match SPIR-V directly:
    * 0x10 = CullBackFacingTriangles, 0x20 = CullFrontFacingTriangles (never 0x30). */
   nir_def *fc = face_cull ? nir_iand_imm(b, face_cull, 0x30u) : nir_imm_int(b, 0);
   nir_def *cfg0 = nir_vec2(b, nir_ior_imm(b, fc, 0xff030207u),
                            nir_ior_imm(b, term, 0x50455400u));
   nir_def *cfg8 = nir_vec2(b, nir_ior_imm(b, fc, 0xff030407u),
                            nir_ior_imm(b, term, 0x50450400u));
   /* args->cull_mask is already stored in bits 24..31 (0xFF000000). */
   nir_def *mask = nir_vec2(b, nir_ushr_imm(b, nir_iand_imm(b, cull_mask, 0xff000000u), 8),
                            nir_imm_int(b, 0));
   nir_def *oxy = nir_channels(b, origin, 3);
   nir_def *oz_min = nir_vec2(b, nir_channel(b, origin, 2), tmin);
   nir_def *dxy = nir_channels(b, dir, 3);
   nir_def *dz_max = nir_vec2(b, nir_channel(b, dir, 2), tmax);
   nir_def *root = nir_unpack_64_2x32(
      b, nir_ior_imm(b, tlas_root, BITFIELD64_BIT(60)));
   nir_def *zero = nir_imm_ivec2(b, 0, 0);

   nir_ttuopen_nv(b, .flags = 1);
   nir_ttust_nv(b, cfg0, mask, .base = 0x000);
   nir_ttust_nv(b, oxy, oz_min, .base = 0x040);
   nir_ttust_nv(b, dxy, dz_max, .base = 0x050);
   nir_ttust_nv(b, cfg8, mask, .base = 0x080);
   nir_ttust_nv(b, root, zero, .base = 0x200);
   nir_ttugo_nv(b);
   nir_def *q32 = nir_ttuld_nv(b, .base = 0x320);
   nir_def *q30 = nir_ttuld_nv(b, .base = 0x300, .flags = 1);

   /* NAK returns the bit-16 register pair before the bit-64 pair. */
   nir_def *id = nir_channel(b, q32, 1);
   nir_def *ref = nir_channel(b, q30, 0);
   nir_def *raw_u = nir_channel(b, q30, 2);
   return (struct nvk_ttu_hit) {
      .hit = nir_ine_imm(b, id, 0),
      .t = nir_iand_imm(b, nir_channel(b, q30, 1), 0x7fffffff),
      .prim = nir_iand_imm(b, ref, 0xfffff),
      .direct = nir_ieq_imm(b, nir_ushr_imm(b, ref, 20), 0x400),
      .instance = nir_iadd_imm(b, id, -1),
      .frontface = nir_ieq_imm(b, nir_iand_imm(b, raw_u, 0x80000000u), 0),
      .bary = nir_vec2(b, nir_fabs(b, raw_u), nir_channel(b, q30, 3)),
   };
}
#endif
