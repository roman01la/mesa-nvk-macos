/* SPDX-License-Identifier: MIT */
#include "nvk_shader.h"
#include "nv_device_info.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/glsl_types.h"

static int
run(struct nak_compiler *nak, bool enabled)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                 nak_nir_options(nak), "ttu");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_variable *rq = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
   rq->data.ray_query = true;
   nir_intrinsic_instr *init = nir_intrinsic_instr_create(b.shader, nir_intrinsic_rq_initialize);
   init->src[0] = nir_src_for_ssa(&nir_build_deref_var(&b, rq)->def);
   init->src[1] = nir_src_for_ssa(nir_imm_int64(&b, 0x100000));
   init->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
   init->src[3] = nir_src_for_ssa(nir_imm_int(&b, 255));
   init->src[4] = nir_src_for_ssa(nir_load_global(&b, 3, 32, nir_imm_int64(&b, 0x200000)));
   init->src[5] = nir_src_for_ssa(nir_imm_float(&b, 0));
   init->src[6] = nir_src_for_ssa(nir_load_global(&b, 3, 32, nir_imm_int64(&b, 0x200010)));
   init->src[7] = nir_src_for_ssa(nir_imm_float(&b, 1000));
   nir_builder_instr_insert(&b, &init->instr);
   nir_push_loop(&b);
   nir_def *p = nir_rq_proceed(&b, 1, &nir_build_deref_var(&b, rq)->def);
   nir_push_if(&b, nir_inot(&b, p));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *t = nir_rq_load(&b, 1, 32, &nir_build_deref_var(&b, rq)->def,
                            .ray_query_value = nir_ray_query_value_intersection_t,
                            .committed = true);
   nir_store_global(&b, t, nir_imm_int64(&b, 0x300000), .align_mul = 4);
   nir_shader_gather_info(b.shader, b.impl);
   if (!nvk_nir_lower_ray_queries(b.shader, enabled))
      return 1;
   struct nak_shader_bin *bin = nak_compile_shader(b.shader, true, nak, 0, NULL, false);
   if (!bin)
      return 1;
   unsigned open = 0, st = 0, go = 0, ld = 0, fuse = 0;
   const uint32_t *code = bin->code;
   for (unsigned i = 0; i < bin->code_size / 4; i += 4) {
      unsigned op = code[i] & 0xfff;
      open += op == 0x3d0;
      st += op == 0x3d1;
      ld += op == 0x3d2;
      go += op == 0x3d3;
      fuse += op == 0x9d4;
   }
   printf("TTU=%d SM120 bytes=%u open=%u st=%u go=%u ld=%u fuse=%u\n",
          enabled, bin->code_size, open, st, go, ld, fuse);
   if (getenv("DUMP_TTU"))
      puts(bin->asm_str);
   nak_shader_bin_destroy(bin);
   ralloc_free(b.shader);
   return enabled ? !(open && go == open && st == 5*open && ld == 2*open && fuse)
                  : (open || st || go || ld || fuse);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   struct nv_device_info info = { .sm = 120, .max_warps_per_mp = 48,
                                  .chipset = 0x1b5, .device_id = 0x2f04 };
   struct nak_compiler *nak = nak_compiler_create(&info);
   int err = run(nak, false) | run(nak, true);
   nak_compiler_destroy(nak);
   glsl_type_singleton_decref();
   return err;
}
