/* SPDX-License-Identifier: MIT
 * Test the actual NAK lowering with CPU NIR constant folding. Never initializes
 * a Vulkan device. See run_nak_fp8.py for the standalone build command.
 */
#include "../nak_nir.c"
#include "../../../compiler/nir/nir_lower_cooperative_matrix.c"
#include "util/float8.h"

static unsigned checks;

static void
check(nir_op op, uint32_t input, uint32_t expected, bool decode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "fp8");
   nir_def *x = nir_imm_intN_t(&b, input, decode ? 8 : 32);
   nir_def *value = nir_build_alu1(&b, op, x);
   nir_intrinsic_instr *store = nir_store_scratch(&b, value, nir_imm_int(&b, 0),
                                                  .align_mul = 4, .write_mask = 1);
   if (!nak_nir_lower_fp8(b.shader))
      abort();
   while (nir_opt_constant_folding(b.shader))
      ;
   if (!nir_src_is_const(store->src[0]) ||
       nir_src_as_uint(store->src[0]) != expected) {
      fprintf(stderr, "NAK %s(%08x) expected %08x\n", nir_op_infos[op].name, input, expected);
      nir_print_shader(b.shader, stderr);
      abort();
   }
   checks++;
   ralloc_free(b.shader);
}

static void
check_float(float x)
{
   check(nir_op_f2e4m3fn, fui(x), _mesa_float_to_e4m3fn(x), false);
   check(nir_op_f2e4m3fn_sat, fui(x), _mesa_float_to_e4m3fn_sat(x), false);
   check(nir_op_f2e4m3fn_satfn, fui(x), isinf(x) ? 0x7f : _mesa_float_to_e4m3fn_sat(x), false);
   check(nir_op_f2e5m2, fui(x), _mesa_float_to_e5m2(x), false);
   check(nir_op_f2e5m2_sat, fui(x), _mesa_float_to_e5m2_sat(x), false);
}

static void
check_tile(unsigned rows, unsigned cols, unsigned use, unsigned expected)
{
   struct glsl_cmat_description d = { .rows = rows, .cols = cols, .use = use };
   struct split_info info = { .m_gran = 16, .n_gran = 8, .k_gran = 16 };
   struct split_box box;
   bool split = split_desc(&d, &info, &box);
   if (split != (expected > 1) || get_num_splits_box(&box) != expected ||
       d.rows * box.outer_rows != rows || d.cols * box.outer_cols != cols)
      abort();
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; i++) {
      float a = _mesa_e4m3fn_to_float(i);
      float b = _mesa_e5m2_to_float(i);
      check(nir_op_e4m3fn2f, i, fui(a), true);
      check(nir_op_e5m22f, i, fui(b), true);
      check_float(a);
      check_float(b);
   }
   for (unsigned fmt = 0; fmt < 2; fmt++) {
      float (*decode)(uint8_t) = fmt ? _mesa_e5m2_to_float : _mesa_e4m3fn_to_float;
      unsigned max = fmt ? 0x7b : 0x7e;
      for (unsigned i = 0; i <= max; i++) {
         float next = i < max ? decode(i + 1) : (fmt ? 65536.0f : 480.0f);
         float mid = (decode(i) + next) * 0.5f;
         for (int j = -1; j <= 1; j++) {
            float x = uif(fui(mid) + j);
            check_float(x);
            check_float(-x);
         }
      }
   }
   check_tile(16, 8, GLSL_CMAT_USE_A, 1);
   check_tile(8, 8, GLSL_CMAT_USE_B, 1);
   check_tile(8, 16, GLSL_CMAT_USE_A, 1);
   check_tile(8, 8, GLSL_CMAT_USE_ACCUMULATOR, 1);
   check_tile(16, 32, GLSL_CMAT_USE_A, 2);
   check_tile(32, 16, GLSL_CMAT_USE_B, 4);
   check_tile(32, 16, GLSL_CMAT_USE_ACCUMULATOR, 4);
   glsl_type_singleton_decref();
   printf("PASS: %u NAK FP8 NIR comparisons and 7 native/flexible tile checks\n", checks);
   return 0;
}
