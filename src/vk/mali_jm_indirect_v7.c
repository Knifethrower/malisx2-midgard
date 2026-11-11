/*
 * SPDX-FileCopyrightText: 2026 TheGammaSqueeze
 * SPDX-License-Identifier: MIT
 */

/*
 * Indirect draws and dispatches on the job manager (v7, Bifrost).
 *
 * The counts of an indirect draw are in GPU memory when the jobs run, and
 * a Bifrost draw has them in many places: the Vertex and Tiler jobs'
 * Invocations, their Draw descriptors (offset start, instance sizes), the
 * Tiler job's Primitive (index count, indices, base vertex), the varying
 * buffers (padded vertex count x instances x stride bytes each), the
 * vertex bindings' Attribute Buffers (instanced bindings divide by the
 * padded count) and the vertex shader's first-vertex system values. As in
 * panvk (jm/panvk_vX_cmd_draw.c panvk_cmd_draw_indirect, libpan
 * draw_helper.cl), the draw is recorded with placeholder counts and a
 * one-workgroup compute job in front of its Vertex job writes all of that
 * from the indirect command. It also makes the jobs Null jobs when the draw
 * is empty. The patch shaders are built here with nir_builder (panvk's are
 * OpenCL C, precompiled) and compiled through the normal path on first use.
 *
 * Differences from panvk:
 *  - an indexed draw's vertex range comes from the same job: its 64
 *    invocations scan the draw's indices (from the indirect command, not
 *    the whole buffer), four per load, with global atomics, then invocation
 *    0 patches. One job instead of panvk's Write Value + scan + patch.
 *    Most of a patch job's time on the G31 is fetching its code, whose L2
 *    lines the vertex work has evicted by the next draw, so the common case
 *    runs little of it: its inputs are in FAU (struct
 *    mali_v7_draw_indirect_info), and what only an instanced draw needs is
 *    behind branches, not fetched otherwise. Measured against that (Horizon,
 *    85 draws a frame): one invocation looping alone was far slower (it stalls
 *    on each load), and per-invocation stores merged by invocation 0 were slower
 *    than the atomics;
 *  - the varying memory is a heap per command buffer (struct
 *    mali_jm_cmd::ind_heap): one atomic add per draw takes the draw's
 *    buffers. A draw that does not fit is dropped (Null jobs) and flags
 *    the heap; at reset the device doubles the size the next heaps get.
 *    The heap's counter is reset before every run (mali_jm_cmd_note_reset);
 *  - firstInstance goes into the instance-rate attributes' offsets and
 *    the base-instance system value, as the CPU does for a direct draw.
 *
 * Indirect dispatch (libpan indirect_dispatch.cl): the job writes the
 * Compute job's Invocations and the num_work_groups system values, or
 * makes it a Null job for an empty dispatch.
 *
 * The patch job has Suppress Prefetch set: the job manager reads a job's
 * descriptor ahead, and the jobs behind this one are the ones it writes.
 */

#include "mali_cmd_state.h"

#include "compiler/nir/nir_builder.h"
#include "util/log.h"
#include "util/mesa-blake3.h"
#include "vk_pipeline.h"

#if PAN_ARCH != 5 && PAN_ARCH != 7
#error "mali_jm_indirect_v7.c is the job manager back half of PAN_ARCH 5 and 7"
#endif

#define IND_HEAP_DEFAULT (4u << 20)
#define IND_HEAP_MAX     (128u << 20)
#define IND_SCAN_WG      64

/* ---------------------------------------------------------------------- */
/* NIR helpers                                                             */

static nir_def *
ld32(nir_builder *b, nir_def *addr, unsigned off)
{
   return nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, off), .align_mul = 4);
}

static nir_def *
ld64(nir_builder *b, nir_def *addr, unsigned off)
{
   return nir_pack_64_2x32_split(b, ld32(b, addr, off), ld32(b, addr, off + 4));
}

static void
st32(nir_builder *b, nir_def *addr, unsigned off, nir_def *v)
{
   nir_store_global(b, v, nir_iadd_imm(b, addr, off), .write_mask = 1, .align_mul = 4);
}

static void
st64(nir_builder *b, nir_def *addr, unsigned off, nir_def *v)
{
   st32(b, addr, off, nir_unpack_64_2x32_split_x(b, v));
   st32(b, addr, off + 4, nir_unpack_64_2x32_split_y(b, v));
}

#define INFO32(b, info, T, f) ld32(b, info, offsetof(T, f))
#define INFO64(b, info, T, f) ld64(b, info, offsetof(T, f))

/* util_logbase2_ceil for n >= 1. */
static nir_def *
ceil_log2(nir_builder *b, nir_def *n)
{
   nir_def *m = nir_iadd_imm(b, nir_ufind_msb(b, nir_iadd_imm(b, n, -1)), 1);
   return nir_bcsel(b, nir_uge_imm(b, n, 2), m, nir_imm_int(b, 0));
}

/* Mesa's pan_padded_vertex_count (mali_jm_cmd_draw_v7.c). */
static nir_def *
padded_vertex_count(nir_builder *b, nir_def *vc)
{
   nir_def *highest = nir_iadd_imm(b, nir_ufind_msb(b, vc), 1);
   nir_def *n = nir_iadd_imm(b, highest, -4);
   nir_def *nibble = nir_iand_imm(b, nir_ushr(b, vc, n), 0xf);
   nir_def *middle_two = nir_iand_imm(b, nir_ushr_imm(b, nibble, 1), 3);
   nir_def *one = nir_imm_int(b, 1);
   nir_def *c0 = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, nibble, 1), 0),
                           nir_imul_imm(b, nir_ishl(b, one, nir_iadd_imm(b, n, 1)), 5),
                           nir_imul_imm(b, nir_ishl(b, one, n), 9));
   nir_def *c1 = nir_imul_imm(b, nir_ishl(b, one, nir_iadd_imm(b, n, 2)), 3);
   nir_def *c2 = nir_imul_imm(b, nir_ishl(b, one, nir_iadd_imm(b, n, 1)), 7);
   nir_def *c3 = nir_ishl(b, one, nir_iadd_imm(b, n, 4));
   nir_def *big = nir_bcsel(b, nir_ieq_imm(b, middle_two, 0), c0,
                            nir_bcsel(b, nir_ieq_imm(b, middle_two, 1), c1,
                                      nir_bcsel(b, nir_ieq_imm(b, middle_two, 2), c2, c3)));
   nir_def *even = nir_iand_imm(b, nir_iadd_imm(b, vc, 1), ~1);
   return nir_bcsel(b, nir_ult_imm(b, vc, 10), vc,
                    nir_bcsel(b, nir_ult_imm(b, vc, 20), even, big));
}

/* genxml's "padded" field encoding: shift | (odd >> 1) << 5, for v of the
 * form odd << shift. */
static nir_def *
padded_enc(nir_builder *b, nir_def *v)
{
   nir_def *shift = nir_find_lsb(b, v);
   nir_def *odd_half = nir_ushr(b, v, nir_iadd_imm(b, shift, 1));
   return nir_ior(b, shift, nir_ishl_imm(b, odd_half, 5));
}

/* Header word 4's Type field (bits 1-7) set to type, or to Null. */
static void
set_job_type(nir_builder *b, nir_def *job, nir_def *null, nir_def *type)
{
   nir_def *w = ld32(b, job, 16);
   nir_def *t = nir_bcsel(b, null, nir_imm_int(b, MALI_JOB_TYPE_NULL), type);
   st32(b, job, 16, nir_ior(b, nir_iand_imm(b, w, ~0xfeu), nir_ishl_imm(b, t, 1)));
}

static nir_builder
patch_builder(struct mali_device *dev, const char *name, unsigned wg)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, MALI_PER_ARCH(shader_nir_options)(dev, MESA_SHADER_COMPUTE), "%s",
      name);
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static nir_def *
load_info(nir_builder *b)
{
   return nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0), .base = 0, .range = 8);
}

/* ---------------------------------------------------------------------- */
/* The draw patch                                                          */

#define DI(f)                                                                  \
   nir_load_push_constant(b, 1, 32,                                            \
                          nir_imm_int(b, offsetof(struct mali_v7_draw_indirect_info, f)),   \
                          .base = 0, .range = sizeof(struct mali_v7_draw_indirect_info))
#define DI64(f)                                                                \
   nir_load_push_constant(b, 1, 64,                                            \
                          nir_imm_int(b, offsetof(struct mali_v7_draw_indirect_info, f)),   \
                          .base = 0, .range = sizeof(struct mali_v7_draw_indirect_info))
static_assert(sizeof(struct mali_v7_draw_indirect_info) <= MALI_MAX_PUSH_CONSTANTS_SIZE,
              "the patch job's inputs fit its FAU block");

/* One vertex binding's Attribute Buffer pair for an instanced draw
 * (panlib_patch_attrib_buf; emit_attrib_buf in mali_jm_cmd_draw_v7.c). One
 * instance needs none of this: the draw was recorded with that. */
static void
patch_vb(nir_builder *b, nir_def *cold, nir_def *i, nir_def *padded)
{
   nir_def *vb = nir_iadd(b, nir_iadd_imm(b, cold, offsetof(struct mali_v7_draw_indirect_cold, vb)),
                          nir_u2u64(b, nir_imul_imm(b, i, sizeof(struct mali_v7_indirect_vb))));
   nir_def *w0lo = ld32(b, vb, offsetof(struct mali_v7_indirect_vb, w0));
   nir_def *w0hi = ld32(b, vb, offsetof(struct mali_v7_indirect_vb, w0) + 4);
   nir_push_if(b, nir_ine_imm(b, nir_ior(b, w0lo, w0hi), 0));
   {
      nir_def *stride = ld32(b, vb, offsetof(struct mali_v7_indirect_vb, stride));
      nir_def *size = ld32(b, vb, offsetof(struct mali_v7_indirect_vb, size));
      nir_def *per_inst = nir_ine_imm(b, ld32(b, vb, offsetof(struct mali_v7_indirect_vb, per_instance)), 0);
      nir_def *div = ld32(b, vb, offsetof(struct mali_v7_indirect_vb, divisor));
      nir_def *d = nir_imul(b, padded, div);
      nir_def *zero = nir_imm_int(b, 0);

      /* The NPOT divisor (Mesa's pan_compute_npot_divisor), on d or 3 when
       * d is not used, so the division is defined. */
      nir_def *dn = nir_bcsel(b, nir_uge_imm(b, d, 3), d, nir_imm_int(b, 3));
      nir_def *r = nir_ufind_msb(b, dn);
      nir_def *t = nir_ishl(b, nir_imm_int64(b, 1), nir_iadd_imm(b, r, 32));
      nir_def *d64 = nir_u2u64(b, dn);
      nir_def *half = nir_u2u64(b, nir_ushr_imm(b, dn, 1));
      nir_def *f0 = nir_iadd(b, t, half);
      nir_def *fi = nir_udiv(b, f0, d64);
      nir_def *ff = nir_isub(b, f0, nir_imul(b, fi, d64));
      nir_def *numerator = nir_u2u32(b, nir_iadd_imm(b, fi, -(int64_t)(1ull << 31)));
      nir_def *e = nir_b2i32(b, nir_ult(b, half, ff));

      nir_def *pot = nir_ieq_imm(b, nir_iand(b, d, nir_iadd_imm(b, d, -1)), 0);
      nir_def *is_zero = nir_iand(b, per_inst, nir_ieq_imm(b, d, 0));
      nir_def *is_pot = nir_iand(b, per_inst, nir_iand(b, nir_inot(b, nir_ieq_imm(b, d, 0)), pot));
      nir_def *is_npot = nir_iand(b, per_inst, nir_inot(b, pot));
      nir_def *is_mod = nir_inot(b, per_inst);

      nir_def *type =
         nir_bcsel(b, is_mod, nir_imm_int(b, MALI_ATTRIBUTE_TYPE_1D_MODULUS),
         nir_bcsel(b, is_pot, nir_imm_int(b, MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR),
         nir_bcsel(b, is_npot, nir_imm_int(b, MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR),
                   nir_imm_int(b, MALI_ATTRIBUTE_TYPE_1D))));
      /* Bits 56-63: the padded divisor (modulus), divisor R (POT, NPOT)
       * and E (NPOT, bit 61). */
      nir_def *divbits =
         nir_bcsel(b, is_mod, padded_enc(b, nir_bcsel(b, is_mod, padded, nir_imm_int(b, 1))),
         nir_bcsel(b, is_pot, nir_find_lsb(b, d),
         nir_bcsel(b, is_npot, nir_ior(b, r, nir_ishl_imm(b, e, 5)), zero)));
      /* Divisor 0 reads the first element (stride 0). */
      nir_def *stride_out = nir_bcsel(b, is_zero, zero, stride);

      nir_def *desc = nir_iadd(b, DI64(attrib_bufs),
                               nir_u2u64(b, nir_imul_imm(b, i, 2 * pan_size(ATTRIBUTE_BUFFER))));
      st32(b, desc, 0, nir_ior(b, nir_iand_imm(b, w0lo, ~63u), type));
      st32(b, desc, 4, nir_ior(b, nir_iand_imm(b, w0hi, 0x00ffffff), nir_ishl_imm(b, divbits, 24)));
      st32(b, desc, 8, stride_out);
      st32(b, desc, 12, size);
      /* The continuation (NPOT) or zero. */
      st32(b, desc, 16, nir_bcsel(b, is_npot, nir_imm_int(b, MALI_ATTRIBUTE_TYPE_CONTINUATION), zero));
      st32(b, desc, 20, nir_bcsel(b, is_npot, numerator, zero));
      st32(b, desc, 24, zero);
      st32(b, desc, 28, nir_bcsel(b, is_npot, div, zero));
   }
   nir_pop_if(b, NULL);
}

#if PAN_ARCH == 5
/* Midgard's gl_VertexID and gl_InstanceID Attribute Buffers for an instanced
 * draw (Mesa's pan_vertex_id and pan_instance_id, instanced): the draw was
 * recorded for one instance. Words 1 and 2; the type and offset stay. */
static void
patch_v5_ids(nir_builder *b, nir_def *padded)
{
   nir_def *desc = nir_iadd(b, DI64(attrib_bufs),
                            nir_u2u64(b, nir_imul_imm(b, DI(v5_special), pan_size(ATTRIBUTE_BUFFER))));
   /* Vertex ID: divisor R = ctz(padded), P = padded >> (R + 1). */
   nir_def *r = nir_find_lsb(b, padded);
   nir_def *p = nir_ushr(b, padded, nir_iadd_imm(b, r, 1));
   st32(b, desc, 4, nir_ishl_imm(b, nir_ior(b, r, nir_ishl_imm(b, p, 5)), 24));

   /* Instance ID: a power of two divides by shifting (R = ctz - 1), any
    * other padded count by the NPOT numerator; 1 by a huge divisor. */
   nir_def *inst = nir_iadd_imm(b, desc, pan_size(ATTRIBUTE_BUFFER));
   nir_def *one = nir_ule_imm(b, padded, 1);
   nir_def *pot = nir_ieq_imm(b, nir_iand(b, padded, nir_iadd_imm(b, padded, -1)), 0);
   nir_def *dn = nir_bcsel(b, nir_uge_imm(b, padded, 3), padded, nir_imm_int(b, 3));
   nir_def *nr = nir_ufind_msb(b, dn);
   nir_def *t = nir_ishl(b, nir_imm_int64(b, 1), nir_iadd_imm(b, nr, 32));
   nir_def *d64 = nir_u2u64(b, dn);
   nir_def *half = nir_u2u64(b, nir_ushr_imm(b, dn, 1));
   nir_def *f0 = nir_iadd(b, t, half);
   nir_def *fi = nir_udiv(b, f0, d64);
   nir_def *ff = nir_isub(b, f0, nir_imul(b, fi, d64));
   nir_def *numerator = nir_u2u32(b, nir_iadd_imm(b, fi, -(int64_t)(1ull << 31)));
   nir_def *e = nir_b2i32(b, nir_ult(b, half, ff));
   nir_def *ir = nir_bcsel(b, one, nir_imm_int(b, 0x1f),
                 nir_bcsel(b, pot, nir_iadd_imm(b, r, -1), nr));
   nir_def *ie = nir_bcsel(b, one, nir_imm_int(b, 1), nir_bcsel(b, pot, nir_imm_int(b, 0), e));
   nir_def *ip = nir_bcsel(b, one, nir_imm_int(b, (1u << 31) - 1),
                 nir_bcsel(b, pot, nir_imm_int(b, 0), numerator));
   st32(b, inst, 4, nir_ishl_imm(b, nir_ior(b, ir, nir_ishl_imm(b, ie, 5)), 24));
   st32(b, inst, 8, ip);
}
#endif

/*
 * panlib_patch_draw: vr vertices shaded per instance from raw (the Draw
 * offset start), inst instances, idx_count vertices or indices drawn;
 * indices/bvo the Primitive's index pointer and base vertex offset for an
 * indexed draw (NULL otherwise); fv the first_vertex system value; empty:
 * nothing to draw. The draw was recorded for one vertex and one instance, so
 * what an instanced draw needs besides (padded counts, divisors, the
 * instance sizes of the Draws) stays behind the branches: the code of a
 * branch not taken is not fetched.
 */
static void
patch_draw(nir_builder *b, nir_def *vr, nir_def *inst, nir_def *raw, nir_def *idx_count,
           nir_def *indices, nir_def *bvo, nir_def *fv, nir_def *finst, nir_def *empty)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *null = nir_ior(b, empty, nir_ior(b, nir_ieq_imm(b, vr, 0), nir_ieq_imm(b, inst, 0)));
   nir_def *instanced = nir_uge_imm(b, inst, 2);
   nir_def *idvs = nir_ine_imm(b, DI(idvs), 0);
   nir_def *cold = DI64(cold);

   /* An instanced draw's padded count and encoded sizes: the load of
    * verts_per_prim keeps this block from being flattened into selects. */
   nir_def *padded = vr, *isz = zero, *ipsz = zero;
   nir_push_if(b, instanced);
   {
      /* IDVS: the instances' position results in different cache lines
       * (mali_jm_cmd_draw_v7.c). */
      nir_def *vr_pad = nir_bcsel(b, idvs, nir_iand_imm(b, nir_iadd_imm(b, vr, 3), ~3u), vr);
      nir_def *p = padded_vertex_count(b, vr_pad);
      nir_def *vpp = ld32(b, cold, offsetof(struct mali_v7_draw_indirect_cold, verts_per_prim));
      nir_def *ppi = nir_udiv(b, nir_iadd(b, p, nir_iadd_imm(b, vpp, -1)), vpp);
      nir_def *ip = padded_vertex_count(b, nir_umax(b, ppi, nir_imm_int(b, 1)));
      nir_def *e0 = padded_enc(b, p), *e1 = padded_enc(b, ip);
      nir_pop_if(b, NULL);
      padded = nir_if_phi(b, p, vr);
      isz = nir_if_phi(b, e0, zero);
      ipsz = nir_if_phi(b, e1, zero);
   }

   /* The varying buffers: strides from the descriptors, sizes from the
    * counts, one heap allocation for all three (64-byte aligned each). */
   nir_def *vary = DI64(vary_bufs);
   nir_def *nverts = nir_umul_2x32_64(b, padded, inst);
   nir_def *stride[MALI_V7_VARY_BUF_COUNT], *size[MALI_V7_VARY_BUF_COUNT],
      *start[MALI_V7_VARY_BUF_COUNT];
   nir_def *total = nir_imm_int64(b, 0);
   for (unsigned i = 0; i < MALI_V7_VARY_BUF_COUNT; i++) {
      stride[i] = nir_load_push_constant(
         b, 1, 32,
         nir_imm_int(b, offsetof(struct mali_v7_draw_indirect_info, vary_stride) + 4 * i),
         .base = 0, .range = sizeof(struct mali_v7_draw_indirect_info));
      size[i] = nir_imul(b, nverts, nir_u2u64(b, stride[i]));
      start[i] = total;
      total = nir_iadd(b, total, nir_iand_imm(b, nir_iadd_imm(b, size[i], 63), ~63ll));
   }
   nir_def *heap_size = nir_u2u64(b, DI(heap_size));

   nir_variable *ok_var = nir_local_variable_create(b->impl, glsl_bool_type(), "ok");
   nir_variable *off_var = nir_local_variable_create(b->impl, glsl_uint_type(), "off");
   nir_store_var(b, ok_var, nir_imm_false(b), 1);
   nir_store_var(b, off_var, zero, 1);
   /* From memory, not FAU: on the G31 an atomic with its address in FAU faults
    * (INSTR_INVALID_ENC, 0x51). */
   nir_def *hdr = ld64(b, cold, offsetof(struct mali_v7_draw_indirect_cold, heap_hdr));
   nir_push_if(b, nir_iand(b, nir_inot(b, null), nir_uge(b, heap_size, total)));
   {
      nir_def *off = nir_global_atomic(b, 32, hdr, nir_u2u32(b, total),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_def *fits = nir_uge(b, heap_size, nir_iadd(b, nir_u2u64(b, off), total));
      nir_store_var(b, ok_var, fits, 1);
      nir_store_var(b, off_var, off, 1);
      nir_push_if(b, nir_inot(b, fits));
      st32(b, hdr, 4, nir_imm_int(b, 1));
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      /* A draw that cannot fit in the heap at all. */
      nir_push_if(b, nir_inot(b, null));
      st32(b, hdr, 4, nir_imm_int(b, 1));
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
   nir_def *ok = nir_load_var(b, ok_var);

   nir_def *vjob = DI64(vertex_job);
   nir_def *tjob = DI64(tiler_job);
   nir_def *has_tiler = nir_ine_imm(b, tjob, 0);
   nir_def *drop = nir_inot(b, ok);
#if PAN_ARCH >= 6
   nir_def *idvs_type = nir_imm_int(b, MALI_JOB_TYPE_INDEXED_VERTEX);
#else
   nir_def *idvs_type = nir_imm_int(b, MALI_JOB_TYPE_VERTEX); /* Midgard has no IDVS */
#endif
   set_job_type(b, vjob, drop,
                nir_bcsel(b, idvs, idvs_type, nir_imm_int(b, MALI_JOB_TYPE_VERTEX)));
   /* An Indexed Vertex job is both. */
   nir_def *separate_tiler = nir_iand(b, has_tiler, nir_inot(b, idvs));
   nir_push_if(b, separate_tiler);
   set_job_type(b, tjob, drop, nir_imm_int(b, MALI_JOB_TYPE_TILER));
   nir_pop_if(b, NULL);

   nir_push_if(b, ok);
   {
      nir_def *base = nir_iadd(b, DI64(heap_base), nir_u2u64(b, nir_load_var(b, off_var)));
      nir_def *ptr[MALI_V7_VARY_BUF_COUNT];
      for (unsigned i = 0; i < MALI_V7_VARY_BUF_COUNT; i++) {
         ptr[i] = nir_bcsel(b, nir_ine_imm(b, stride[i], 0), nir_iadd(b, base, start[i]),
                            nir_imm_int64(b, 0));
         const unsigned o = i * pan_size(ATTRIBUTE_BUFFER);
         st32(b, vary, o, nir_ior_imm(b, nir_unpack_64_2x32_split_x(b, ptr[i]),
                                      MALI_ATTRIBUTE_TYPE_1D));
         st32(b, vary, o + 4, nir_unpack_64_2x32_split_y(b, ptr[i]));
         st32(b, vary, o + 12, nir_u2u32(b, size[i]));
      }

      /* Invocations (mali_v7_pack_invocation, graphics): (1, vr, inst)
       * workgroups of one. */
      nir_def *s5 = ceil_log2(b, vr);
      nir_def *inv0 = nir_ior(b, nir_iadd_imm(b, vr, -1),
                              nir_ishl(b, nir_iadd_imm(b, inst, -1), s5));
      nir_def *zshift = nir_bcsel(b, instanced, s5, nir_imm_int(b, 32));
      nir_def *inv1 = nir_ior_imm(b, nir_ishl_imm(b, zshift, 22),
                                  (uint32_t)MALI_SPLIT_MIN_EFFICIENT << 28);
      const unsigned vinv = pan_section_offset(COMPUTE_JOB, INVOCATION);
      st32(b, vjob, vinv, inv0);
      st32(b, vjob, vinv + 4, inv1);

      /* The vertex shader's Draw: offset start. */
      nir_def *vdcd = nir_iadd(b, vjob, nir_u2u64(b, DI(vertex_draw)));
      st32(b, vdcd, 4, raw);

      nir_push_if(b, has_tiler);
      {
         nir_push_if(b, nir_inot(b, idvs));
         st32(b, tjob, pan_section_offset(TILER_JOB, INVOCATION), inv0);
         st32(b, tjob, pan_section_offset(TILER_JOB, INVOCATION) + 4, inv1);
         nir_pop_if(b, NULL);

         const unsigned tdcd = pan_section_offset(TILER_JOB, DRAW);
         st32(b, tjob, tdcd + 4, raw);
         st64(b, tjob, tdcd + 16, ptr[MALI_V7_VARY_BUF_POSITION]);

         const unsigned prim = pan_section_offset(TILER_JOB, PRIMITIVE);
         st32(b, tjob, prim + 12, nir_iadd_imm(b, idx_count, -1));
         if (indices) {
            st32(b, tjob, prim + 4, bvo);
            st64(b, tjob, prim + 16, indices);
         }
         nir_push_if(b, nir_ine_imm(b, DI(psiz), 0));
         st64(b, tjob, pan_section_offset(TILER_JOB, PRIMITIVE_SIZE), ptr[MALI_V7_VARY_BUF_PSIZ]);
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);

      /* The vertex shader's system values. */
      nir_def *fa = DI64(fau_first_vertex);
      nir_push_if(b, nir_ine_imm(b, fa, 0));
      st32(b, fa, 0, fv);
      nir_pop_if(b, NULL);
      nir_def *ra = DI64(fau_raw_offset);
      nir_push_if(b, nir_ine_imm(b, ra, 0));
      st32(b, ra, 0, raw);
      nir_pop_if(b, NULL);
      nir_def *ba = DI64(fau_base_instance);
      nir_push_if(b, nir_ine_imm(b, ba, 0));
      st32(b, ba, 0, finst);
      nir_pop_if(b, NULL);

      /* The instance-rate attributes' offsets (word 1 of the Attribute). */
      nir_variable *av = nir_local_variable_create(b->impl, glsl_uint_type(), "attr");
      nir_store_var(b, av, zero, 1);
      nir_def *num_attrs = DI(num_inst_attrs);
      nir_def *attribs = DI64(attribs);
      nir_push_loop(b);
      {
         nir_def *i = nir_load_var(b, av);
         nir_break_if(b, nir_uge(b, i, num_attrs));
         nir_def *e = nir_iadd(b, nir_iadd_imm(b, cold, offsetof(struct mali_v7_draw_indirect_cold,
                                                                  inst_attr)),
                               nir_u2u64(b, nir_imul_imm(b, i, 12)));
         nir_def *idx = ld32(b, e, 0);
         /* firstInstance x stride, less offset start x stride for an
          * instanced draw (emit_attributes in mali_jm_cmd_draw_v7.c). */
         nir_def *astride = ld32(b, e, 8);
         nir_def *back = nir_bcsel(b, instanced, nir_imul(b, raw, astride), zero);
         nir_def *off = nir_isub(b, nir_iadd(b, ld32(b, e, 4), nir_imul(b, finst, astride)), back);
         st32(b, nir_iadd(b, attribs, nir_u2u64(b, nir_imul_imm(b, idx, pan_size(ATTRIBUTE)))), 4,
              off);
         nir_store_var(b, av, nir_iadd_imm(b, i, 1), 1);
      }
      nir_pop_loop(b, NULL);

      /* An instanced draw: the Draws' instance sizes and the vertex bindings. */
      nir_push_if(b, instanced);
      {
         nir_def *vw0 = ld32(b, vdcd, 0);
         st32(b, vdcd, 0, nir_ior(b, nir_iand_imm(b, vw0, ~0x00ff0000u), nir_ishl_imm(b, isz, 16)));
         nir_push_if(b, has_tiler);
         {
            const unsigned tdcd = pan_section_offset(TILER_JOB, DRAW);
            nir_def *tw0 = ld32(b, tjob, tdcd);
            st32(b, tjob, tdcd, nir_ior(b, nir_iand_imm(b, tw0, 0xffff),
                                        nir_ior(b, nir_ishl_imm(b, isz, 16),
                                                nir_ishl_imm(b, ipsz, 24))));
         }
         nir_pop_if(b, NULL);

         nir_variable *iv = nir_local_variable_create(b->impl, glsl_uint_type(), "vb");
         nir_store_var(b, iv, zero, 1);
         nir_def *num_vbs = DI(num_vbs);
         nir_push_loop(b);
         {
            nir_def *i = nir_load_var(b, iv);
            nir_break_if(b, nir_uge(b, i, num_vbs));
            patch_vb(b, cold, i, padded);
            nir_store_var(b, iv, nir_iadd_imm(b, i, 1), 1);
         }
         nir_pop_loop(b, NULL);
#if PAN_ARCH == 5
         patch_v5_ids(b, padded);
#endif
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static nir_shader *
build_draw_indirect(struct mali_device *dev)
{
   nir_builder bb = patch_builder(dev, "mali_v7_draw_indirect", 1);
   nir_builder *b = &bb;
   nir_def *cmd = DI64(cmd);
   nir_def *count = ld32(b, cmd, offsetof(VkDrawIndirectCommand, vertexCount));
   nir_def *inst = ld32(b, cmd, offsetof(VkDrawIndirectCommand, instanceCount));
   nir_def *first = ld32(b, cmd, offsetof(VkDrawIndirectCommand, firstVertex));
   nir_def *finst = ld32(b, cmd, offsetof(VkDrawIndirectCommand, firstInstance));
   patch_draw(b, count, inst, first, count, NULL, NULL, first, finst, nir_imm_false(b));
   return b->shader;
}

static nir_shader *
build_draw_indexed_indirect(struct mali_device *dev, unsigned index_bits)
{
   nir_builder bb = patch_builder(dev, "mali_v7_draw_indexed_indirect", IND_SCAN_WG);
   nir_builder *b = &bb;
   nir_def *cmd = DI64(cmd);
   nir_def *count = ld32(b, cmd, offsetof(VkDrawIndexedIndirectCommand, indexCount));
   nir_def *inst = ld32(b, cmd, offsetof(VkDrawIndexedIndirectCommand, instanceCount));
   nir_def *first = ld32(b, cmd, offsetof(VkDrawIndexedIndirectCommand, firstIndex));
   nir_def *voff = ld32(b, cmd, offsetof(VkDrawIndexedIndirectCommand, vertexOffset));
   nir_def *finst = ld32(b, cmd, offsetof(VkDrawIndexedIndirectCommand, firstInstance));
   nir_def *ib_count = DI(ib_count);
   /* Indices past the end of the bound range are left out of the scan, as
    * on the CPU (index_range). */
   nir_def *n = nir_bcsel(b, nir_ult(b, first, ib_count),
                          nir_umin(b, count, nir_isub(b, ib_count, first)), nir_imm_int(b, 0));
   nir_def *restart = nir_ine_imm(b, DI(restart), 0);
   const uint32_t restart_index = (uint32_t)((1ull << index_bits) - 1);
   nir_def *ib = DI64(indices);
   nir_def *lid = nir_channel(b, nir_load_local_invocation_id(b), 0);

   nir_variable *iv = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_variable *mnv = nir_local_variable_create(b->impl, glsl_uint_type(), "mn");
   nir_variable *mxv = nir_local_variable_create(b->impl, glsl_uint_type(), "mx");
   nir_store_var(b, mnv, nir_imm_int(b, UINT32_MAX), 1);
   nir_store_var(b, mxv, nir_imm_int(b, 0), 1);

   /* The indices in [head, tail) are read four at a time at the alignment
    * a load of four needs (Bifrost splits a less aligned load); the at most
    * three on either side one at a time, by invocation 0. */
   const unsigned bytes = index_bits / 8;
   nir_def *start = nir_iadd(b, ib, nir_u2u64(b, nir_imul_imm(b, first, bytes)));
   nir_def *mis = nir_ushr_imm(b, nir_iand_imm(b, nir_u2u32(b, start), 4 * bytes - 1),
                               util_logbase2(bytes));
   nir_def *head = nir_umin(b, nir_iand_imm(b, nir_isub_imm(b, 4, mis), 3), n);
   nir_def *tail = nir_iadd(b, head, nir_iand_imm(b, nir_isub(b, n, head), ~3u));

   nir_push_if(b, nir_ieq_imm(b, lid, 0));
   for (unsigned part = 0; part < 2; part++) {
      nir_store_var(b, iv, part ? tail : nir_imm_int(b, 0), 1);
      nir_def *end = part ? n : head;
      nir_push_loop(b);
      {
         nir_def *i = nir_load_var(b, iv);
         nir_break_if(b, nir_uge(b, i, end));
         nir_def *addr = nir_iadd(b, start, nir_u2u64(b, nir_imul_imm(b, i, bytes)));
         nir_def *v = nir_u2u32(b, nir_load_global(b, 1, index_bits, addr, .align_mul = bytes));
         nir_def *skip = nir_iand(b, restart, nir_ieq_imm(b, v, restart_index));
         nir_def *mn = nir_load_var(b, mnv), *mx = nir_load_var(b, mxv);
         nir_store_var(b, mnv, nir_bcsel(b, skip, mn, nir_umin(b, mn, v)), 1);
         nir_store_var(b, mxv, nir_bcsel(b, skip, mx, nir_umax(b, mx, v)), 1);
         nir_store_var(b, iv, nir_iadd_imm(b, i, 1), 1);
      }
      nir_pop_loop(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_store_var(b, iv, nir_iadd(b, head, nir_ishl_imm(b, lid, 2)), 1);
   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, iv);
      nir_break_if(b, nir_uge(b, i, tail));
      nir_def *addr = nir_iadd(b, start, nir_u2u64(b, nir_imul_imm(b, i, bytes)));
      nir_def *v = nir_u2u32(b, nir_load_global(b, 4, index_bits, addr, .align_mul = 4 * bytes));
      nir_def *mn = nir_load_var(b, mnv), *mx = nir_load_var(b, mxv);
      for (unsigned c = 0; c < 4; c++) {
         nir_def *e = nir_channel(b, v, c);
         mn = nir_umin(b, mn, e);
         /* A restart index is the largest value: only the maximum can take it. */
         mx = nir_umax(b, mx, nir_bcsel(b, nir_iand(b, restart, nir_ieq_imm(b, e, restart_index)),
                                        nir_imm_int(b, 0), e));
      }
      nir_store_var(b, mnv, mn, 1);
      nir_store_var(b, mxv, mx, 1);
      nir_store_var(b, iv, nir_iadd_imm(b, i, 4 * IND_SCAN_WG), 1);
   }
   nir_pop_loop(b, NULL);

   /* In a register, not FAU: an atomic with its address in FAU faults on the
    * G31 (INSTR_INVALID_ENC, 0x51). */
   nir_def *mm = nir_iadd_imm(b, DI64(cold), offsetof(struct mali_v7_draw_indirect_cold, minmax));
   nir_global_atomic(b, 32, mm, nir_load_var(b, mnv), .atomic_op = nir_atomic_op_umin);
   nir_global_atomic(b, 32, nir_iadd_imm(b, mm, 4), nir_load_var(b, mxv),
                     .atomic_op = nir_atomic_op_umax);
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_global);

   nir_push_if(b, nir_ieq_imm(b, lid, 0));
   {
      /* Read back through the atomic unit, where the others wrote. */
      nir_def *mn = nir_global_atomic(b, 32, mm, nir_imm_int(b, UINT32_MAX),
                                      .atomic_op = nir_atomic_op_umin);
      nir_def *mx = nir_global_atomic(b, 32, nir_iadd_imm(b, mm, 4), nir_imm_int(b, 0),
                                      .atomic_op = nir_atomic_op_umax);
      nir_def *empty = nir_ior(b, nir_ieq_imm(b, n, 0), nir_ult(b, mx, mn));
      nir_def *vr = nir_iadd_imm(b, nir_isub(b, mx, mn), 1);
      nir_def *raw = nir_iadd(b, mn, voff);
      nir_def *indices = nir_iadd(b, ib, nir_u2u64(b, nir_imul_imm(b, first, index_bits / 8)));
      nir_def *bvo = nir_ineg(b, mn);
      patch_draw(b, vr, inst, raw, count, indices, bvo, voff, finst, empty);
   }
   nir_pop_if(b, NULL);
   return b->shader;
}

/* ---------------------------------------------------------------------- */
/* The dispatch patch                                                      */

#define DSI(f) INFO32(b, info, struct mali_v7_dispatch_indirect_info, f)
#define DSI64(f) INFO64(b, info, struct mali_v7_dispatch_indirect_info, f)

static nir_shader *
build_dispatch_indirect(struct mali_device *dev)
{
   nir_builder bb = patch_builder(dev, "mali_v7_dispatch_indirect", 1);
   nir_builder *b = &bb;
   nir_def *info = load_info(b);
   nir_def *cmd = DSI64(cmd);
   nir_def *g[3];
   for (unsigned i = 0; i < 3; i++)
      g[i] = ld32(b, cmd, 4 * i);
   nir_def *null = nir_ior(b, nir_ieq_imm(b, g[0], 0),
                           nir_ior(b, nir_ieq_imm(b, g[1], 0), nir_ieq_imm(b, g[2], 0)));
   nir_def *job = DSI64(job);
   set_job_type(b, job, null, nir_imm_int(b, MALI_JOB_TYPE_COMPUTE));
   nir_push_if(b, nir_inot(b, null));
   {
      /* mali_v7_pack_invocation without the graphics quirks: the split is
       * the workgroup X shift. */
      nir_def *shifts = DSI(shifts);
      nir_def *s3 = nir_iand_imm(b, nir_ushr_imm(b, shifts, 10), 63);
      nir_def *s4 = nir_iadd(b, s3, ceil_log2(b, g[0]));
      nir_def *s5 = nir_iadd(b, s4, ceil_log2(b, g[1]));
      nir_def *inv0 = nir_ior(b, DSI(local_packed),
                              nir_ior(b, nir_ishl(b, nir_iadd_imm(b, g[0], -1), s3),
                                      nir_ior(b, nir_ishl(b, nir_iadd_imm(b, g[1], -1), s4),
                                              nir_ishl(b, nir_iadd_imm(b, g[2], -1), s5))));
      nir_def *inv1 = nir_ior(b, nir_iand_imm(b, shifts, 0xffff),
                              nir_ior(b, nir_ishl_imm(b, s4, 16),
                                      nir_ior(b, nir_ishl_imm(b, s5, 22), nir_ishl_imm(b, s3, 28))));
      const unsigned inv = pan_section_offset(COMPUTE_JOB, INVOCATION);
      st32(b, job, inv, inv0);
      st32(b, job, inv + 4, inv1);
      for (unsigned i = 0; i < 3; i++) {
         nir_def *a = ld64(b, info, offsetof(struct mali_v7_dispatch_indirect_info, fau_groups) + 8 * i);
         nir_push_if(b, nir_ine_imm(b, a, 0));
         st32(b, a, 0, g[i]);
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);
   return b->shader;
}

/* ---------------------------------------------------------------------- */
/* Shaders, jobs                                                           */

const struct mali_shader *
mali_v7_indirect_shader(struct mali_cmd_buffer *cmd, enum mali_meta_shader m)
{
   struct mali_device *dev = cmd->dev;

   simple_mtx_lock(&dev->meta_lock);
   struct mali_shader *s = dev->meta[m];
   if (!s) {
      nir_shader *nir;
      switch (m) {
      case MALI_META_V7_DRAW_INDIRECT: nir = build_draw_indirect(dev); break;
      case MALI_META_V7_DRAW_INDEXED_INDIRECT_8: nir = build_draw_indexed_indirect(dev, 8); break;
      case MALI_META_V7_DRAW_INDEXED_INDIRECT_16: nir = build_draw_indexed_indirect(dev, 16); break;
      case MALI_META_V7_DRAW_INDEXED_INDIRECT_32: nir = build_draw_indexed_indirect(dev, 32); break;
      default: nir = build_dispatch_indirect(dev); break;
      }
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      MALI_PER_ARCH(shader_preprocess)(dev, nir);

      const struct vk_pipeline_robustness_state rs = {
         .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
         .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
         .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
         .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      };
      const struct mali_shader_compile_info ci = {
         .nir = nir,
         .rs = &rs,
      };
      blake3_hash key;
      struct mesa_blake3 h;
      _mesa_blake3_init(&h);
      _mesa_blake3_update(&h, "mali-v7-indirect-3", 18);
      _mesa_blake3_update(&h, &m, sizeof(m));
      _mesa_blake3_final(&h, key);

      if (MALI_PER_ARCH(shader_compile)(dev, &ci, key, &s) != VK_SUCCESS)
         s = NULL;
      dev->meta[m] = s;
   }
   simple_mtx_unlock(&dev->meta_lock);

   if (!s)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return s;
}

bool
mali_v7_indirect_job(struct mali_cmd_buffer *cmd, struct mali_jm_chain *c,
                     const struct mali_shader *cs, const void *push, uint32_t push_size,
                     bool barrier, uint16_t dep1, uint16_t *index)
{
   const struct mali_thread_props tp = mali_thread_props(cmd->dev);
   const uint32_t base[3] = {0, 0, 0};
   const uint32_t groups[3] = {1, 1, 1};
   struct mali_v7_desc_tables tables;
   if (!mali_v7_desc_prepare(cmd, cs, NULL, true, &tables))
      return false;
   const uint64_t fau =
      mali_compute_fau(cmd, cs, &tables, push, push_size, base, groups) & BITFIELD64_MASK(56);
   const uint64_t tsd = mali_compute_tsd(cmd, cs, &tp, groups);
   if (vk_command_buffer_has_error(&cmd->vk) || !tsd || (cs->fau.total_count && !fau))
      return false;
#if PAN_ARCH == 5
   mali_v5_fau_ubo(cs, &tables, fau);
#endif

   struct mali_ptr job =
      mali_jm_cmd_add_job(cmd, c, MALI_JOB_TYPE_COMPUTE, pan_size(COMPUTE_JOB), barrier, dep1);
   if (!job.cpu)
      return false;
   *index = c->index;

   mali_v7_compute_invocation(pan_section_ptr(job.cpu, COMPUTE_JOB, INVOCATION),
                              cs->cs.local_size, groups);
   pan_section_pack(job.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = mali_v7_compute_task_split(cs->cs.local_size);
   }
   pan_section_pack(job.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = cs->spd[MALI_SPD_MAIN];
      cfg.thread_storage = tsd;
      cfg.push_uniforms = fau;
      cfg.uniform_buffers = tables.tables[MALI_V7_DESC_TABLE_UBO];
   }
   /* Suppress Prefetch (header word 4 bit 11): the reset leaves word 4
    * alone (link_job notes only the first 16 bytes). */
   uint32_t *w4 = (uint32_t *)job.cpu + 4;
   struct mali_job_header_packed sp;
   pan_pack_nodefaults(&sp, JOB_HEADER, h) {
      h.suppress_prefetch = true;
   }
   *w4 |= sp.opaque[4];
   return true;
}

uint64_t
mali_v7_fau_sysval_addr(const struct mali_shader *s, uint64_t block, unsigned off)
{
   const unsigned w = off / MALI_FAU_WORD_SIZE;
   if (!block || !BITSET_TEST(s->fau.used_sysvals, w))
      return 0;
   unsigned rank = 0;
   for (unsigned i = 0; i < w; i++)
      rank += BITSET_TEST(s->fau.used_sysvals, i);
   return block + rank * MALI_FAU_WORD_SIZE + off % MALI_FAU_WORD_SIZE;
}

bool
mali_v7_indirect_heap(struct mali_cmd_buffer *cmd, struct mali_v7_draw_indirect_info *info)
{
   struct mali_device *dev = cmd->dev;
   if (!cmd->jm.ind_heap.hdr_cpu) {
      uint32_t size = p_atomic_read(&dev->v7_indirect_heap_size);
      if (!size)
         size = IND_HEAP_DEFAULT;
      struct mali_ptr hdr = mali_cmd_alloc(cmd, 16, 16);
      struct mali_ptr base = mali_cmd_alloc(cmd, size, 64);
      if (!hdr.cpu || !base.cpu)
         return false;
      memset(hdr.cpu, 0, 16);
      /* The counter and the overflow flag start at zero on every run. */
      mali_jm_cmd_note_reset(cmd, hdr.cpu, NULL, 8);
      cmd->jm.ind_heap.hdr_cpu = hdr.cpu;
      cmd->jm.ind_heap.hdr_gpu = hdr.gpu;
      cmd->jm.ind_heap.base = base.gpu;
      cmd->jm.ind_heap.size = size;
   }
   info->heap_hdr = cmd->jm.ind_heap.hdr_gpu;
   info->heap_base = cmd->jm.ind_heap.base;
   info->heap_size = cmd->jm.ind_heap.size;
   return true;
}

void
mali_v7_indirect_heap_check(struct mali_cmd_buffer *cmd)
{
   struct mali_device *dev = cmd->dev;
   volatile uint32_t *hdr = cmd->jm.ind_heap.hdr_cpu;
   if (hdr && hdr[1]) {
      const uint32_t size = cmd->jm.ind_heap.size;
      const uint32_t next = MIN2(size * 2, IND_HEAP_MAX);
      if (next > p_atomic_read(&dev->v7_indirect_heap_size)) {
         p_atomic_set(&dev->v7_indirect_heap_size, next);
         mesa_logw("malisx2: the indirect draws' varying heap (%u KiB) ran out, draws were "
                   "dropped; command buffers recorded from now on get %u KiB",
                   size >> 10, next >> 10);
      }
   }
   memset(&cmd->jm.ind_heap, 0, sizeof(cmd->jm.ind_heap));
}
