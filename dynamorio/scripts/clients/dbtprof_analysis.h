// SPDX-License-Identifier: MIT
/* Static FLOP and byte counts for one decoded AArch64 instruction.
 *
 * Shared by the client (dbtprof.c) and the standalone checker
 * (scripts/tests/analyze_words.c, linked with libdrdecode), so the rules the checker tests
 * are the rules the client runs. The definitions are framework/docs/flop-policy.md.
 *
 * Not covered: SVE and SME (DynamoRIO cannot run streaming-mode code on this machine, and
 * the M4 has no non-streaming SVE), MOPS cpy and set (the M4 has no FEAT_MOPS), and MTE
 * tag stores (no FEAT_MTE).
 */
#ifndef DBTPROF_ANALYSIS_H
#define DBTPROF_ANALYSIS_H

#include "dr_api.h"
#include <string.h>

typedef struct {
    uint flops64, flops32, flops16; /* bucketed by the destination element size */
    bool fp_arith;                  /* a counted floating-point arithmetic instruction */
    uint ld_bytes, st_bytes;
    uint loads, stores;
} dbtp_cost_t;

/* Bytes one DC ZVA zeroes: 4 << DCZID_EL0.BS, or 0 when DCZID_EL0.DZP prohibits it. */
static uint dbtp_zva_bytes;

static void
dbtp_analysis_init(void)
{
    uint64 dczid;
    __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));
    dbtp_zva_bytes = (dczid & 0x10) != 0 ? 0 : 4u << (dczid & 0xf);
}

enum { DBTP_RULE_NONE, DBTP_RULE_LANES, DBTP_RULE_OUT32 };

/* How an opcode is counted. DBTP_RULE_LANES: per lane of the destination, with the element
 * size from the arrangement operand. DBTP_RULE_OUT32: per 32-bit output lane (widening
 * multiply-adds, dot products and matrix multiplies, whose sources are narrower). */
static int
dbtp_fp_rule(int opc, uint *per)
{
    switch (opc) {
    case OP_fadd:
    case OP_fsub:
    case OP_fmul:
    case OP_fnmul:
    case OP_fdiv:
    case OP_fsqrt:
    case OP_fabd:
    case OP_fmulx: /* a multiply; not listed in the policy table, counted 1 like Frida */
    case OP_faddp: /* per output lane */
    case OP_fcadd:
        *per = 1;
        return DBTP_RULE_LANES;
    case OP_fmadd:
    case OP_fmsub:
    case OP_fnmadd:
    case OP_fnmsub:
    case OP_fmla:
    case OP_fmls:
    case OP_frecps:  /* Newton step, fused multiply-subtract: 2 (policy decision) */
    case OP_frsqrts:
    case OP_fcmla:
        *per = 2;
        return DBTP_RULE_LANES;
    case OP_fmlal:
    case OP_fmlal2:
    case OP_fmlsl:
    case OP_fmlsl2:
    case OP_bfmlalb:
    case OP_bfmlalt:
        *per = 2;
        return DBTP_RULE_OUT32;
    case OP_bfdot: /* 2 products per output lane, 2 FLOPs each */
        *per = 4;
        return DBTP_RULE_OUT32;
    case OP_bfmmla: /* 4 products per output lane */
        *per = 8;
        return DBTP_RULE_OUT32;
    default: *per = 0; return DBTP_RULE_NONE;
    }
}

/* Lanes and element bytes of the destination. Vector forms carry the element size as the
 * last immediate source (0=b, 1=h, 2=s, 3=d); the scalar fmadd family has none. */
static void
dbtp_fp_shape(instr_t *in, uint *lanes, uint *esize)
{
    opnd_t dst = instr_get_dst(in, 0);
    int opc = instr_get_opcode(in);
    uint dbytes = opnd_is_reg(dst) ? opnd_size_in_bytes(reg_get_size(opnd_get_reg(dst))) : 8;
    int last = instr_num_srcs(in) - 1;
    if (last >= 0 && opnd_is_immed_int(instr_get_src(in, last)) && opc != OP_fmadd &&
        opc != OP_fmsub && opc != OP_fnmadd && opc != OP_fnmsub) {
        int code = (int)opnd_get_immed_int(instr_get_src(in, last));
        uint eb = code >= 0 && code <= 3 ? (1u << code) : dbytes;
        *esize = eb;
        *lanes = dbytes / eb > 0 ? dbytes / eb : 1;
    } else {
        *esize = dbytes;
        *lanes = 1;
    }
}

/* FP forms this DynamoRIO build decodes as OP_xx (found with scripts/tests/check_analysis.py).
 * Returns FLOPs and sets the element size. The masks are checked against clang's assembler by
 * the matching lines of scripts/tests/policy_words.s:
 *  - Advanced SIMD scalar x indexed element, half precision (size=00):
 *    01 U 11111 00 L M Rm opcode H 0 Rn Rd; fmla/fmls h0, h1, v2.h[i], fmul/fmulx h.
 *  - FCMLA and FCADD (vector) on .2d (Q=1, size=11): 0 1 1 01110 11 0 Rm 110 rot 1 Rn Rd and
 *    0 1 1 01110 11 0 Rm 111 rot 0 1 Rn Rd. */
static uint
dbtp_raw_flops(uint w, uint *esize)
{
    if ((w & 0xdfc00400) == 0x5f000000) {
        uint u = (w >> 29) & 1, opcode = (w >> 12) & 0xf;
        *esize = 2;
        if (u == 0 && (opcode == 0x1 || opcode == 0x5))
            return 2; /* fmla, fmls */
        if (opcode == 0x9)
            return 1; /* fmul (U=0), fmulx (U=1) */
        return 0;
    }
    *esize = 8;
    if ((w & 0xffe0e400) == 0x6ec0c400)
        return 2 * 2; /* fcmla .2d: 2 lanes, 2 each */
    if ((w & 0xffe0ec00) == 0x6ec0e400)
        return 2; /* fcadd .2d: 2 lanes, 1 each */
    return 0;
}

static void
dbtp_add_flops(dbtp_cost_t *c, uint flops, uint esize)
{
    if (flops == 0)
        return;
    if (esize == 8)
        c->flops64 += flops;
    else if (esize == 4)
        c->flops32 += flops;
    else if (esize == 2)
        c->flops16 += flops;
    else
        return;
    c->fp_arith = true;
}

static bool
dbtp_cache_maintenance(int opc)
{
    switch (opc) {
    case OP_dc_cisw:
    case OP_dc_civac:
    case OP_dc_csw:
    case OP_dc_cvac:
    case OP_dc_cvadp:
    case OP_dc_cvap:
    case OP_dc_cvau:
    case OP_dc_isw:
    case OP_dc_ivac:
    case OP_dc_gva: /* MTE tags only */
    case OP_ic_iallu:
    case OP_ic_ialluis:
    case OP_ic_ivau: return true;
    default: return false;
    }
}

/* raw is the instruction word, used only for encodings DynamoRIO does not decode. */
static void
dbtp_analyze(instr_t *in, uint raw, dbtp_cost_t *c)
{
    memset(c, 0, sizeof(*c));
    int opc = instr_get_opcode(in);
    uint per;
    int rule = dbtp_fp_rule(opc, &per);
    if (rule != DBTP_RULE_NONE && instr_num_dsts(in) > 0) {
        uint lanes, esize;
        if (rule == DBTP_RULE_LANES) {
            dbtp_fp_shape(in, &lanes, &esize);
        } else {
            opnd_t dst = instr_get_dst(in, 0);
            uint dbytes =
                opnd_is_reg(dst) ? opnd_size_in_bytes(reg_get_size(opnd_get_reg(dst))) : 0;
            esize = 4;
            lanes = dbytes / 4;
        }
        dbtp_add_flops(c, lanes * per, esize);
    } else if (opc == OP_xx) {
        uint esize = 0, flops = dbtp_raw_flops(raw, &esize);
        dbtp_add_flops(c, flops, esize);
    }

    if (opc == OP_prfm || opc == OP_prfum || dbtp_cache_maintenance(opc))
        return;
    if (opc == OP_dc_zva || opc == OP_dc_gzva) {
        /* DynamoRIO gives the operand 1 byte; the instruction zeroes one block. */
        c->st_bytes += dbtp_zva_bytes;
        c->stores++;
        return;
    }
    if (instr_reads_memory(in)) {
        for (int s = 0; s < instr_num_srcs(in); s++) {
            opnd_t o = instr_get_src(in, s);
            if (opnd_is_memory_reference(o)) {
                c->ld_bytes += opnd_size_in_bytes(opnd_get_size(o));
                c->loads++;
            }
        }
    }
    if (instr_writes_memory(in)) {
        for (int d = 0; d < instr_num_dsts(in); d++) {
            opnd_t o = instr_get_dst(in, d);
            if (opnd_is_memory_reference(o)) {
                c->st_bytes += opnd_size_in_bytes(opnd_get_size(o));
                c->stores++;
            }
        }
    }
}

#endif
