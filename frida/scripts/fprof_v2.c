// SPDX-License-Identifier: MIT
/*
 * fprof: a small evaluation agent built on the source-built frida-gum devkit.
 * The only client source since 2026-11-29 (plan S3): fprof.c was merged into
 * this file; build with build-fprof-v2.sh, which makes fprof_v2.dylib.
 *
 * Injected with DYLD_INSERT_LIBRARIES (no frida-server, no task_for_pid).
 * Modes (FPROF_MODE):
 *   stalker   (default) follow main() and every thread it creates with Stalker;
 *             a transformer classifies each instruction once per block (Capstone
 *             operand detail via the iterator), and one callout per block counts
 *             its executions. Per-block static stats x execution count = dynamic
 *             counts: blocks, calls, instruction mix, FLOPs, bytes.
 *             FPROF_JSON=<file> also writes the full report as JSON.
 *             FPROF_CALLPATHS=<file> also keeps a call stack per thread and
 *             writes the call tree and the ordered calls and returns as
 *             dbtp.callpaths/1 JSON (FPROF_CALL_EVENTS=<n> events per
 *             thread at most, default 2,000,000).
 *   intercept Interceptor-only call counting of FPROF_FUNCS (comma list).
 *   metal     Interceptor hooks on Metal ObjC methods (compute dispatches,
 *             pipeline creation) with CPU backtraces, as a text log.
 *   metal2    Metal capture written as dbtp.capture/2 JSON (FPROF_CAPTURE_JSON).
 *   disasm    static decode with the same classifier (FPROF_FUNCS,
 *             FPROF_DISASM_AT, FPROF_CENSUS; FPROF_DISASM_DETAIL=1 prints
 *             Capstone's operand detail; FPROF_CLASSIFY_DUMP=<file>).
 *   none      do nothing except run main (to measure injection overhead).
 * FPROF_PY=1 adds CPython 3.13+ attribution using _PyRuntime debug offsets.
 * FPROF_OUT=<file> writes the report there (default stderr).
 *
 * This is glue for evaluating Frida; it is not a new translator.
 */
#include "frida-gum.h"

#include <ctype.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <objc/message.h>
#include <objc/runtime.h>
/* NSUInteger: Foundation uses unsigned long on 64-bit */
#ifndef NSUInteger
typedef unsigned long NSUInteger;
#endif
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <Block.h>
#include <CommonCrypto/CommonDigest.h>
#include <mach-o/dyld.h>
#include <mach-o/dyld_images.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <crt_externs.h>

extern char * __cxa_demangle (const char * mangled, char * buf, size_t * n,
    int * status);

/* ------------------------------------------------------------------ */
/* Instruction classes                                                 */
/* ------------------------------------------------------------------ */
enum { C_INT, C_BRANCH, C_LOAD, C_STORE, C_FP, C_SIMD, C_SVESME, C_SYS, C_N };
static const char * cls_names[C_N] = { "int", "branch", "load", "store",
    "fp_scalar", "simd_vec", "sve_sme", "system" };

typedef struct {
  guint64 exec;              /* dynamic: times the block ran */
  GumAddress start;
  guint32 n_insn;
  guint32 n_cls[C_N];
  guint32 flops_dp, flops_sp, flops_hp;  /* per execution */
  guint32 ld, st;            /* bytes per execution */
  guint32 n_fp_arith;        /* FP arithmetic instructions */
  guint32 n_smeop;           /* SME/SVE instructions (any class) */
  guint32 n_fmopa;
  guint16 n_mn;
  guint16 * mn;              /* interned mnemonic ids */
  GumAddress bl_target;      /* static BL target, 0 if none */
  GumAddress b_target;       /* static B, B.cond, CBZ/CBNZ, TBZ/TBNZ target, 0 if none */
  guint64 taken;             /* TERM_BCOND: times the branch went to b_target */
  guint8 term;               /* last instruction: TERM_* (call paths) */
  guint8 br_reg;             /* TERM_BR: the target register (29 fp, 30 lr) */
  volatile gint tail;        /* b_target is another function's start: 0 unknown, 1 yes, 2 no */
  guint8 tail_report;        /* the report's own decision (dump time): 1 yes, 2 no */
  GumAddress term_addr;      /* address of the last instruction */
} Block;

/* Call paths (FPROF_CALLPATHS): what the block's last instruction does.
 * TERM_B is an unconditional B imm, TERM_BCOND a B.cond, BC.cond, CBZ/CBNZ
 * or TBZ/TBNZ (static target b_target), TERM_BR a BR or BRAA/BRAB/BRAAZ/
 * BRABZ outside a Mach-O stub (register target, seen by the on_br callout). */
enum { TERM_NONE = 0, TERM_CALL, TERM_RET, TERM_B, TERM_BCOND, TERM_BR };

/* One (BR block, target) pair: how often the BR went there, and whether the
 * target is the start of another function (the tail-call rule) */
typedef struct {
  Block * block;
  GumAddress target;
  guint64 n;
  volatile gint tail;        /* run-time test: 0 not made, 1 tail call, 2 not */
  guint8 tail_report;        /* the report's decision: 1 tail call, 2 not */
} BrTarget;
static GMutex g_br_lock;
static GHashTable * g_br;      /* BrTarget (key and value) */
static pthread_key_t g_prev_tls;  /* block that ran last on this thread */

static gboolean g_cp_on = FALSE;
static void cp_on_block (Block * b);
static void cp_on_blr (GumAddress target);
static void cp_on_br (BrTarget * e);
static GumAddress resolve_stub (GumAddress t);

static GMutex g_lock;
static GPtrArray * g_blocks;
static GHashTable * g_mn_ids;   /* char* -> id+1 */
static GPtrArray * g_mn_names;
static GHashTable * g_blr;      /* target -> count (indirect calls) */
static GumStalker * g_stalker;
static GumStalkerTransformer * g_transformer;
static GumInterceptor * g_interceptor;
static guint g_svl_bytes = 64;
static FILE * g_out;
static gboolean g_dumped = FALSE;
static gboolean g_follow_threads = TRUE;
static volatile gint g_threads_followed = 0;
static guint64 g_t0, g_t1;
static const char * g_mode = "stalker";
static gboolean g_py = FALSE;
static volatile GumAddress g_compiling;    /* block being compiled */
static volatile GumAddress g_last_compiled;

static guint16
intern_mn (const char * m)
{
  gpointer v = g_hash_table_lookup (g_mn_ids, m);
  if (v != NULL)
    return GPOINTER_TO_UINT (v) - 1;
  guint id = g_mn_names->len;
  char * dup = g_strdup (m);
  g_ptr_array_add (g_mn_names, dup);
  g_hash_table_insert (g_mn_ids, dup, GUINT_TO_POINTER (id + 1));
  return id;
}

/* ------------------------------------------------------------------ */
/* Operands from Capstone's structured detail (cs_arm64_op)            */
/* ------------------------------------------------------------------ */
/* Register kind, number and vector shape come from the operand's register
 * enum and arrangement (vas, vector_index), not from op_str. Capstone 5
 * leaves vas unset for most SVE/SME Z operands and for the whole ZA array;
 * only their element-size suffix (".s") is read from op_str (z_elem_text). */
typedef struct {
  char kind;      /* x w v q d s h b z p a(za) or 0 */
  int lanes;      /* vector lanes (1 for scalar or element form) */
  int elem;       /* element bytes, 0 if unknown */
  int bytes;      /* register bytes as data */
  int num;        /* register number (x29 = fp, x30 = lr, 31 = zr/sp) */
  gboolean arranged;      /* NEON register with an arrangement or element */
  gboolean element_form;  /* v2.s[1], {v0.s}[1] */
} Reg;

static int
elem_of (char t)
{
  switch (t)
  {
    case 'b': return 1;
    case 'h': return 2;
    case 's': return 4;
    case 'd': return 8;
    case 'q': return 16;
    default: return 0;
  }
}

static int
vas_shape (arm64_vas v, int * lanes)
{
  switch (v)
  {
    case ARM64_VAS_16B: *lanes = 16; return 1;
    case ARM64_VAS_8B:  *lanes = 8;  return 1;
    case ARM64_VAS_4B:  *lanes = 4;  return 1;
    case ARM64_VAS_1B:  *lanes = 1;  return 1;
    case ARM64_VAS_8H:  *lanes = 8;  return 2;
    case ARM64_VAS_4H:  *lanes = 4;  return 2;
    case ARM64_VAS_2H:  *lanes = 2;  return 2;
    case ARM64_VAS_1H:  *lanes = 1;  return 2;
    case ARM64_VAS_4S:  *lanes = 4;  return 4;
    case ARM64_VAS_2S:  *lanes = 2;  return 4;
    case ARM64_VAS_1S:  *lanes = 1;  return 4;
    case ARM64_VAS_2D:  *lanes = 2;  return 8;
    case ARM64_VAS_1D:  *lanes = 1;  return 8;
    case ARM64_VAS_1Q:  *lanes = 1;  return 16;
    default:            *lanes = 0;  return 0;
  }
}

/* Element size of the n-th (0-based) mention of register <pfx><num> in
 * op_str, from its ".b/.h/.s/.d/.q" suffix; 0 if it has none. pfx 'a'
 * means the ZA array ("za.s[...]"). */
static int
op_str_elem (const char * ops, char pfx, int num, int n)
{
  char want[8];
  if (pfx == 'a')
    g_strlcpy (want, "za", sizeof (want));
  else
    g_snprintf (want, sizeof (want), "%c%d", pfx, num);
  size_t wl = strlen (want);
  for (const char * p = ops; (p = strstr (p, want)) != NULL; p += wl)
  {
    if (p != ops && (isalnum ((unsigned char) p[-1]) || p[-1] == '_'))
      continue;
    if (isdigit ((unsigned char) p[wl]))
      continue;   /* z1 must not match z12 */
    if (n-- > 0)
      continue;
    return p[wl] == '.' ? elem_of (p[wl + 1]) : 0;
  }
  return 0;
}

/* Fills r from operand k (a register or an SME tile/array operand). */
static gboolean
reg_from_op (const cs_insn * insn, int k, Reg * r)
{
  const cs_arm64 * d = &insn->detail->arm64;
  memset (r, 0, sizeof (*r));
  if (k < 0 || k >= d->op_count)
    return FALSE;
  const cs_arm64_op * op = &d->operands[k];
  arm64_reg reg;
  if (op->type == ARM64_OP_REG)
    reg = op->reg;
  else if (op->type == ARM64_OP_SME_INDEX)
    reg = op->sme_index.reg;
  else
    return FALSE;
  int lanes = 0;
  r->lanes = 1;
  if (reg >= ARM64_REG_X0 && reg <= ARM64_REG_X28)
  { r->kind = 'x'; r->num = reg - ARM64_REG_X0; r->elem = r->bytes = 8; }
  else if (reg == ARM64_REG_FP || reg == ARM64_REG_LR || reg == ARM64_REG_XZR ||
      reg == ARM64_REG_SP)
  {
    r->kind = 'x'; r->elem = r->bytes = 8;
    r->num = reg == ARM64_REG_FP ? 29 : reg == ARM64_REG_LR ? 30 : 31;
  }
  else if (reg >= ARM64_REG_W0 && reg <= ARM64_REG_W30)
  { r->kind = 'w'; r->num = reg - ARM64_REG_W0; r->elem = r->bytes = 4; }
  else if (reg == ARM64_REG_WZR || reg == ARM64_REG_WSP)
  { r->kind = 'w'; r->num = 31; r->elem = r->bytes = 4; }
  else if (reg >= ARM64_REG_B0 && reg <= ARM64_REG_B31)
  { r->kind = 'b'; r->num = reg - ARM64_REG_B0; r->elem = r->bytes = 1; }
  else if (reg >= ARM64_REG_H0 && reg <= ARM64_REG_H31)
  { r->kind = 'h'; r->num = reg - ARM64_REG_H0; r->elem = r->bytes = 2; }
  else if (reg >= ARM64_REG_S0 && reg <= ARM64_REG_S31)
  { r->kind = 's'; r->num = reg - ARM64_REG_S0; r->elem = r->bytes = 4; }
  else if (reg >= ARM64_REG_D0 && reg <= ARM64_REG_D31)
  { r->kind = 'd'; r->num = reg - ARM64_REG_D0; r->elem = r->bytes = 8; }
  else if (reg >= ARM64_REG_Q0 && reg <= ARM64_REG_Q31)
  { r->kind = 'q'; r->num = reg - ARM64_REG_Q0; r->elem = r->bytes = 16; }
  else if (reg >= ARM64_REG_V0 && reg <= ARM64_REG_V31)
  {
    r->kind = 'v';
    r->num = reg - ARM64_REG_V0;
    r->elem = vas_shape (op->vas, &lanes);
    if (r->elem == 0 && op->vector_index >= 0)
    {
      /* Capstone 5 gives some element operands (fmul d0, d1, v0.d[0];
       * mov w6, v0.s[0]) a vector_index but no vas */
      int n = 0;
      for (int j = 0; j < k; j++)
        if (d->operands[j].type == ARM64_OP_REG && d->operands[j].reg == reg)
          n++;
      r->elem = op_str_elem (insn->op_str, 'v', r->num, n);
      lanes = 1;
    }
    if (r->elem == 0)
    {
      r->elem = r->bytes = 16;
    }
    else
    {
      r->arranged = TRUE;
      if (op->vector_index >= 0 || lanes == 1)
      {
        r->element_form = TRUE;
        r->bytes = r->elem;
      }
      else
      {
        r->lanes = lanes;
        r->bytes = lanes * r->elem;
      }
    }
  }
  else if (reg >= ARM64_REG_Z0 && reg <= ARM64_REG_Z31)
  {
    r->kind = 'z';
    r->num = reg - ARM64_REG_Z0;
    r->elem = vas_shape (op->vas, &lanes);
    if (r->elem == 0)
    {
      int n = 0;   /* which mention of this register is operand k */
      for (int j = 0; j < k; j++)
        if (d->operands[j].type == ARM64_OP_REG && d->operands[j].reg == reg)
          n++;
      r->elem = op_str_elem (insn->op_str, 'z', r->num, n);
    }
    if (r->elem == 0)
      r->elem = 16;   /* no suffix: the whole register (ldr z0, mov z0.d) */
    r->lanes = g_svl_bytes / r->elem;
    r->bytes = g_svl_bytes;
  }
  else if (reg >= ARM64_REG_P0 && reg <= ARM64_REG_P15)
  {
    r->kind = 'p'; r->num = reg - ARM64_REG_P0;
    r->lanes = 0; r->bytes = g_svl_bytes / 8;
  }
  else if (reg == ARM64_REG_ZA || (reg >= ARM64_REG_ZAB0 && reg <= ARM64_REG_ZAS3))
  {
    r->kind = 'a';
    if (reg == ARM64_REG_ZAB0) r->elem = 1;
    else if (reg >= ARM64_REG_ZAD0 && reg <= ARM64_REG_ZAD7) r->elem = 8;
    else if (reg >= ARM64_REG_ZAH0 && reg <= ARM64_REG_ZAH1) r->elem = 2;
    else if (reg >= ARM64_REG_ZAQ0 && reg <= ARM64_REG_ZAQ15) r->elem = 16;
    else if (reg >= ARM64_REG_ZAS0 && reg <= ARM64_REG_ZAS3) r->elem = 4;
    else r->elem = op_str_elem (insn->op_str, 'a', 0, 0);
    if (r->elem == 0)
      r->elem = 1;    /* ldr za[w12, 0]: one byte-vector slice */
    r->lanes = g_svl_bytes / r->elem;
    r->bytes = g_svl_bytes;
  }
  else
  {
    return FALSE;
  }
  return TRUE;
}

static gboolean
has_prefix (const char * s, const char * p)
{
  return strncmp (s, p, strlen (p)) == 0;
}

static gboolean
str_in (const char * s, const char * const * set)
{
  for (; *set != NULL; set++)
    if (strcmp (s, *set) == 0)
      return TRUE;
  return FALSE;
}

/* FLOP rules follow framework/docs/flop-policy.md (2026-11-29). */
static const char * const fma_set[] = { "fmla", "fmls", "fmadd", "fmsub",
    "fnmadd", "fnmsub", "fmlal", "fmlal2", "fmlsl", "fmlsl2", "frecps",
    "frsqrts", "fmad", "fmsb", "fnmla", "fnmls", "fnmad", "fnmsb", "bfmla",
    "bfmls", "fcmla",
    /* SVE2 / BF16 widening multiply-add: 2 per output lane */
    "fmlalb", "fmlalt", "fmlslb", "fmlslt", "bfmlalb", "bfmlalt", "bfmlslb",
    "bfmlslt", NULL };
static const char * const fop_set[] = { "fadd", "fsub", "fmul", "fdiv",
    "fsqrt", "fnmul", "fabd", "fmulx", "faddp", "fsubr", "fdivr", "fadda",
    "bfadd", "bfsub", "bfmul", "fscale", "fcadd", NULL };
/* dot products: 2 per product, products per output lane = out elem / in elem */
static const char * const dot_set[] = { "bfdot", "fdot", NULL };
/* matrix multiply-accumulate: 2 per product, K products per output element */
static const char * const mmla_set[] = { "bfmmla", "fmmla", NULL };
static guint g_dczva_bytes = 64;   /* 4 << DCZID_EL0.BS, read at init */
static const char * const outer_set[] = { "fmopa", "fmops", "bfmopa",
    "bfmops", NULL };
static const char * const atomic_prefixes[] = { "ldadd", "ldclr", "ldeor",
    "ldset", "ldsmax", "ldsmin", "ldumax", "ldumin", "swp", "cas", "stadd",
    "stclr", "steor", "stset", "stsmax", "stsmin", "stumax", "stumin", NULL };
static const char * const branch_set[] = { "b", "bl", "br", "blr", "ret",
    "cbz", "cbnz", "tbz", "tbnz", "braa", "brab", "blraa", "blrab", "braaz",
    "brabz", "blraaz", "blrabz", "retaa", "retab", "eret", "bc", NULL };
static const char * const sys_set[] = { "mrs", "msr", "hint", "nop", "isb",
    "dmb", "dsb", "svc", "brk", "yield", "wfe", "wfi", "sev", "sevl", "clrex",
    "sys", "sysl", "at", "dc", "ic", "tlbi", "bti", "udf", "hlt", "prfm",
    "prfum", "csdb", "esb", "psb", "sb", "dgh", NULL };
static const char * const smectl_set[] = { "smstart", "smstop", "zero",
    "rdsvl", "rdvl", "addvl", "addsvl", "addpl", "addspl", "cntb", "cnth",
    "cntw", "cntd", "incb", "inch", "incw", "incd", "decb", "dech", "decw",
    "decd", "cntp", NULL };

static int
narrow_override (const char * m)
{
  size_t n = strlen (m);
  if (n == 0)
    return 0;
  if (str_in (m, (const char * const[]) { "ldrsw", "ldursw", "ldpsw",
      NULL }))
    return 4;
  char last = m[n - 1];
  /* swp{a}{l}{b,h} and cas{a}{l}{b,h}: one access of 1 or 2 bytes, not the
   * 4 of the w register (ld<op>/st<op> b/h forms are caught below). */
  if ((has_prefix (m, "swp") || (has_prefix (m, "cas") &&
      !has_prefix (m, "casp"))) && (last == 'b' || last == 'h'))
    return last == 'b' ? 1 : 2;
  /* ldrb strb ldurb sturb ldrsb ldarb stlrb ldxrb stxrb ldaxrb stlxrb ... */
  if ((has_prefix (m, "ld") || has_prefix (m, "st")) &&
      !has_prefix (m, "ld1") && !has_prefix (m, "st1") &&
      !has_prefix (m, "ld2") && !has_prefix (m, "st2") &&
      !has_prefix (m, "ld3") && !has_prefix (m, "st3") &&
      !has_prefix (m, "ld4") && !has_prefix (m, "st4") &&
      strcmp (m, "stab") != 0)
  {
    if (last == 'b')
      return 1;
    if (last == 'h')
      return 2;
  }
  return 0;
}


static void
classify (const cs_insn * insn, Block * b)
{
  char mn[32];
  g_strlcpy (mn, insn->mnemonic, sizeof (mn));
  /* Apple-style "fmla.4s": keep the base mnemonic (the arrangement is in
   * the operands' vas either way) */
  char * mdot = strchr (mn, '.');
  gboolean is_bcond = has_prefix (mn, "b.") || has_prefix (mn, "bc.");
  if (mdot != NULL && !is_bcond)
    *mdot = '\0';
  const cs_arm64 * d = &insn->detail->arm64;
  int nops = MIN (d->op_count, 8);
  Reg regs[8];
  gboolean isreg[8];
  int nregs_lead = 0;   /* registers before the first non-register operand */
  gboolean touches_sve = FALSE, touches_v = FALSE, lead = TRUE;
  for (int k = 0; k < nops; k++)
  {
    isreg[k] = reg_from_op (insn, k, &regs[k]);
    if (isreg[k] && lead)
      nregs_lead++;
    else
      lead = FALSE;
    if (!isreg[k])
      continue;
    char kd = regs[k].kind;
    if (kd == 'z' || kd == 'p' || kd == 'a')
      touches_sve = TRUE;
    if (kd == 'v' && regs[k].arranged)
      touches_v = TRUE;
  }
  Reg r0 = regs[0];
  gboolean have_r0 = nops > 0 && isreg[0];
  if (str_in (mn, smectl_set) || has_prefix (mn, "while") ||
      has_prefix (mn, "ptrue") || has_prefix (mn, "psel"))
    touches_sve = TRUE;

  gboolean atomic = FALSE;
  for (const char * const * p = atomic_prefixes; *p != NULL; p++)
    if (has_prefix (mn, *p))
      atomic = TRUE;
  gboolean is_prf = has_prefix (mn, "prf");
  gboolean is_load = !is_prf && (has_prefix (mn, "ld") || atomic);
  gboolean is_store = !is_prf && ((has_prefix (mn, "st") &&
      strcmp (mn, "stab") != 0) || atomic);
  if (has_prefix (mn, "st") && !atomic && !is_load)
    is_store = TRUE;

  int cls;
  if (is_bcond || str_in (mn, branch_set))
    cls = C_BRANCH;
  else if (is_load && !atomic)
    cls = C_LOAD;
  else if (is_store || atomic)
    cls = atomic ? C_LOAD : C_STORE;
  else if (str_in (mn, sys_set))
    cls = C_SYS;
  else if (touches_sve)
    cls = C_SVESME;
  else if (touches_v)
    cls = C_SIMD;
  else if (mn[0] == 'f' || strcmp (mn, "scvtf") == 0 ||
      strcmp (mn, "ucvtf") == 0)
    cls = have_r0 && r0.kind == 'v' ? C_SIMD : C_FP;
  else if (have_r0 && (r0.kind == 'q' || r0.kind == 'd' || r0.kind == 's' ||
      r0.kind == 'h' || r0.kind == 'b'))
    cls = C_SIMD;  /* scalar SIMD ops such as movi d0, addp d0 */
  else
    cls = C_INT;
  b->n_cls[cls]++;
  if (touches_sve)
    b->n_smeop++;

  /* FLOPs */
  int flops = 0, elem = 0;
  if (str_in (mn, outer_set) && nops >= 5)
  {
    /* fmopa za0.s, p0/m, p1/m, z0.h, z1.h: (SVL/4)^2 outputs x 2 x 4/2 */
    if (isreg[0] && regs[0].kind == 'a' && isreg[nops - 1] &&
        regs[0].elem > 0 && regs[nops - 1].elem > 0)
    {
      const Reg * za = &regs[0], * zs = &regs[nops - 1];
      int outs = (g_svl_bytes / za->elem) * (g_svl_bytes / za->elem);
      flops = outs * 2 * (za->elem / zs->elem);
      elem = zs->elem;
      b->n_fmopa++;
    }
  }
  else if ((str_in (mn, dot_set) || str_in (mn, mmla_set)) && have_r0 &&
      nops >= 2 && isreg[1])
  {
    /* bfdot v0.4s, v1.8h, v2.8h: 4 lanes x 2 products x 2 = 16.
     * bfmmla v0.4s, v1.8h, v2.8h: 4 outputs x 4 products x 2 = 32. */
    const Reg * src = &regs[1];
    if (src->elem > 0 && r0.elem > 0 && r0.elem >= src->elem)
    {
      int lanes = r0.lanes > 0 ? r0.lanes : 1;
      int products;
      if (str_in (mn, dot_set))
        products = r0.elem / src->elem;
      else  /* (2 x K) . (K x 2) per 128-bit segment, K = 8 / in elem */
        products = src->elem == 8 ? 2 : 8 / src->elem;
      flops = 2 * lanes * products;
      elem = r0.elem;
    }
  }
  else if (str_in (mn, fma_set) || str_in (mn, fop_set) ||
      strcmp (mn, "faddv") == 0)
  {
    int per = str_in (mn, fma_set) ? 2 : 1;
    if (have_r0)
    {
      int lanes = r0.lanes > 0 ? r0.lanes : 1;
      elem = r0.elem;
      if ((strcmp (mn, "faddv") == 0 || strcmp (mn, "fadda") == 0) &&
          nops >= 3 && isreg[nops - 1])
      {
        /* faddv: tree reduction, lanes - 1; fadda: ordered, one add per lane */
        const Reg * src = &regs[nops - 1];
        lanes = strcmp (mn, "faddv") == 0 ? src->lanes - 1 : src->lanes;
        elem = src->elem;
      }
      else if (strcmp (mn, "faddp") == 0 && r0.kind != 'v' && r0.kind != 'z')
      {
        lanes = 1;  /* scalar pairwise add of two lanes */
      }
      flops = per * lanes;
    }
  }
  if (flops > 0)
  {
    b->n_fp_arith++;
    if (elem == 8) b->flops_dp += flops;
    else if (elem == 4) b->flops_sp += flops;
    else b->flops_hp += flops;
  }

  /* Bytes: the data registers are the registers before the memory operand */
  if (is_load || is_store)
  {
    int bytes = 0;
    gboolean structured = has_prefix (mn, "ld1") || has_prefix (mn, "st1") ||
        has_prefix (mn, "ld2") || has_prefix (mn, "st2") ||
        has_prefix (mn, "ld3") || has_prefix (mn, "st3") ||
        has_prefix (mn, "ld4") || has_prefix (mn, "st4") ||
        has_prefix (mn, "ldnt1") || has_prefix (mn, "stnt1") ||
        has_prefix (mn, "ldff1") || has_prefix (mn, "ldnf1");
    if (structured && have_r0 && (r0.kind == 'v' || r0.kind == 'z' ||
        r0.kind == 'a'))
    {
      /* register list: count the consecutive vector registers */
      int nregs = 0;
      while (nregs < nregs_lead && regs[nregs].kind == r0.kind)
        nregs++;
      if (r0.kind == 'v')
      {
        gboolean replicate = mn[strlen (mn) - 1] == 'r';  /* ld1r .. ld4r */
        bytes = nregs * (replicate || r0.element_form ? r0.elem : r0.bytes);
      }
      else
      {
        /* ld1w / st1w / ld1b ...: memory element size from the mnemonic */
        size_t n = strlen (mn);
        char c = mn[n - 1];
        int mem = c == 'b' ? 1 : c == 'h' ? 2 : c == 'w' ? 4 : c == 'd' ? 8 :
            c == 'q' ? 16 : 0;
        if (has_prefix (mn, "ld1rq"))      /* one quadword replicated */
          bytes = 16;
        else if (has_prefix (mn, "ld1ro")) /* one octaword replicated */
          bytes = 32;
        else if (strstr (mn, "1r") != NULL) /* ld1rw: one element replicated */
          bytes = mem;
        else
        {
          int lanes = r0.elem ? (int) g_svl_bytes / r0.elem : 0;
          bytes = nregs * lanes * (mem ? mem : r0.elem);
        }
      }
    }
    else if (have_r0 && r0.kind == 'a')
    {
      bytes = g_svl_bytes;  /* ldr/str za[wN, #i] */
    }
    else
    {
      int first = 0;
      if (str_in (mn, (const char * const[]) { "stxr", "stlxr", "stxp",
          "stlxp", "stxrb", "stlxrb", "stxrh", "stlxrh", NULL }))
        first = 1;   /* status register */
      int ov = narrow_override (mn);
      int ntok = 0;
      for (int i = first; i < nregs_lead; i++)
      {
        bytes += ov ? ov : regs[i].bytes;
        ntok++;
        if (atomic && !has_prefix (mn, "casp"))
          break;  /* ldadd ws, wt, [xn]: one access of register size */
      }
      if (atomic && has_prefix (mn, "casp"))
        bytes = ntok > 0 ? bytes / 2 : 0;
    }
    if (is_load)
      b->ld += bytes;
    if (is_store)
      b->st += bytes;
  }
  /* dc zva zeroes one DCZID_EL0 block: a store of 4 << BS bytes */
  if (strcmp (mn, "dc") == 0 && nops > 0 && d->operands[0].type == ARM64_OP_SYS &&
      d->operands[0].sys == (arm64_sys_op) ARM64_DC_ZVA)
    b->st += g_dczva_bytes;

  b->mn[b->n_insn] = intern_mn (insn->mnemonic);
  b->n_insn++;
}

/* ------------------------------------------------------------------ */
/* CPython attribution via _Py_DebugOffsets (3.13+)                    */
/* ------------------------------------------------------------------ */
typedef struct {
  char cookie[8];
  guint64 version, free_threaded;
  struct { guint64 size, finalizing, interpreters_head; } runtime_state;
  struct { guint64 size, id, next, threads_head, threads_main, gc,
      imports_modules, sysdict, builtins, ceval_gil, gil_runtime_state,
      gil_runtime_state_enabled, gil_runtime_state_locked,
      gil_runtime_state_holder, code_object_generation, tlbc_generation; }
      interpreter_state;
  struct { guint64 size, prev, next, interp, current_frame, thread_id,
      native_thread_id, datastack_chunk, status; } thread_state;
  struct { guint64 size, previous, executable, instr_ptr, localsplus,
      owner, stackpointer, tlbc_index; } interpreter_frame;
  struct { guint64 size, filename, name, qualname, linetable, firstlineno,
      argcount, localsplusnames, localspluskinds, co_code_adaptive,
      co_tlbc; } code_object;
  struct { guint64 size, ob_type; } pyobject;
  struct { guint64 size, tp_name, tp_repr, tp_flags; } type_object;
  struct { guint64 size, ob_item, ob_size; } tuple_object;
  struct { guint64 size, ob_item, ob_size; } list_object;
  struct { guint64 size, used, table, mask; } set_object;
  struct { guint64 size, ma_keys, ma_values; } dict_object;
  struct { guint64 size, ob_fval; } float_object;
  struct { guint64 size, lv_tag, ob_digit; } long_object;
  struct { guint64 size, ob_size, ob_sval; } bytes_object;
  struct { guint64 size, state, length, asciiobject_size; } unicode_object;
} PyDbgOffsets;

typedef struct {
  gpointer code;
  gpointer qualname_obj, filename_obj;
  char name[96];
  char file[160];
  int firstlineno;
  guint64 calls, blocks, insns, flops_dp, flops_sp, flops_hp, fp_arith, ld, st;
} PyFunc;

static const PyDbgOffsets * g_pyo;
static gpointer (* g_py_tstate) (void);
static gpointer g_py_code_type;
static GHashTable * g_pyfuncs;   /* code ptr -> PyFunc* */
static PyFunc * g_py_last;
static gpointer g_py_last_frame;
static PyFunc g_py_native;       /* blocks with no Python frame */

static void
py_read_str (gpointer uni, char * out, size_t cap)
{
  out[0] = '\0';
  if (uni == NULL)
    return;
  guint32 state = *(guint32 *) ((guint8 *) uni + g_pyo->unicode_object.state);
  gboolean compact = (state >> 5) & 1, ascii = (state >> 6) & 1;
  gssize len = *(gssize *) ((guint8 *) uni + g_pyo->unicode_object.length);
  if (!(compact && ascii) || len < 0)
  {
    g_strlcpy (out, "<non-ascii>", cap);
    return;
  }
  const char * data = (const char *) uni +
      g_pyo->unicode_object.asciiobject_size;
  size_t n = MIN ((size_t) len, cap - 1);
  memcpy (out, data, n);
  out[n] = '\0';
}

static gpointer
py_frame_code (gpointer frame)
{
  guintptr ref = *(guintptr *) ((guint8 *) frame +
      g_pyo->interpreter_frame.executable);
  gpointer code = (gpointer) (ref & ~(guintptr) 7);
  if (code == NULL)
    return NULL;
  gpointer type = *(gpointer *) ((guint8 *) code + g_pyo->pyobject.ob_type);
  return type == g_py_code_type ? code : NULL;
}

static GPtrArray * g_pyfunc_all;  /* every PyFunc ever created */

static PyFunc *
py_func_for (gpointer code)
{
  gpointer qn = *(gpointer *) ((guint8 *) code + g_pyo->code_object.qualname);
  gpointer fn = *(gpointer *) ((guint8 *) code + g_pyo->code_object.filename);
  int line = *(int *) ((guint8 *) code + g_pyo->code_object.firstlineno);
  PyFunc * f = g_hash_table_lookup (g_pyfuncs, code);
  /* Code objects are freed and their addresses reused, so validate. */
  if (f != NULL && f->qualname_obj == qn && f->filename_obj == fn &&
      f->firstlineno == line)
    return f;
  f = g_new0 (PyFunc, 1);
  f->code = code;
  f->qualname_obj = qn;
  f->filename_obj = fn;
  g_ptr_array_add (g_pyfunc_all, f);
  py_read_str (*(gpointer *) ((guint8 *) code + g_pyo->code_object.qualname),
      f->name, sizeof (f->name));
  py_read_str (*(gpointer *) ((guint8 *) code + g_pyo->code_object.filename),
      f->file, sizeof (f->file));
  f->firstlineno = *(int *) ((guint8 *) code +
      g_pyo->code_object.firstlineno);
  g_hash_table_replace (g_pyfuncs, code, f);
  return f;
}

/* The running thread's PyThreadState. PyThreadState_GetUnchecked() returns
 * NULL while the thread has released the GIL (detached), for example inside
 * hashlib's update of >= 2048 bytes; the frame that made the call is still
 * the thread state's current_frame. Walk the main interpreter's thread list
 * and match thread_id, which CPython sets to PyThread_get_thread_ident()
 * (pthread_self() on macOS), the same fallback metal_backtrace uses. */
static gpointer
py_current_tstate (void)
{
  gpointer ts = g_py_tstate ();
  if (ts != NULL)
    return ts;
  const guint8 * rt = (const guint8 *) g_pyo;
  gpointer interp = *(gpointer *) (rt + g_pyo->runtime_state.interpreters_head);
  gpointer t = interp != NULL ? *(gpointer *) ((guint8 *) interp +
      g_pyo->interpreter_state.threads_head) : NULL;
  unsigned long self = (unsigned long) pthread_self ();
  for (int guard = 0; t != NULL && guard < 4096; guard++)
  {
    if (*(unsigned long *) ((guint8 *) t + g_pyo->thread_state.thread_id) == self)
      return t;
    t = *(gpointer *) ((guint8 *) t + g_pyo->thread_state.next);
  }
  return NULL;
}

static void
py_attribute (Block * b)
{
  gpointer ts = py_current_tstate ();
  PyFunc * f = &g_py_native;
  if (ts != NULL)
  {
    gpointer frame = *(gpointer *) ((guint8 *) ts +
        g_pyo->thread_state.current_frame);
    if (frame != NULL)
    {
      if (frame == g_py_last_frame && g_py_last != NULL)
      {
        f = g_py_last;
      }
      else
      {
        gpointer code = py_frame_code (frame);
        if (code != NULL)
        {
          g_mutex_lock (&g_lock);
          f = py_func_for (code);
          g_mutex_unlock (&g_lock);
          /* A new frame whose previous Python frame is the last one we saw
           * means a call (skipping interpreter-owned shim frames). */
          gpointer prev = *(gpointer *) ((guint8 *) frame +
              g_pyo->interpreter_frame.previous);
          while (prev != NULL && py_frame_code (prev) == NULL)
            prev = *(gpointer *) ((guint8 *) prev +
                g_pyo->interpreter_frame.previous);
          if (prev == g_py_last_frame || g_py_last_frame == NULL)
            __atomic_fetch_add (&f->calls, 1, __ATOMIC_RELAXED);
          g_py_last_frame = frame;
          g_py_last = f;
        }
      }
    }
  }
  /* atomic: threads that released the GIL run C code concurrently */
  __atomic_fetch_add (&f->blocks, 1, __ATOMIC_RELAXED);
  __atomic_fetch_add (&f->insns, b->n_insn, __ATOMIC_RELAXED);
  if (b->flops_dp) __atomic_fetch_add (&f->flops_dp, b->flops_dp, __ATOMIC_RELAXED);
  if (b->flops_sp) __atomic_fetch_add (&f->flops_sp, b->flops_sp, __ATOMIC_RELAXED);
  if (b->flops_hp) __atomic_fetch_add (&f->flops_hp, b->flops_hp, __ATOMIC_RELAXED);
  if (b->n_fp_arith) __atomic_fetch_add (&f->fp_arith, b->n_fp_arith, __ATOMIC_RELAXED);
  if (b->ld) __atomic_fetch_add (&f->ld, b->ld, __ATOMIC_RELAXED);
  if (b->st) __atomic_fetch_add (&f->st, b->st, __ATOMIC_RELAXED);
}

static gboolean
py_init (void)
{
  g_pyo = dlsym (RTLD_DEFAULT, "_PyRuntime");
  g_py_tstate = dlsym (RTLD_DEFAULT, "PyThreadState_GetUnchecked");
  g_py_code_type = dlsym (RTLD_DEFAULT, "PyCode_Type");
  if (g_pyo == NULL || g_py_tstate == NULL || g_py_code_type == NULL ||
      memcmp (g_pyo->cookie, "xdebugpy", 8) != 0)
  {
    g_pyo = NULL;
    return FALSE;
  }
  g_pyfuncs = g_hash_table_new (NULL, NULL);
  g_pyfunc_all = g_ptr_array_new ();
  g_strlcpy (g_py_native.name, "<no Python frame>", 96);
  return TRUE;
}

/* ------------------------------------------------------------------ */
/* Stalker transformer and callouts                                    */
/* ------------------------------------------------------------------ */
static void
on_block (GumCpuContext * ctx, gpointer user_data)
{
  Block * b = user_data;
  __atomic_fetch_add (&b->exec, 1, __ATOMIC_RELAXED);
  /* a conditional branch was taken when the next block is its target */
  Block * p = pthread_getspecific (g_prev_tls);
  if (p != NULL && p->term == TERM_BCOND && b->start == p->b_target)
    __atomic_fetch_add (&p->taken, 1, __ATOMIC_RELAXED);
  pthread_setspecific (g_prev_tls, b);
  if (g_pyo != NULL)
    py_attribute (b);
  if (g_cp_on)
    cp_on_block (b);
}

static void
on_blr (GumCpuContext * ctx, gpointer user_data)
{
  int n = GPOINTER_TO_INT (user_data);
  guint64 target = n < 29 ? ctx->x[n] : n == 29 ? ctx->fp : ctx->lr;
  g_mutex_lock (&g_lock);
  gpointer key = GSIZE_TO_POINTER (target);
  guint64 c = GPOINTER_TO_SIZE (g_hash_table_lookup (g_blr, key));
  g_hash_table_insert (g_blr, key, GSIZE_TO_POINTER (c + 1));
  g_mutex_unlock (&g_lock);
  if (g_cp_on)
    cp_on_blr (target);
}

static guint
br_hash (gconstpointer k)
{
  const BrTarget * e = k;
  return (guint) (GPOINTER_TO_SIZE (e->block) * 0x9e3779b97f4a7c15ULL ^
      e->target * 0xc2b2ae3d27d4eb4fULL) >> 7;
}

static gboolean
br_equal (gconstpointer a, gconstpointer b)
{
  const BrTarget * x = a, * y = b;
  return x->block == y->block && x->target == y->target;
}

/* the BR pairs so far (threads still running may add more) */
static GPtrArray *
br_snapshot (void)
{
  GPtrArray * a = g_ptr_array_new ();
  g_mutex_lock (&g_br_lock);
  GHashTableIter it;
  gpointer k, v;
  g_hash_table_iter_init (&it, g_br);
  while (g_hash_table_iter_next (&it, &k, &v))
    g_ptr_array_add (a, k);
  g_mutex_unlock (&g_br_lock);
  return a;
}

/* BR, BRAA, BRAB, BRAAZ, BRABZ: count the (block, target) pair */
static void
on_br (GumCpuContext * ctx, gpointer user_data)
{
  Block * b = user_data;
  int n = b->br_reg;
  GumAddress target = gum_strip_code_address (n < 29 ? ctx->x[n] :
      n == 29 ? ctx->fp : ctx->lr);
  BrTarget key = { b, target, 0, 0, 0 };
  g_mutex_lock (&g_br_lock);
  BrTarget * e = g_hash_table_lookup (g_br, &key);
  if (e == NULL)
  {
    e = g_new0 (BrTarget, 1);
    e->block = b;
    e->target = target;
    g_hash_table_add (g_br, e);
  }
  g_mutex_unlock (&g_br_lock);
  __atomic_fetch_add (&e->n, 1, __ATOMIC_RELAXED);
  if (g_cp_on)
    cp_on_br (e);
}

static void
transform (GumStalkerIterator * it, GumStalkerOutput * out, gpointer ud)
{
  const cs_insn * insn;
  Block * b = NULL;
  guint16 mn_buf[1024];
  Block tmp;
  memset (&tmp, 0, sizeof (tmp));
  tmp.mn = mn_buf;

  g_mutex_lock (&g_lock);
  while (gum_stalker_iterator_next (it, &insn))
  {
    if (b == NULL)
    {
      g_compiling = insn->address;
      b = g_new0 (Block, 1);
      b->start = insn->address;
      gum_stalker_iterator_put_callout (it, on_block, b, NULL);
    }
    if (tmp.n_insn < 1024)
      classify (insn, &tmp);
    const char * m = insn->mnemonic;
    /* Stalker ends a block at every branch, so the last instruction seen
     * here decides the block's TERM_* (read by the call-path tracker) */
    tmp.term = TERM_NONE;
    tmp.term_addr = insn->address;
    if (strcmp (m, "bl") == 0)
    {
      tmp.bl_target = (GumAddress) insn->detail->arm64.operands[0].imm;
      tmp.term = TERM_CALL;
    }
    else if (strcmp (m, "b") == 0 && insn->detail->arm64.op_count == 1 &&
        insn->detail->arm64.operands[0].type == ARM64_OP_IMM)
    {
      tmp.b_target = (GumAddress) insn->detail->arm64.operands[0].imm;
      tmp.term = TERM_B;
    }
    else if ((strncmp (m, "b.", 2) == 0 || strncmp (m, "bc.", 3) == 0 ||
        strcmp (m, "cbz") == 0 || strcmp (m, "cbnz") == 0 ||
        strcmp (m, "tbz") == 0 || strcmp (m, "tbnz") == 0) &&
        insn->detail->arm64.op_count >= 1 &&
        insn->detail->arm64.operands[insn->detail->arm64.op_count - 1].type ==
        ARM64_OP_IMM)
    {
      /* the target is the last operand */
      tmp.b_target = (GumAddress) insn->detail->arm64.operands[
          insn->detail->arm64.op_count - 1].imm;
      tmp.term = TERM_BCOND;
    }
    else if (strcmp (m, "br") == 0 || strcmp (m, "braa") == 0 ||
        strcmp (m, "brab") == 0 || strcmp (m, "braaz") == 0 ||
        strcmp (m, "brabz") == 0)
    {
      /* a Mach-O stub's BR is part of the BL that reached the stub, which
       * already counts as the call of the stub's target */
      Reg r;
      if (reg_from_op (insn, 0, &r) && r.kind == 'x' && r.num < 31 &&
          resolve_stub (b->start) == b->start)
      {
        tmp.br_reg = (guint8) r.num;
        tmp.term = TERM_BR;
        gum_stalker_iterator_put_callout (it, on_br, b, NULL);
      }
    }
    else if (strcmp (m, "blr") == 0 || strcmp (m, "blraaz") == 0 ||
        strcmp (m, "blrabz") == 0 || strcmp (m, "blraa") == 0 ||
        strcmp (m, "blrab") == 0)
    {
      Reg r;
      if (reg_from_op (insn, 0, &r) && r.kind == 'x')
        gum_stalker_iterator_put_callout (it, on_blr,
            GINT_TO_POINTER (r.num), NULL);
      tmp.term = TERM_CALL;
    }
    else if (strcmp (m, "ret") == 0 || strcmp (m, "retaa") == 0 ||
        strcmp (m, "retab") == 0)
    {
      tmp.term = TERM_RET;
    }
    gum_stalker_iterator_keep (it);
  }
  if (b != NULL)
  {
    guint64 keep_exec = 0;
    GumAddress start = b->start;
    *b = tmp;
    b->exec = keep_exec;
    b->start = start;
    b->mn = g_memdup2 (mn_buf, sizeof (guint16) * tmp.n_insn);
    b->n_mn = tmp.n_insn;
    g_ptr_array_add (g_blocks, b);
    g_last_compiled = b->start;
  }
  g_mutex_unlock (&g_lock);
}

/* ------------------------------------------------------------------ */
/* Symbolization                                                       */
/* ------------------------------------------------------------------ */
typedef struct { GumAddress addr; char * name; } Sym;
typedef struct {
  char * name;
  GumAddress base, end;
  GArray * syms;  /* sorted Sym */
} ModSyms;
static GPtrArray * g_mods;

static gint
sym_cmp (gconstpointer a, gconstpointer b)
{
  const Sym * x = a, * y = b;
  return x->addr < y->addr ? -1 : x->addr > y->addr ? 1 : 0;
}

static gboolean
collect_sym (const GumSymbolDetails * d, gpointer user_data)
{
  GArray * a = user_data;
  if (d->type != GUM_SYMBOL_FUNCTION && d->type != GUM_SYMBOL_SECTION)
    return TRUE;
  if (d->address == 0 || d->name == NULL || d->name[0] == '\0')
    return TRUE;
  if (d->type == GUM_SYMBOL_SECTION && d->section != NULL &&
      d->section->id != NULL && strstr (d->section->id, "__text") == NULL)
    return TRUE;
  Sym s = { d->address, g_strdup (d->name) };
  g_array_append_val (a, s);
  return TRUE;
}

static ModSyms *
mod_for (GumAddress addr)
{
  for (guint i = 0; i < g_mods->len; i++)
  {
    ModSyms * m = g_ptr_array_index (g_mods, i);
    if (addr >= m->base && addr < m->end)
      return m;
  }
  GumModule * mod = gum_process_find_module_by_address (addr);
  if (mod == NULL)
    return NULL;
  ModSyms * m = g_new0 (ModSyms, 1);
  const GumMemoryRange * r = gum_module_get_range (mod);
  m->name = g_strdup (gum_module_get_name (mod));
  m->base = r->base_address;
  m->end = r->base_address + r->size;
  m->syms = g_array_new (FALSE, FALSE, sizeof (Sym));
  gum_module_enumerate_symbols (mod, collect_sym, m->syms);
  g_array_sort (m->syms, sym_cmp);
  g_object_unref (mod);
  g_ptr_array_add (g_mods, m);
  return m;
}

static char *
demangle (const char * name)
{
  const char * n = name;
  if (n[0] == '_' && n[1] == '_' && n[2] == 'Z')
    n++;
  if (n[0] == '_' && n[1] == 'Z')
  {
    int st = 0;
    char * d = __cxa_demangle (n, NULL, NULL, &st);
    if (st == 0 && d != NULL)
    {
      char * r = g_strdup (d);
      free (d);
      return r;
    }
  }
  return g_strdup (name);
}

/* Returns "module!function" (newly allocated) and the function start. */
static char *
symbolize (GumAddress addr, GumAddress * fstart)
{
  ModSyms * m = mod_for (addr);
  const char * modname = m != NULL ? m->name : "?";
  const char * fname = NULL;
  GumAddress start = 0;
  if (m != NULL && m->syms->len > 0)
  {
    guint lo = 0, hi = m->syms->len;
    while (hi - lo > 1)
    {
      guint mid = (lo + hi) / 2;
      if (g_array_index (m->syms, Sym, mid).addr <= addr)
        lo = mid;
      else
        hi = mid;
    }
    Sym * s = &g_array_index (m->syms, Sym, lo);
    if (s->addr <= addr)
    {
      fname = s->name;
      start = s->addr;
    }
  }
  Dl_info info;
  if (dladdr (GSIZE_TO_POINTER (addr), &info) && info.dli_sname != NULL &&
      (GumAddress) info.dli_saddr > start && (GumAddress) info.dli_saddr <= addr)
  {
    fname = info.dli_sname;
    start = (GumAddress) info.dli_saddr;
  }
  if (fstart != NULL)
    *fstart = start;
  if (fname == NULL)
    return g_strdup_printf ("%s!0x%llx", modname,
        (unsigned long long) (m != NULL ? addr - m->base : addr));
  char * d = demangle (fname);
  char * r = g_strdup_printf ("%s!%s", modname, d);
  g_free (d);
  return r;
}

/* ------------------------------------------------------------------ */
/* Report                                                              */
/* ------------------------------------------------------------------ */
typedef struct {
  char * name;
  GumAddress start;
  guint64 calls, entries, tail_calls, blocks_distinct, block_execs, insns;
  guint64 cls[C_N];
  guint64 flops_dp, flops_sp, flops_hp, fp_arith, ld, st, smeop, fmopa;
  GHashTable * mn;  /* id -> count */
} Func;

static gint
func_cmp (gconstpointer a, gconstpointer b)
{
  const Func * x = *(Func * const *) a, * y = *(Func * const *) b;
  return x->insns < y->insns ? 1 : x->insns > y->insns ? -1 : 0;
}

typedef struct { guint id; guint64 n; } MnCount;

static gint
mn_cmp (gconstpointer a, gconstpointer b)
{
  const MnCount * x = a, * y = b;
  return x->n < y->n ? 1 : x->n > y->n ? -1 : 0;
}

static void
print_mn_top (GHashTable * h, int top, const char * indent)
{
  GArray * arr = g_array_new (FALSE, FALSE, sizeof (MnCount));
  GHashTableIter it;
  gpointer k, v;
  g_hash_table_iter_init (&it, h);
  while (g_hash_table_iter_next (&it, &k, &v))
  {
    MnCount c = { GPOINTER_TO_UINT (k), *(guint64 *) v };
    g_array_append_val (arr, c);
  }
  g_array_sort (arr, mn_cmp);
  fprintf (g_out, "%s", indent);
  for (guint i = 0; i < arr->len && (int) i < top; i++)
  {
    MnCount * c = &g_array_index (arr, MnCount, i);
    fprintf (g_out, "%s=%llu ", (char *) g_ptr_array_index (g_mn_names, c->id),
        (unsigned long long) c->n);
  }
  fprintf (g_out, "\n");
  g_array_free (arr, TRUE);
}

static void
mn_add (GHashTable * h, guint id, guint64 n)
{
  guint64 * p = g_hash_table_lookup (h, GUINT_TO_POINTER (id));
  if (p == NULL)
  {
    p = g_new0 (guint64, 1);
    g_hash_table_insert (h, GUINT_TO_POINTER (id), p);
  }
  *p += n;
}

static Func *
func_get (GHashTable * funcs, GumAddress addr)
{
  GumAddress start = 0;
  char * name = symbolize (addr, &start);
  Func * f = g_hash_table_lookup (funcs, name);
  if (f == NULL)
  {
    f = g_new0 (Func, 1);
    f->name = name;
    f->start = start;
    f->mn = g_hash_table_new_full (NULL, NULL, NULL, g_free);
    g_hash_table_insert (funcs, name, f);
  }
  else
  {
    g_free (name);
  }
  return f;
}

/* A BL or B whose target is a Mach-O stub calls the function held in the
 * stub's pointer slot. arm64 __stubs: adrp x16, P; ldr x16, [x16, #o];
 * br x16. arm64e __auth_stubs: adrp x17, P; add x17, x17, #o; ldr x16, [x17];
 * braa x16, x17. Returns the final target, or t if t is not a stub. */
static GumAddress
resolve_stub (GumAddress t)
{
  if (t == 0 || !gum_memory_is_readable (GSIZE_TO_POINTER (t), 16))
    return t;
  const guint32 * w = GSIZE_TO_POINTER (t);
  if ((w[0] & 0x9f000000) != 0x90000000)                 /* adrp */
    return t;
  guint rd = w[0] & 31;
  gint64 imm = ((gint64) ((w[0] >> 5) & 0x7ffff) << 2) | ((w[0] >> 29) & 3);
  imm = (gint64) ((guint64) imm << 43) >> 43;            /* sign-extend 21 */
  GumAddress page = (t & ~(GumAddress) 0xfff) + (GumAddress) (imm * 4096);
  GumAddress slot = 0;
  if ((w[1] & 0xffc00000) == 0xf9400000 && ((w[1] >> 5) & 31) == rd &&
      (w[2] & 0xfffffc1f) == 0xd61f0000 &&
      ((w[2] >> 5) & 31) == (w[1] & 31))                 /* ldr; br */
    slot = page + ((w[1] >> 10) & 0xfff) * 8;
  else if ((w[1] & 0xffc00000) == 0x91000000 && ((w[1] >> 5) & 31) == rd &&
      (w[2] & 0xffc00000) == 0xf9400000 && ((w[2] >> 5) & 31) == (w[1] & 31) &&
      (w[3] & 0xfffff800) == 0xd71f0800)                 /* add; ldr; braa */
    slot = page + ((w[1] >> 10) & 0xfff) + ((w[2] >> 10) & 0xfff) * 8;
  if (slot == 0 || !gum_memory_is_readable (GSIZE_TO_POINTER (slot), 8))
    return t;
  GumAddress target =
      gum_strip_code_address (*(const GumAddress *) GSIZE_TO_POINTER (slot));
  return target != 0 ? target : t;
}

static void json_write_str (FILE * f, const char * s);

/* ------------------------------------------------------------------ */
/* Call paths: FPROF_CALLPATHS=<file>, schema dbtp.callpaths/1          */
/* ------------------------------------------------------------------ */
/* One call stack per OS thread, updated in on_block from the previous
 * block's last instruction (Stalker ends every block at a branch):
 *   BL, BLR  push (callee, return address = the call + 4). The callee is
 *            the block that runs next. If that block is the return address
 *            itself, the callee ran outside Stalker (an excluded range): it
 *            is pushed and popped at once.
 *   RET      pop down to the frame whose return address is the block that
 *            runs next. No match: unmatched_returns++, stack unchanged.
 *   B imm, B.cond, CBZ/CBNZ, TBZ/TBNZ (taken), BR and its PAC forms
 *            to the start of another function (dbtp.callpaths/1 tail-call
 *            rule, the same rule the report uses for tail_calls): replace
 *            the top frame, keeping its return address. A branch to its
 *            own function's start is not a call.
 * Each block's instructions, FLOPs and bytes go to the node on top of the
 * stack (exclusive counts). Frames are keyed by callee address while the
 * program runs and are symbolized (through stubs) when the file is
 * written; sibling paths whose frames name the same function are merged
 * then. Each thread records at most FPROF_CALL_EVENTS (default 2,000,000)
 * enter/exit events; the call tree itself is never capped. */
typedef struct {
  guint32 parent, fkey;    /* G_MAXUINT32 for a thread root */
  guint64 calls, insns, flops, ld, st;
} CpNode;

typedef struct { guint32 node; GumAddress ra; } CpFrame;

/* open addressing, nonzero 64-bit key -> 32-bit value */
typedef struct { guint64 * k; guint32 * v; guint32 cap, n; } CpMap;

typedef struct {
  guint64 tid;
  gboolean is_main, skip, done;
  pthread_t self;
  char name[64];            /* pthread name (first block, then thread end) */
  CpNode * nodes;
  guint32 n_nodes, cap_nodes;
  CpMap children;           /* (parent << 32 | fkey) + 1 -> node */
  CpMap fcache;             /* callee address -> frame key */
  CpFrame * stack;
  guint32 depth, cap_stack;
  guint32 cur;              /* node on top of the stack (0 = root) */
  guint8 * ev_kind;
  guint32 * ev_node;
  guint64 * ev_icount;
  guint64 n_ev, cap_ev, ev_total;
  guint64 icount, unmatched;
  GumAddress unmatched_at[4];   /* first unmatched return targets (log) */
  Block * prev;             /* block that ran last on this thread */
  GumAddress blr_target;    /* register target of that block's BLR */
  BrTarget * br_entry;      /* that block's BR (block, target) pair */
  volatile gint busy;       /* inside cp_on_block */
} CpThread;

static const char * g_cp_path;
static guint64 g_cp_limit = 2000000;
static volatile gint g_cp_frozen = 0;
static GMutex g_cp_lock;           /* g_cp_threads, g_cp_fkeys, g_cp_faddr */
static GPtrArray * g_cp_threads;
static CpMap g_cp_fkeys;           /* callee address -> frame key */
static GArray * g_cp_faddr;        /* frame key -> callee address */
static pthread_key_t g_cp_tls;
static GumAddress g_main_addr;     /* main() */
static GumAddress g_main_tramp;    /* orig_main: the Interceptor trampoline */

static inline guint64
cp_mix (guint64 x)
{
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

static gboolean
cp_map_get (const CpMap * m, guint64 key, guint32 * val)
{
  if (m->cap == 0)
    return FALSE;
  guint32 mask = m->cap - 1;
  for (guint32 i = cp_mix (key) & mask;; i = (i + 1) & mask)
  {
    if (m->k[i] == key)
    {
      *val = m->v[i];
      return TRUE;
    }
    if (m->k[i] == 0)
      return FALSE;
  }
}

static void
cp_map_put (CpMap * m, guint64 key, guint32 val)
{
  if ((m->n + 1) * 2 > m->cap)
  {
    guint64 * ok = m->k;
    guint32 * ov = m->v;
    guint32 ocap = m->cap;
    m->cap = ocap != 0 ? ocap * 2 : 64;
    m->k = g_new0 (guint64, m->cap);
    m->v = g_new (guint32, m->cap);
    m->n = 0;
    for (guint32 i = 0; i < ocap; i++)
      if (ok[i] != 0)
        cp_map_put (m, ok[i], ov[i]);
    g_free (ok);
    g_free (ov);
  }
  guint32 mask = m->cap - 1;
  guint32 i = cp_mix (key) & mask;
  while (m->k[i] != 0 && m->k[i] != key)
    i = (i + 1) & mask;
  if (m->k[i] == 0)
    m->n++;
  m->k[i] = key;
  m->v[i] = val;
}

static void
cp_map_free (CpMap * m)
{
  g_free (m->k);
  g_free (m->v);
  memset (m, 0, sizeof (*m));
}

static guint32
cp_node_new (CpThread * t, guint32 parent, guint32 fkey)
{
  if (t->n_nodes == t->cap_nodes)
  {
    t->cap_nodes = t->cap_nodes != 0 ? t->cap_nodes * 2 : 256;
    t->nodes = g_renew (CpNode, t->nodes, t->cap_nodes);
  }
  guint32 i = t->n_nodes++;
  memset (&t->nodes[i], 0, sizeof (CpNode));
  t->nodes[i].parent = parent;
  t->nodes[i].fkey = fkey;
  return i;
}

/* The calling thread's state, created at its first block. Allocation goes
 * through GLib, which gum_init_embedded points at Gum's own heap, so a
 * callout inside libmalloc does not re-enter malloc. */
static CpThread *
cp_thread (void)
{
  CpThread * t = pthread_getspecific (g_cp_tls);
  if (G_LIKELY (t != NULL))
    return t;
  t = g_new0 (CpThread, 1);
  pthread_threadid_np (NULL, &t->tid);
  t->is_main = pthread_main_np () != 0;
  t->self = pthread_self ();
  /* the first block of a thread is fprof's own code right after
   * gum_stalker_follow_me, where the thread holds no lock */
  pthread_getname_np (t->self, t->name, sizeof (t->name));
  cp_node_new (t, G_MAXUINT32, G_MAXUINT32);   /* root */
  g_mutex_lock (&g_cp_lock);
  gboolean frozen = g_cp_frozen;
  if (!frozen)
    g_ptr_array_add (g_cp_threads, t);
  g_mutex_unlock (&g_cp_lock);
  if (frozen)
  {
    g_free (t->nodes);
    g_free (t);
    return NULL;
  }
  pthread_setspecific (g_cp_tls, t);
  return t;
}

static guint32
cp_fkey (CpThread * t, GumAddress a)
{
  guint32 k;
  if (cp_map_get (&t->fcache, a, &k))
    return k;
  g_mutex_lock (&g_cp_lock);
  if (!cp_map_get (&g_cp_fkeys, a, &k))
  {
    k = g_cp_faddr->len;
    g_array_append_val (g_cp_faddr, a);
    cp_map_put (&g_cp_fkeys, a, k);
  }
  g_mutex_unlock (&g_cp_lock);
  cp_map_put (&t->fcache, a, k);
  return k;
}

static void
cp_event (CpThread * t, guint8 kind, guint32 node)
{
  t->ev_total++;
  if (t->n_ev >= g_cp_limit)
    return;
  if (t->n_ev == t->cap_ev)
  {
    guint64 cap = t->cap_ev != 0 ? t->cap_ev * 2 : 4096;
    t->cap_ev = MIN (cap, g_cp_limit);
    t->ev_kind = g_renew (guint8, t->ev_kind, t->cap_ev);
    t->ev_node = g_renew (guint32, t->ev_node, t->cap_ev);
    t->ev_icount = g_renew (guint64, t->ev_icount, t->cap_ev);
  }
  t->ev_kind[t->n_ev] = kind;
  t->ev_node[t->n_ev] = node;
  t->ev_icount[t->n_ev] = t->icount;
  t->n_ev++;
}

static void
cp_push (CpThread * t, GumAddress callee, GumAddress ra)
{
  guint32 fkey = cp_fkey (t, callee);
  guint64 key = (((guint64) t->cur << 32) | fkey) + 1;
  guint32 n;
  if (!cp_map_get (&t->children, key, &n))
  {
    n = cp_node_new (t, t->cur, fkey);
    cp_map_put (&t->children, key, n);
  }
  t->nodes[n].calls++;
  if (t->depth == t->cap_stack)
  {
    t->cap_stack = t->cap_stack != 0 ? t->cap_stack * 2 : 256;
    t->stack = g_renew (CpFrame, t->stack, t->cap_stack);
  }
  t->stack[t->depth].node = n;
  t->stack[t->depth].ra = ra;
  t->depth++;
  t->cur = n;
  cp_event (t, 0, n);
}

static void
cp_pop (CpThread * t)
{
  t->depth--;
  cp_event (t, 1, t->stack[t->depth].node);
  t->cur = t->depth != 0 ? t->stack[t->depth - 1].node : 0;
}

static void
cp_ret (CpThread * t, GumAddress target)
{
  guint32 i = t->depth;
  while (i > 0 && t->stack[i - 1].ra != target)
    i--;
  if (i == 0)
  {
    if (t->unmatched < G_N_ELEMENTS (t->unmatched_at))
      t->unmatched_at[t->unmatched] = target;
    t->unmatched++;
    return;
  }
  while (t->depth >= i)
    cp_pop (t);
}

/* Symbols for the tail-call test, read inside a callout. A callout can run
 * while its thread holds a libc lock (setlocale's locale lock, a malloc zone
 * lock), so this path calls nothing that may take one: no dyld API, no Gum
 * module API (gum_append_symbol_section formats with g_strdup_printf, which
 * reaches libc sprintf -> localeconv_l), no libc printf or malloc. Images
 * come from dyld_all_image_infos (read without a lock) and symbols from the
 * image's in-memory nlist table, with Gum's rules as used by collect_sym:
 * N_SECT entries in a section named *__text*, one leading '_' stripped,
 * address = n_value + slide. symbolize() then prefers dladdr's symbol when
 * it starts closer; dyld finds that symbol in the same nlist table (any
 * section, stabs skipped), which the second table stands in for. GLib
 * allocates from Gum's own heap. */
typedef struct { GumAddress addr; const char * name; } RtSym;
typedef struct {
  GumAddress lo, hi;
  RtSym * syms;   /* Gum's table: N_SECT symbols in *__text* sections */
  guint n;
  RtSym * all;    /* dladdr's view: every N_SECT symbol that is not a stab */
  guint n_all;
} RtImage;
static GMutex g_rt_lock;              /* g_rt_images */
static GPtrArray * g_rt_images;
static const struct dyld_all_image_infos * g_rt_infos;

static GumAddress
rt_text_size (const struct mach_header_64 * h)
{
  if (h == NULL || h->magic != MH_MAGIC_64)
    return 0;
  const guint8 * p = (const guint8 *) (h + 1);
  for (guint32 i = 0; i < h->ncmds; i++)
  {
    const struct load_command * lc = (const void *) p;
    if (lc->cmd == LC_SEGMENT_64 &&
        strncmp (((const struct segment_command_64 *) p)->segname, "__TEXT",
            16) == 0)
      return ((const struct segment_command_64 *) p)->vmsize;
    p += lc->cmdsize;
  }
  return 0;
}

static void
rt_sort (RtSym * a, guint n)   /* heapsort by address */
{
  for (guint start = n / 2; n > 1;)
  {
    guint root;
    if (start > 0)
    {
      root = --start;
    }
    else
    {
      n--;
      RtSym t = a[0]; a[0] = a[n]; a[n] = t;
      root = 0;
    }
    for (guint child; (child = 2 * root + 1) < n; root = child)
    {
      if (child + 1 < n && a[child + 1].addr > a[child].addr)
        child++;
      if (a[root].addr >= a[child].addr)
        break;
      RtSym t = a[root]; a[root] = a[child]; a[child] = t;
    }
  }
}

static RtImage *
rt_parse (const struct mach_header_64 * h)
{
  const guint8 * p = (const guint8 *) (h + 1);
  const struct segment_command_64 * text = NULL, * linkedit = NULL;
  const struct symtab_command * symtab = NULL;
  guint8 is_text[256] = { 0 };
  guint nsect = 0;
  for (guint32 i = 0; i < h->ncmds; i++)
  {
    const struct load_command * lc = (const void *) p;
    if (lc->cmd == LC_SEGMENT_64)
    {
      const struct segment_command_64 * sc = (const void *) p;
      if (strncmp (sc->segname, "__TEXT", 16) == 0)
        text = sc;
      else if (strncmp (sc->segname, "__LINKEDIT", 16) == 0)
        linkedit = sc;
      const struct section_64 * sect = (const void *) (sc + 1);
      for (guint32 k = 0; k < sc->nsects; k++)
      {
        nsect++;
        char name[17];
        memcpy (name, sect[k].sectname, 16);
        name[16] = '\0';
        if (nsect < 256 && strstr (name, "__text") != NULL)
          is_text[nsect] = 1;
      }
    }
    else if (lc->cmd == LC_SYMTAB)
    {
      symtab = (const void *) p;
    }
    p += lc->cmdsize;
  }
  if (text == NULL)
    return NULL;
  GumAddress slide = (GumAddress) h - text->vmaddr;
  RtImage * im = g_new0 (RtImage, 1);
  im->lo = (GumAddress) h;
  im->hi = (GumAddress) h + text->vmsize;
  if (symtab != NULL && linkedit != NULL)
  {
    const guint8 * le = GSIZE_TO_POINTER (linkedit->vmaddr + slide -
        linkedit->fileoff);
    const struct nlist_64 * nl = (const void *) (le + symtab->symoff);
    const char * strs = (const char *) (le + symtab->stroff);
    im->syms = g_new (RtSym, symtab->nsyms + 1);
    im->all = g_new (RtSym, symtab->nsyms + 1);
    for (guint32 k = 0; k < symtab->nsyms; k++)
    {
      if ((nl[k].n_type & N_TYPE) != N_SECT || nl[k].n_value == 0 ||
          nl[k].n_un.n_strx >= symtab->strsize)
        continue;
      const char * nm = strs + nl[k].n_un.n_strx;
      if (nm[0] == '_')
        nm++;
      if (nm[0] == '\0')
        continue;
      RtSym sym = { nl[k].n_value + slide, nm };
      if ((nl[k].n_type & N_STAB) == 0)
        im->all[im->n_all++] = sym;
      if (nl[k].n_sect <= nsect && !is_text[nl[k].n_sect])
        continue;   /* Gum: a known section that is not __text */
      im->syms[im->n++] = sym;
    }
    rt_sort (im->syms, im->n);
    rt_sort (im->all, im->n_all);
  }
  return im;
}

static RtImage *
rt_image_for (GumAddress a)
{
  RtImage * found = NULL;
  g_mutex_lock (&g_rt_lock);
  for (guint i = 0; i < g_rt_images->len && found == NULL; i++)
  {
    RtImage * im = g_ptr_array_index (g_rt_images, i);
    if (a >= im->lo && a < im->hi)
      found = im;
  }
  g_mutex_unlock (&g_rt_lock);
  if (found != NULL || g_rt_infos == NULL)
    return found;
  const struct mach_header_64 * h = NULL;
  const struct dyld_image_info * arr = g_rt_infos->infoArray;
  guint32 n = arr != NULL ? g_rt_infos->infoArrayCount : 0;
  for (guint32 i = 0; i <= n && h == NULL; i++)
  {
    const struct mach_header_64 * c = i < n ?
        (const void *) arr[i].imageLoadAddress :
        (const void *) g_rt_infos->dyldImageLoadAddress;
    GumAddress size = rt_text_size (c);
    if (size != 0 && a >= (GumAddress) c && a < (GumAddress) c + size)
      h = c;
  }
  if (h == NULL)
    return NULL;
  RtImage * im = rt_parse (h);
  if (im == NULL)
    return NULL;
  g_mutex_lock (&g_rt_lock);
  for (guint i = 0; i < g_rt_images->len && found == NULL; i++)
  {
    RtImage * o = g_ptr_array_index (g_rt_images, i);
    if (a >= o->lo && a < o->hi)
      found = o;
  }
  if (found == NULL)
    g_ptr_array_add (g_rt_images, im);
  g_mutex_unlock (&g_rt_lock);
  if (found != NULL)
  {
    g_free (im->syms);
    g_free (im->all);
    g_free (im);
    return found;
  }
  return im;
}

/* closest symbol at or before a in a sorted table (symbolize's search) */
static void
rt_lookup (const RtSym * syms, guint n, GumAddress a, GumAddress * start,
    const char ** name)
{
  *start = 0;
  *name = NULL;
  if (n == 0)
    return;
  guint lo = 0, hi = n;
  while (hi - lo > 1)
  {
    guint mid = (lo + hi) / 2;
    if (syms[mid].addr <= a)
      lo = mid;
    else
      hi = mid;
  }
  if (syms[lo].addr <= a)
  {
    *start = syms[lo].addr;
    *name = syms[lo].name;
  }
}

/* The function holding a, as symbolize() finds it: Gum's closest symbol,
 * or dladdr's when that one starts closer to a */
static void
rt_func (GumAddress a, RtImage ** image, GumAddress * start, const char ** name)
{
  RtImage * m = rt_image_for (a);
  *image = m;
  *start = 0;
  *name = NULL;
  if (m == NULL)
    return;
  GumAddress dl_start;
  const char * dl_name;
  rt_lookup (m->syms, m->n, a, start, name);
  rt_lookup (m->all, m->n_all, a, &dl_start, &dl_name);
  if (dl_name != NULL && dl_start > *start && dl_start <= a)
  {
    *start = dl_start;
    *name = dl_name;
  }
}

/* Same function name once demangled: equal, or Itanium constructor or
 * destructor variants (C1/C2/C3, CI1/CI2, D0/D1/D2) of one name */
static gboolean
rt_same_name (const char * a, const char * b)
{
  if (a == NULL || b == NULL)
    return a == b;
  if (strcmp (a, b) == 0)
    return TRUE;
  if (a[0] != '_' || a[1] != 'Z')
    return FALSE;
  size_t n = strlen (a);
  if (strlen (b) != n)
    return FALSE;
  size_t diff = 0, at = 0;
  for (size_t i = 0; i < n; i++)
    if (a[i] != b[i])
    {
      diff++;
      at = i;
    }
  if (diff != 1 || at < 2 || !g_ascii_isdigit (a[at]) || !g_ascii_isdigit (b[at]))
    return FALSE;
  char c = a[at - 1];
  return c == 'C' || c == 'D' || (c == 'I' && a[at - 2] == 'C');
}

/* Same test as the report's tail_calls: the branch target (through a stub)
 * is the start of a function other than the one holding the branch at from */
static gboolean
cp_tail_test (GumAddress from, GumAddress branch_target)
{
  GumAddress target = resolve_stub (branch_target), tstart, fstart;
  RtImage * timage, * fimage;
  const char * tname, * fname;
  rt_func (target, &timage, &tstart, &tname);
  if (tstart == 0 || tstart != target)
    return FALSE;
  rt_func (from, &fimage, &fstart, &fname);
  return !(timage == fimage && rt_same_name (tname, fname));
}

/* Decided once per block (B, B.cond, CBZ/CBNZ, TBZ/TBNZ) or per BR (block,
 * target) pair, on its first taken execution; dump_stalker_report records
 * the report's own decision in tail_report, and cp_write counts
 * disagreements. */
static gboolean
cp_is_tail (Block * p)
{
  gint s = __atomic_load_n (&p->tail, __ATOMIC_RELAXED);
  if (s == 0)
  {
    s = cp_tail_test (p->start, p->b_target) ? 1 : 2;
    __atomic_store_n (&p->tail, s, __ATOMIC_RELAXED);
  }
  return s == 1;
}

static gboolean
cp_br_is_tail (BrTarget * e)
{
  gint s = __atomic_load_n (&e->tail, __ATOMIC_RELAXED);
  if (s == 0)
  {
    s = cp_tail_test (e->block->start, e->target) ? 1 : 2;
    __atomic_store_n (&e->tail, s, __ATOMIC_RELAXED);
  }
  return s == 1;
}

static void
cp_on_br (BrTarget * e)
{
  if (__atomic_load_n (&g_cp_frozen, __ATOMIC_RELAXED))
    return;
  CpThread * t = pthread_getspecific (g_cp_tls);
  if (t != NULL)
    t->br_entry = e;
}

/* a tail call: replace the top frame, keeping its return address */
static void
cp_tail (CpThread * t, GumAddress callee)
{
  GumAddress ra = 0;
  if (t->depth != 0)
  {
    ra = t->stack[t->depth - 1].ra;
    cp_pop (t);
  }
  cp_push (t, callee, ra);
}

static void
cp_on_blr (GumAddress target)
{
  if (__atomic_load_n (&g_cp_frozen, __ATOMIC_RELAXED))
    return;
  CpThread * t = pthread_getspecific (g_cp_tls);
  if (t != NULL)
    t->blr_target = target;
}

static void
cp_on_block (Block * b)
{
  if (G_UNLIKELY (__atomic_load_n (&g_cp_frozen, __ATOMIC_RELAXED)))
    return;
  CpThread * t = cp_thread ();
  if (t == NULL)
    return;
  /* busy, then frozen (both sequentially consistent): cp_freeze either sees
   * busy and waits, or this callout sees frozen and leaves */
  __atomic_store_n (&t->busy, 1, __ATOMIC_SEQ_CST);
  if (__atomic_load_n (&g_cp_frozen, __ATOMIC_SEQ_CST))
  {
    __atomic_store_n (&t->busy, 0, __ATOMIC_RELEASE);
    return;
  }
  Block * p = t->prev;
  if (p != NULL)
  {
    switch (p->term)
    {
      case TERM_CALL:
      {
        GumAddress ra = p->term_addr + 4;
        GumAddress target = p->bl_target != 0 ? p->bl_target : t->blr_target;
        if (b->start != ra || target == ra)
        {
          cp_push (t, b->start, ra);
        }
        else if (target != 0)
        {
          /* the callee ran outside Stalker */
          cp_push (t, target, ra);
          cp_pop (t);
        }
        t->blr_target = 0;
        break;
      }
      case TERM_RET:
        cp_ret (t, b->start);
        break;
      case TERM_B:
      case TERM_BCOND:
        if (b->start == p->b_target && cp_is_tail (p))
          cp_tail (t, b->start);
        break;
      case TERM_BR:
      {
        BrTarget * e = t->br_entry;
        t->br_entry = NULL;
        if (e != NULL && e->block == p && b->start == e->target &&
            cp_br_is_tail (e))
          cp_tail (t, b->start);
        break;
      }
      default:
        break;
    }
  }
  CpNode * n = &t->nodes[t->cur];
  n->insns += b->n_insn;
  n->flops += b->flops_dp + b->flops_sp + b->flops_hp;
  n->ld += b->ld;
  n->st += b->st;
  t->icount += b->n_insn;
  t->prev = b;
  __atomic_store_n (&t->busy, 0, __ATOMIC_RELEASE);
}

/* thread_tramp, after unfollowing: keep the name the thread gave itself */
static void
cp_thread_done (void)
{
  CpThread * t = pthread_getspecific (g_cp_tls);
  if (t == NULL)
    return;
  pthread_getname_np (pthread_self (), t->name, sizeof (t->name));
  t->done = TRUE;
}

/* Stop recording and wait until no thread is inside cp_on_block. A thread
 * still busy after 2 s is left out of the file (and reported). */
static void
cp_freeze (void)
{
  g_mutex_lock (&g_cp_lock);
  __atomic_store_n (&g_cp_frozen, 1, __ATOMIC_SEQ_CST);
  g_mutex_unlock (&g_cp_lock);
  for (guint i = 0; i < g_cp_threads->len; i++)
  {
    CpThread * t = g_ptr_array_index (g_cp_threads, i);
    for (int spin = 0; __atomic_load_n (&t->busy, __ATOMIC_SEQ_CST); spin++)
    {
      if (spin >= 2000)
      {
        t->skip = TRUE;
        fprintf (g_out, "# callpaths: thread %llu still running after 2 s; "
            "left out\n", (unsigned long long) t->tid);
        break;
      }
      g_usleep (1000);
    }
    if (!t->done && !t->is_main)   /* still running: ask libpthread */
      pthread_getname_np (t->self, t->name, sizeof (t->name));
  }
}

static void
cp_write_u64s (FILE * f, const char * key, const guint64 * v, guint64 n,
    gboolean last)
{
  fprintf (f, "\"%s\":[", key);
  for (guint64 i = 0; i < n; i++)
    fprintf (f, i ? ",%llu" : "%llu", (unsigned long long) v[i]);
  fprintf (f, "]%s", last ? "" : ",");
}

static void
cp_write (const char * path)
{
  /* frames: one per distinct function name */
  guint nk = g_cp_faddr->len;
  guint32 * canon = g_new0 (guint32, nk + 1);
  GHashTable * ids = g_hash_table_new (g_str_hash, g_str_equal);
  GPtrArray * names = g_ptr_array_new_with_free_func (g_free);
  for (guint k = 0; k < nk; k++)
  {
    GumAddress a = g_array_index (g_cp_faddr, GumAddress, k);
    if (a == g_main_tramp && g_main_addr != 0)
      a = g_main_addr;    /* main's frame is entered through the trampoline */
    char * s = symbolize (resolve_stub (a), NULL);
    gpointer id = g_hash_table_lookup (ids, s);
    if (id == NULL)
    {
      g_ptr_array_add (names, s);
      id = GUINT_TO_POINTER (names->len);
      g_hash_table_insert (ids, s, id);
    }
    else
    {
      g_free (s);
    }
    canon[k] = GPOINTER_TO_UINT (id) - 1;
  }

  /* nodes: each thread's tree with same-function siblings merged; a
   * parent always comes before its children */
  GArray * out = g_array_new (FALSE, TRUE, sizeof (CpNode));
  guint32 ** remap = g_new0 (guint32 *, g_cp_threads->len);
  guint32 * root = g_new0 (guint32, g_cp_threads->len);
  for (guint ti = 0; ti < g_cp_threads->len; ti++)
  {
    CpThread * t = g_ptr_array_index (g_cp_threads, ti);
    if (t->skip)
      continue;
    guint32 base = out->len;
    root[ti] = base;
    remap[ti] = g_new (guint32, t->n_nodes);
    CpMap merged = { 0 };
    for (guint32 i = 0; i < t->n_nodes; i++)
    {
      const CpNode * o = &t->nodes[i];
      guint32 idx;
      if (i == 0)
      {
        CpNode r = { G_MAXUINT32, G_MAXUINT32 };
        idx = out->len;
        g_array_append_val (out, r);
      }
      else
      {
        guint32 parent = remap[ti][o->parent], frame = canon[o->fkey];
        guint64 key = (((guint64) (parent - base) << 32) | frame) + 1;
        if (!cp_map_get (&merged, key, &idx))
        {
          CpNode c = { parent, frame };
          idx = out->len;
          g_array_append_val (out, c);
          cp_map_put (&merged, key, idx);
        }
      }
      remap[ti][i] = idx;
      CpNode * d = &g_array_index (out, CpNode, idx);
      d->calls += o->calls;
      d->insns += o->insns;
      d->flops += o->flops;
      d->ld += o->ld;
      d->st += o->st;
    }
    cp_map_free (&merged);
  }

  FILE * f = fopen (path, "w");
  if (f == NULL)
  {
    fprintf (g_out, "# cannot write FPROF_CALLPATHS=%s\n", path);
  }
  else
  {
    setvbuf (f, NULL, _IOFBF, 1 << 20);
    fprintf (f, "{\"schema\":\"dbtp.callpaths/1\",\"tool\":\"frida\","
        "\"event_limit\":%llu,\n\"frames\":[", (unsigned long long) g_cp_limit);
    for (guint i = 0; i < names->len; i++)
    {
      const char * s = g_ptr_array_index (names, i);
      const char * bang = strchr (s, '!');
      char * module = bang != NULL ? g_strndup (s, bang - s) : g_strdup ("?");
      fprintf (f, "%s{\"name\":", i ? "," : "");
      json_write_str (f, bang != NULL ? bang + 1 : s);
      fprintf (f, ",\"module\":");
      json_write_str (f, module);
      fprintf (f, "}");
      g_free (module);
    }
    guint64 nn = out->len;
    guint64 * col = g_new (guint64, nn + 1);
    fprintf (f, "],\n\"nodes\":{\"parent\":[");
    for (guint64 i = 0; i < nn; i++)
    {
      guint32 p = g_array_index (out, CpNode, i).parent;
      fprintf (f, i ? ",%lld" : "%lld", p == G_MAXUINT32 ? -1LL : (long long) p);
    }
    fprintf (f, "],\"frame\":[");
    for (guint64 i = 0; i < nn; i++)
    {
      guint32 p = g_array_index (out, CpNode, i).fkey;
      fprintf (f, i ? ",%lld" : "%lld", p == G_MAXUINT32 ? -1LL : (long long) p);
    }
    fprintf (f, "],");
#define CP_COLUMN(key, field, last) \
    for (guint64 i = 0; i < nn; i++) \
      col[i] = g_array_index (out, CpNode, i).field; \
    cp_write_u64s (f, key, col, nn, last);
    CP_COLUMN ("calls", calls, FALSE)
    CP_COLUMN ("instructions", insns, FALSE)
    CP_COLUMN ("flops", flops, FALSE)
    CP_COLUMN ("bytes_read", ld, FALSE)
    CP_COLUMN ("bytes_written", st, TRUE)
#undef CP_COLUMN
    g_free (col);
    fprintf (f, "},\n\"threads\":[");
    guint64 events = 0, unmatched = 0;
    guint written = 0, worker = 0;
    gboolean capped_any = FALSE;
    for (guint ti = 0; ti < g_cp_threads->len; ti++)
    {
      CpThread * t = g_ptr_array_index (g_cp_threads, ti);
      if (!t->is_main)
        worker++;
      if (t->skip)
        continue;
      char label[96];
      if (t->is_main)
        g_strlcpy (label, "main", sizeof (label));
      else if (t->name[0] != '\0')
        g_snprintf (label, sizeof (label), "thread %u (%s)", worker, t->name);
      else
        g_snprintf (label, sizeof (label), "thread %u", worker);
      gboolean capped = t->ev_total > t->n_ev;
      fprintf (f, "%s\n{\"id\":%llu,\"label\":", written++ ? "," : "",
          (unsigned long long) t->tid);
      json_write_str (f, label);
      fprintf (f, ",\"root\":%u,\"instructions\":%llu,\"events\":{\"kind\":[",
          root[ti], (unsigned long long) t->icount);
      for (guint64 i = 0; i < t->n_ev; i++)
        fprintf (f, i ? ",%u" : "%u", t->ev_kind[i]);
      fprintf (f, "],\"node\":[");
      for (guint64 i = 0; i < t->n_ev; i++)
        fprintf (f, i ? ",%u" : "%u", remap[ti][t->ev_node[i]]);
      fprintf (f, "],");
      cp_write_u64s (f, "icount", t->ev_icount, t->n_ev, TRUE);
      fprintf (f, "},\"events_total\":%llu,\"capped\":%s,"
          "\"unmatched_returns\":%llu}", (unsigned long long) t->ev_total,
          capped ? "true" : "false", (unsigned long long) t->unmatched);
      events += t->ev_total;
      unmatched += t->unmatched;
      capped_any |= capped;
      for (guint i = 0; i < MIN (t->unmatched, G_N_ELEMENTS (t->unmatched_at)); i++)
      {
        char * s = symbolize (t->unmatched_at[i], NULL);
        fprintf (g_out, "# callpaths: %s: unmatched return to 0x%llx (%s)\n",
            label, (unsigned long long) t->unmatched_at[i], s);
        g_free (s);
      }
    }
    fprintf (f, "\n]}\n");
    fclose (f);
    /* the run-time tail-call test against the report's own rule */
    guint64 tail_blocks = 0, tail_execs = 0, bad_blocks = 0, bad_execs = 0;
    for (guint i = 0; i < g_blocks->len; i++)
    {
      Block * b = g_ptr_array_index (g_blocks, i);
      if (b->tail == 0)
        continue;
      tail_blocks++;
      tail_execs += b->exec;
      if ((b->tail == 1) == (b->tail_report == 1))
        continue;
      if (bad_blocks < 5)
      {
        char * from = symbolize (b->start, NULL);
        char * to = symbolize (resolve_stub (b->b_target), NULL);
        fprintf (g_out, "# callpaths: B at 0x%llx (%s) to %s: run-time test %s, "
            "report %s, %llu executions\n", (unsigned long long) b->term_addr,
            from, to, b->tail == 1 ? "tail call" : "no tail call",
            b->tail_report == 1 ? "tail call" : "no tail call",
            (unsigned long long) b->exec);
        g_free (from);
        g_free (to);
      }
      bad_blocks++;
      bad_execs += b->exec;
    }
    /* stub blocks: the call tree credits them to the callee's frame, the
     * report to whichever function the stub section follows */
    guint64 stub_blocks = 0, stub_insns = 0;
    for (guint i = 0; i < g_blocks->len; i++)
    {
      Block * b = g_ptr_array_index (g_blocks, i);
      if (b->exec != 0 && resolve_stub (b->start) != b->start)
      {
        stub_blocks++;
        stub_insns += b->exec * b->n_insn;
      }
    }
    fprintf (g_out, "# callpaths: %llu stub blocks ran %llu instructions (in the "
        "callee's frame here; the report counts them for the function before "
        "the stubs)\n", (unsigned long long) stub_blocks,
        (unsigned long long) stub_insns);
    fprintf (g_out, "# callpaths: tail-call test made at run time for %llu B, "
        "B.cond, CBZ/CBNZ, TBZ/TBNZ blocks (%llu executions); %llu blocks "
        "(%llu executions) disagree with the report's tail_calls rule\n",
        (unsigned long long) tail_blocks, (unsigned long long) tail_execs,
        (unsigned long long) bad_blocks, (unsigned long long) bad_execs);
    guint64 br_pairs = 0, br_execs = 0, br_tail = 0, br_tail_execs = 0;
    guint64 br_bad = 0, br_bad_execs = 0;
    GPtrArray * brs = br_snapshot ();
    for (guint i = 0; i < brs->len; i++)
    {
      BrTarget * e = g_ptr_array_index (brs, i);
      if (e->tail == 0)
        continue;
      br_pairs++;
      br_execs += e->n;
      if (e->tail == 1)
      {
        br_tail++;
        br_tail_execs += e->n;
      }
      if ((e->tail == 1) == (e->tail_report == 1))
        continue;
      if (br_bad < 5)
      {
        char * from = symbolize (e->block->start, NULL);
        char * to = symbolize (resolve_stub (e->target), NULL);
        fprintf (g_out, "# callpaths: BR at 0x%llx (%s) to 0x%llx (%s): "
            "run-time test %s, report %s, %llu executions\n",
            (unsigned long long) e->block->term_addr, from,
            (unsigned long long) e->target, to,
            e->tail == 1 ? "tail call" : "no tail call",
            e->tail_report == 1 ? "tail call" : "no tail call",
            (unsigned long long) e->n);
        g_free (from);
        g_free (to);
      }
      br_bad++;
      br_bad_execs += e->n;
    }
    g_ptr_array_free (brs, TRUE);
    fprintf (g_out, "# callpaths: tail-call test made at run time for %llu BR "
        "(block, target) pairs (%llu executions), %llu of them tail calls "
        "(%llu executions); %llu pairs (%llu executions) disagree with the "
        "report's tail_calls rule\n", (unsigned long long) br_pairs,
        (unsigned long long) br_execs, (unsigned long long) br_tail,
        (unsigned long long) br_tail_execs, (unsigned long long) br_bad,
        (unsigned long long) br_bad_execs);
    fprintf (g_out, "# callpaths: wrote %s: threads=%u frames=%u nodes=%llu "
        "events_total=%llu capped=%s unmatched_returns=%llu\n", path, written,
        names->len, (unsigned long long) nn, (unsigned long long) events,
        capped_any ? "yes" : "no", (unsigned long long) unmatched);
  }
  for (guint ti = 0; ti < g_cp_threads->len; ti++)
    g_free (remap[ti]);
  g_free (remap);
  g_free (root);
  g_array_free (out, TRUE);
  g_hash_table_destroy (ids);
  g_ptr_array_free (names, TRUE);
  g_free (canon);
}

/* FPROF_JSON=<file>: the whole report as JSON (schema fprof.stalker/1):
 * every function with all counters, totals, and the full CPython table. */
static void
write_stalker_json (const char * path, GPtrArray * funcs, GList * py_rows,
    double secs, guint64 distinct, guint64 tot_blocks, guint64 tot_insn,
    guint64 tot_dp, guint64 tot_sp, guint64 tot_hp, guint64 tot_ld,
    guint64 tot_st, const guint64 * tot_cls)
{
  FILE * jf = fopen (path, "w");
  if (jf == NULL)
  {
    fprintf (g_out, "# cannot write FPROF_JSON=%s\n", path);
    return;
  }
  fprintf (jf, "{\"schema\":\"fprof.stalker/1\",\"svl_bytes\":%u,"
      "\"threads_followed\":%d,\"stalked_seconds\":%.6f,\n", g_svl_bytes,
      g_threads_followed + 1, secs);
  fprintf (jf, "\"calls_definition\":");
  json_write_str (jf, "BL/BLR executions targeting the function (through a "
      "stub: its target) plus tail calls: taken B, B.cond, CBZ/CBNZ, TBZ/TBNZ "
      "and BR (any PAC form) to the function start from another function");
  fprintf (jf, ",\"entries_definition\":");
  json_write_str (jf, "executions of the block at the function start");
  fprintf (jf, ",\n\"totals\":{\"block_execs\":%llu,\"distinct_blocks\":%llu,"
      "\"insns\":%llu,\"flops_dp\":%llu,\"flops_sp\":%llu,\"flops_hp\":%llu,"
      "\"ld_bytes\":%llu,\"st_bytes\":%llu,\"mix\":{",
      (unsigned long long) tot_blocks, (unsigned long long) distinct,
      (unsigned long long) tot_insn, (unsigned long long) tot_dp,
      (unsigned long long) tot_sp, (unsigned long long) tot_hp,
      (unsigned long long) tot_ld, (unsigned long long) tot_st);
  for (int c = 0; c < C_N; c++)
    fprintf (jf, "%s\"%s\":%llu", c ? "," : "", cls_names[c],
        (unsigned long long) tot_cls[c]);
  fprintf (jf, "}},\n\"functions\":[\n");
  for (guint i = 0; i < funcs->len; i++)
  {
    Func * f = g_ptr_array_index (funcs, i);
    const char * bang = strchr (f->name, '!');
    char * module = bang != NULL ? g_strndup (f->name, bang - f->name) :
        g_strdup ("?");
    fprintf (jf, "%s{\"module\":", i ? ",\n" : "");
    json_write_str (jf, module);
    fprintf (jf, ",\"name\":");
    json_write_str (jf, bang != NULL ? bang + 1 : f->name);
    fprintf (jf, ",\"start\":\"0x%llx\",\"calls\":%llu,\"entries\":%llu,"
        "\"tail_calls\":%llu,\"distinct_blocks\":%llu,\"block_execs\":%llu,"
        "\"insns\":%llu,\"flops_dp\":%llu,\"flops_sp\":%llu,\"flops_hp\":%llu,"
        "\"fp_arith_insns\":%llu,\"ld_bytes\":%llu,\"st_bytes\":%llu,"
        "\"sve_sme_insns\":%llu,\"fmopa\":%llu,\"mix\":{",
        (unsigned long long) f->start, (unsigned long long) f->calls,
        (unsigned long long) f->entries, (unsigned long long) f->tail_calls,
        (unsigned long long) f->blocks_distinct,
        (unsigned long long) f->block_execs, (unsigned long long) f->insns,
        (unsigned long long) f->flops_dp, (unsigned long long) f->flops_sp,
        (unsigned long long) f->flops_hp, (unsigned long long) f->fp_arith,
        (unsigned long long) f->ld, (unsigned long long) f->st,
        (unsigned long long) f->smeop, (unsigned long long) f->fmopa);
    gboolean first = TRUE;
    for (int c = 0; c < C_N; c++)
      if (f->cls[c] != 0)
      {
        fprintf (jf, "%s\"%s\":%llu", first ? "" : ",", cls_names[c],
            (unsigned long long) f->cls[c]);
        first = FALSE;
      }
    fprintf (jf, "}}");
    g_free (module);
  }
  fprintf (jf, "\n],\n\"python\":");
  if (g_pyo == NULL)
  {
    fprintf (jf, "null");
  }
  else
  {
    fprintf (jf, "{\"calls_definition\":\"observed CPython frame pushes\","
        "\"rows\":[\n");
    gboolean first = TRUE;
    for (GList * l = py_rows; l != NULL; l = l->next)
    {
      PyFunc * f = l->data;
      fprintf (jf, "%s{\"qualname\":", first ? "" : ",\n");
      first = FALSE;
      json_write_str (jf, f->name);
      fprintf (jf, ",\"file\":");
      json_write_str (jf, f->file);
      fprintf (jf, ",\"line\":%d,\"calls\":%llu,\"block_execs\":%llu,"
          "\"insns\":%llu,\"flops_dp\":%llu,\"flops_sp\":%llu,"
          "\"flops_hp\":%llu,\"fp_arith_insns\":%llu,\"ld_bytes\":%llu,"
          "\"st_bytes\":%llu}", f->firstlineno,
          (unsigned long long) f->calls, (unsigned long long) f->blocks,
          (unsigned long long) f->insns, (unsigned long long) f->flops_dp,
          (unsigned long long) f->flops_sp, (unsigned long long) f->flops_hp,
          (unsigned long long) f->fp_arith, (unsigned long long) f->ld,
          (unsigned long long) f->st);
    }
    fprintf (jf, "\n]}");
  }
  fprintf (jf, "\n}\n");
  fclose (jf);
}

static void
dump_stalker_report (void)
{
  GList * py_rows = NULL;   /* merged CPython rows, for the JSON report */
  GHashTable * funcs = g_hash_table_new (g_str_hash, g_str_equal);
  GHashTable * mn_all = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  guint64 tot_insn = 0, tot_blocks = 0, tot_cls[C_N] = { 0 };
  guint64 tot_dp = 0, tot_sp = 0, tot_hp = 0, tot_ld = 0, tot_st = 0;
  guint64 distinct = 0;

  for (guint i = 0; i < g_blocks->len; i++)
  {
    Block * b = g_ptr_array_index (g_blocks, i);
    if (b->exec == 0)
      continue;
    Func * f = func_get (funcs, b->start);
    if (b->exec > 0)
    {
      f->blocks_distinct++;
      distinct++;
    }
    f->block_execs += b->exec;
    if (b->start == f->start)
      f->entries += b->exec;
    f->insns += b->exec * b->n_insn;
    for (int c = 0; c < C_N; c++)
    {
      f->cls[c] += b->exec * b->n_cls[c];
      tot_cls[c] += b->exec * b->n_cls[c];
    }
    f->flops_dp += b->exec * b->flops_dp;
    f->flops_sp += b->exec * b->flops_sp;
    f->flops_hp += b->exec * b->flops_hp;
    f->fp_arith += b->exec * b->n_fp_arith;
    f->ld += b->exec * b->ld;
    f->st += b->exec * b->st;
    f->smeop += b->exec * b->n_smeop;
    f->fmopa += b->exec * b->n_fmopa;
    for (guint j = 0; j < b->n_mn; j++)
    {
      mn_add (f->mn, b->mn[j], b->exec);
      mn_add (mn_all, b->mn[j], b->exec);
    }
    tot_insn += b->exec * b->n_insn;
    tot_blocks += b->exec;
    tot_dp += b->exec * b->flops_dp;
    tot_sp += b->exec * b->flops_sp;
    tot_hp += b->exec * b->flops_hp;
    tot_ld += b->exec * b->ld;
    tot_st += b->exec * b->st;
    if (b->bl_target != 0 && b->exec > 0)
    {
      /* calls through a stub count for the stub's target, not for the
       * function the stub address happens to follow */
      Func * callee = func_get (funcs, resolve_stub (b->bl_target));
      callee->calls += b->exec;
    }
    if (b->b_target != 0 && b->exec > 0)
    {
      /* B, B.cond, CBZ/CBNZ, TBZ/TBNZ to the start of another function: a
       * tail call each time it is taken */
      GumAddress t = resolve_stub (b->b_target);
      Func * callee = func_get (funcs, t);
      guint64 n = b->term == TERM_BCOND ? b->taken : b->exec;
      b->tail_report = callee != f && callee->start == t ? 1 : 2;
      if (callee != f && callee->start == t)
      {
        callee->calls += n;
        callee->tail_calls += n;
      }
    }
  }
  {
    /* BR and its PAC forms (outside stubs) to the start of another
     * function: a tail call */
    GPtrArray * brs = br_snapshot ();
    for (guint i = 0; i < brs->len; i++)
    {
      BrTarget * e = g_ptr_array_index (brs, i);
      Func * f = func_get (funcs, e->block->start);
      GumAddress t = resolve_stub (e->target);
      Func * callee = func_get (funcs, t);
      e->tail_report = callee != f && callee->start == t ? 1 : 2;
      if (e->tail_report == 1)
      {
        callee->calls += e->n;
        callee->tail_calls += e->n;
      }
    }
    g_ptr_array_free (brs, TRUE);
  }
  GHashTableIter it;
  gpointer k, v;
  g_hash_table_iter_init (&it, g_blr);
  while (g_hash_table_iter_next (&it, &k, &v))
  {
    Func * callee = func_get (funcs, resolve_stub (GPOINTER_TO_SIZE (k)));
    callee->calls += GPOINTER_TO_SIZE (v);
  }

  double secs = (double) (g_t1 - g_t0);
  mach_timebase_info_data_t tb;
  mach_timebase_info (&tb);
  secs = secs * tb.numer / tb.denom / 1e9;

  fprintf (g_out, "# fprof stalker report (frida-gum source build)\n");
  fprintf (g_out, "svl_bytes=%u threads_followed=%d stalked_seconds=%.3f\n",
      g_svl_bytes, g_threads_followed + 1, secs);
  fprintf (g_out, "totals: block_execs=%llu distinct_blocks=%llu insns=%llu "
      "flops_dp=%llu flops_sp=%llu flops_hp=%llu ld_bytes=%llu st_bytes=%llu\n",
      (unsigned long long) tot_blocks, (unsigned long long) distinct,
      (unsigned long long) tot_insn, (unsigned long long) tot_dp,
      (unsigned long long) tot_sp, (unsigned long long) tot_hp,
      (unsigned long long) tot_ld, (unsigned long long) tot_st);
  fprintf (g_out, "mix:");
  for (int c = 0; c < C_N; c++)
    fprintf (g_out, " %s=%llu", cls_names[c], (unsigned long long) tot_cls[c]);
  fprintf (g_out, "\nmnemonics (top 30):");
  print_mn_top (mn_all, 30, " ");

  GPtrArray * arr = g_ptr_array_new ();
  g_hash_table_iter_init (&it, funcs);
  while (g_hash_table_iter_next (&it, &k, &v))
    g_ptr_array_add (arr, v);
  g_ptr_array_sort (arr, func_cmp);
  const char * topenv = getenv ("FPROF_TOP");
  int top = topenv != NULL ? atoi (topenv) : 40;
  fprintf (g_out, "\n# functions by instructions (top %d); calls = BL/BLR "
      "executions targeting the function (through a stub: its target) plus "
      "tail calls (taken B, B.cond, CBZ/CBNZ, TBZ/TBNZ and BR to the function "
      "start from another function); entries = executions of the block at the "
      "function start\n", top);
  fprintf (g_out, "function\tcalls\tentries\ttail_calls\tdistinct_blocks\t"
      "block_execs\tinsns\tflops_dp\tflops_sp\tflops_hp\tfp_arith_insns\t"
      "ld_bytes\tst_bytes\tsve_sme_insns\tfmopa\tmix\n");
  for (guint i = 0; i < arr->len && (int) i < top; i++)
  {
    Func * f = g_ptr_array_index (arr, i);
    fprintf (g_out, "%s\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t"
        "%llu\t%llu\t%llu\t%llu\t%llu\t", f->name,
        (unsigned long long) f->calls, (unsigned long long) f->entries,
        (unsigned long long) f->tail_calls,
        (unsigned long long) f->blocks_distinct,
        (unsigned long long) f->block_execs, (unsigned long long) f->insns,
        (unsigned long long) f->flops_dp, (unsigned long long) f->flops_sp,
        (unsigned long long) f->flops_hp, (unsigned long long) f->fp_arith,
        (unsigned long long) f->ld, (unsigned long long) f->st,
        (unsigned long long) f->smeop, (unsigned long long) f->fmopa);
    for (int c = 0; c < C_N; c++)
      if (f->cls[c] != 0)
        fprintf (g_out, "%s=%llu,", cls_names[c],
            (unsigned long long) f->cls[c]);
    fprintf (g_out, "\n");
  }
  const char * watch = getenv ("FPROF_WATCH");
  if (watch != NULL)
  {
    char ** names = g_strsplit (watch, ",", -1);
    fprintf (g_out, "\n# watched functions (exact name match after module!)\n");
    for (char ** n = names; *n != NULL; n++)
    {
      for (guint i = 0; i < arr->len; i++)
      {
        Func * f = g_ptr_array_index (arr, i);
        const char * bang = strchr (f->name, '!');
        const char * base = bang != NULL ? bang + 1 : f->name;
        if (strcmp (base, *n) == 0 || strstr (base, *n) == base)
        {
          fprintf (g_out, "%s calls=%llu entries=%llu tail_calls=%llu distinct_blocks=%llu "
              "block_execs=%llu insns=%llu flops_dp=%llu flops_sp=%llu "
              "fp_arith=%llu ld=%llu st=%llu sve_sme=%llu fmopa=%llu\n",
              f->name, (unsigned long long) f->calls,
              (unsigned long long) f->entries,
              (unsigned long long) f->tail_calls,
              (unsigned long long) f->blocks_distinct,
              (unsigned long long) f->block_execs,
              (unsigned long long) f->insns,
              (unsigned long long) f->flops_dp,
              (unsigned long long) f->flops_sp,
              (unsigned long long) f->fp_arith, (unsigned long long) f->ld,
              (unsigned long long) f->st, (unsigned long long) f->smeop,
              (unsigned long long) f->fmopa);
          print_mn_top (f->mn, 16, "    mnemonics: ");
        }
      }
    }
    g_strfreev (names);
  }
  if (g_pyo != NULL)
  {
    fprintf (g_out, "\n# Python attribution (current CPython frame at each "
        "block execution; calls = observed frame pushes)\n");
    fprintf (g_out, "qualname\tfile:line\tcalls\tblock_execs\tinsns\t"
        "flops_dp\tflops_sp\tflops_hp\tfp_arith_insns\tld_bytes\tst_bytes\n");
    const char * py_all = getenv ("FPROF_PY_ALL");
    gboolean all = py_all != NULL && py_all[0] == '1';
    GHashTable * merged = g_hash_table_new (g_str_hash, g_str_equal);
    GList * vals = NULL;
    for (guint i = 0; i < g_pyfunc_all->len; i++)
    {
      PyFunc * f = g_ptr_array_index (g_pyfunc_all, i);
      char * key = g_strdup_printf ("%s|%s|%d", f->name, f->file,
          f->firstlineno);
      PyFunc * m = g_hash_table_lookup (merged, key);
      if (m == NULL)
      {
        m = g_new0 (PyFunc, 1);
        *m = *f;
        g_hash_table_insert (merged, key, m);
        vals = g_list_prepend (vals, m);
        continue;
      }
      g_free (key);
      m->calls += f->calls; m->blocks += f->blocks; m->insns += f->insns;
      m->flops_dp += f->flops_dp; m->flops_sp += f->flops_sp;
      m->flops_hp += f->flops_hp;
      m->fp_arith += f->fp_arith; m->ld += f->ld; m->st += f->st;
    }
    vals = g_list_prepend (vals, &g_py_native);
    for (GList * l = vals; l != NULL; l = l->next)
    {
      PyFunc * f = l->data;
      if (!all && f->insns < 1000 && f->calls < 10)
        continue;
      fprintf (g_out, "%s\t%s:%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t"
          "%llu\t%llu\n",
          f->name, f->file, f->firstlineno, (unsigned long long) f->calls,
          (unsigned long long) f->blocks, (unsigned long long) f->insns,
          (unsigned long long) f->flops_dp, (unsigned long long) f->flops_sp,
          (unsigned long long) f->flops_hp, (unsigned long long) f->fp_arith,
          (unsigned long long) f->ld, (unsigned long long) f->st);
    }
    py_rows = vals;
  }
  const char * jpath = getenv ("FPROF_JSON");
  if (jpath != NULL)
    write_stalker_json (jpath, arr, py_rows, secs, distinct, tot_blocks,
        tot_insn, tot_dp, tot_sp, tot_hp, tot_ld, tot_st, tot_cls);
  g_list_free (py_rows);
  fflush (g_out);
}

/* ------------------------------------------------------------------ */
/* Metal hooks (Interceptor on ObjC method IMPs)                       */
/* ------------------------------------------------------------------ */
static GHashTable * g_pipe_names;   /* pipeline ptr -> char* */
static GHashTable * g_enc_pipe;     /* encoder ptr -> pipeline ptr */
static GHashTable * g_kernel_counts;/* name -> count */
static GHashTable * g_hooked_imps;
static GumBacktracer * g_bt;
static guint64 g_dispatch_n, g_commit_n;
static gboolean g_metal_hooked = FALSE;

typedef struct { int kind; const char * sel; } HookSpec;
enum { H_DISPATCH_TG, H_DISPATCH_T, H_DISPATCH_IND, H_SETPIPE, H_NEWPIPE_FN,
    H_NEWPIPE_DESC, H_COMMIT, H_NEWPIPE_FN_OPT, H_SETBYTES,
    /* metal2: */ H_NEWLIB_SRC, H_NEWFN_NAME, H_SETBUFFER,
    H_BLIT_COPY, H_EXEC_ICB,
    H_ENDENCODING, H_SETBUFFER_OFFSET,
    /* metallib provenance: */ H_NEWLIB_URL, H_NEWLIB_DATA, H_NEWLIB_DEFAULT,
    /* function constants: */ H_NEWFN_CONSTANTS,
    /* batch buffer setter: */ H_SETBUFFERS,
    /* unhooked setter counts: */
    H_COUNT_TEXTURE, H_COUNT_TEXTURES_RANGE,
    H_COUNT_SAMPLER, H_COUNT_SAMPLERS_RANGE,
    H_COUNT_THREADGROUP_MEM, H_COUNT_BUFFER_STRIDE,
    /* MTLFunctionConstantValues setters: */
    H_SETCONSTVAL_IDX,    /* setConstantValue:type:atIndex: */
    H_SETCONSTVAL_NAME,   /* setConstantValue:type:withName: */
    H_SETCONSTVAL_RANGE,  /* setConstantValues:type:withRange: */
    H_SETCONSTVAL_RESET,  /* reset */
    H_NEWLIB_FILE,        /* newLibraryWithFile:error: (deprecated, used by MLX) */
    H_NEWFN_DESC,         /* newFunctionWithDescriptor:error: (used by MLX for JIT steel/rope/sdpa) */
    H_NEW_ENCODER         /* -[MTLCommandBuffer computeCommandEncoder*|blitCommandEncoder*] */
    };

/* Unified per-encoder argument slot: last writer wins, cleared at endEncoding */
typedef enum { SLOT_NONE = 0, SLOT_BUFFER = 1, SLOT_BYTES = 2 } SlotKind;
typedef struct {
  SlotKind kind;
  /* buffer (SLOT_BUFFER) */
  guint64  buf_len;
  guint64  buf_offset;
  gpointer buf_obj;
  guint64  buf_gpu_addr;
  char *   buf_small_hex;
  /* inline bytes (SLOT_BYTES) */
  guint32  bytes_len;
  guint8   bytes_data[96];
  char *   bytes_hex;
} EncSlot;
static GHashTable * g_enc_slots;   /* enc_ptr -> EncSlot[32] (metal2 only) */
/* Original metal mode keeps its own inline-bytes table (used for GEMM params) */
typedef struct { gsize len; guint8 data[96]; char * hex; } BytesSlot;
static GHashTable * g_enc_bytes;   /* encoder -> BytesSlot[32] (original metal mode) */
static guint64 g_gemm_flops_total;

static const char *
ns_utf8 (id s)
{
  if (s == NULL)
    return NULL;
  return ((const char * (*) (id, SEL)) objc_msgSend) (s,
      sel_registerName ("UTF8String"));
}

/* ------------------------------------------------------------------ */
/* Metal hook v2: in-process aggregation, source capture, GPU time    */
/* ------------------------------------------------------------------ */

static void
sha256_hex (const void * data, size_t len, char out[65])
{
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256 (data, (CC_LONG) len, d);
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
    snprintf (out + 2 * i, 3, "%02x", d[i]);
  out[64] = '\0';
}

static void
json_write_str (FILE * f, const char * s)
{
  fputc ('"', f);
  if (s != NULL) {
    for (const char * p = s; *p; p++) {
      if (*p == '"' || *p == '\\') fputc ('\\', f);
      if ((unsigned char)*p < 0x20) {
        if (*p == '\n') { fputs ("\\n", f); continue; }
        if (*p == '\r') { fputs ("\\r", f); continue; }
        if (*p == '\t') { fputs ("\\t", f); continue; }
        fprintf (f, "\\u%04x", (unsigned char)*p); continue;
      }
      fputc (*p, f);
    }
  }
  fputc ('"', f);
}

typedef struct {
  int   kind;        /* 0=TG 1=T 2=IND */
  gsize grid[3];
  gsize tg[3];
} ShapeKey2;

typedef struct {
  ShapeKey2 key;
  guint64   count;
} ShapeEntry2;

typedef struct {
  GumReturnAddressArray ra;
  guint64 id;              /* cs_hash2 (ra): "id" in JSON, matches sequence[].call_site */
  guint64 count;
  gboolean sym_done;
  char frames[8][256];
} CSEntry2;

/* one entry from MTLFunctionConstantValues */
typedef struct {
  guint32  index;     /* set by atIndex: variant (by_name==FALSE) */
  gboolean by_name;  /* TRUE if set by withName: */
  char     name[128]; /* non-empty when by_name==TRUE */
  guint32  mtype;     /* MTLDataType numeric */
  guint32  len;       /* bytes captured (capped at 32) */
  guint8   data[32];
} ConstVal2;

static guint32
metal_datatype_size (guint32 t)
{
  /* sizes by MTLDataType numeric value; 0 means "unknown / not a scalar" */
  static const guint32 s[] = {
    /* 0-2:  None, Struct, Array   */ 0,0,0,
    /* 3-6:  Float..Float4         */ 4,8,12,16,
    /* 7-15: Float2x2..Float4x4    */ 16,24,32,24,36,48,32,48,64,
    /* 16-19:Half..Half4            */ 2,4,6,8,
    /* 20-28:Half2x2..Half4x4      */ 4,6,8,6,9,12,8,12,16,
    /* 29-32:Int..Int4              */ 4,8,12,16,
    /* 33-36:UInt..UInt4            */ 4,8,12,16,
    /* 37-40:Short..Short4          */ 2,4,6,8,
    /* 41-44:UShort..UShort4        */ 2,4,6,8,
    /* 45-48:Char..Char4            */ 1,2,3,4,
    /* 49-52:UChar..UChar4          */ 1,2,3,4,
    /* 53-56:Bool..Bool4            */ 1,2,3,4,
  };
  if (t < sizeof(s)/sizeof(s[0])) return s[t];
  return 0;  /* unknown type — caller marks capture incomplete */
}

typedef struct {
  char    function[256];
  char    src_sha256[65];   /* empty if no source */
  char    src_path[512];    /* e.g. "kernels/<sha256>.metal" */
  char    lib_sha256[65];   /* sha256 of metallib binary (URL/data/default hooks) */
  char    lib_path[512];    /* filesystem path of metallib (from URL/default hooks) */
  char    const_hash[65];   /* sha256(constants description) for newFunctionWithName:constantValues: */
  char    pipeline_id[65];  /* sha256(lib_id|function|const_hash), computed lazily */
  guint64 total_launches;
  /* shape → ShapeEntry2* (hash key: shape_hash2()) */
  GHashTable * shapes;
  /* buffer slot aggregate (index had SLOT_BUFFER as last write) */
  struct { guint64 bmin, bmax, omax; gboolean seen; char * small_hex; } bufs[32];
  /* constant slot aggregate (index had SLOT_BYTES as last write) */
  struct { guint32 len; guint8 sample[16]; gboolean seen; char * hex; } consts[32];
  /* per-slot last-seen kind across all dispatches (SLOT_NONE/BUFFER/BYTES) */
  SlotKind last_kind[32];
  /* call site tracking (hash key: cs_hash2()) */
  GHashTable * call_sites;
  /* reflection arguments (from MTLComputePipelineReflection, if available) */
  struct {
    gboolean declared;
    guint8   arg_type;    /* MTLArgumentType: 0=buffer 1=threadgroup 2=texture 3=sampler */
    guint8   arg_access;  /* MTLArgumentAccess: 0=read_only 1=read_write 2=write_only */
    guint32  arg_size;    /* bufferDataSize (0 if unknown) */
  } args[32];
  GPtrArray * const_array;  /* ConstVal2* entries from MTLFunctionConstantValues, NULL if none */
  gboolean args_valid;    /* TRUE if reflection data was captured */
  gboolean retired;       /* TRUE if this record was displaced at the same pointer */
} PipeRecord2;

/* invocation data for H_NEWLIB_SRC */
typedef char * NewLibData2;
/* invocation data for H_NEWFN_NAME and H_NEWFN_CONSTANTS */
typedef struct { gpointer lib; char * name; char const_hash[65]; gpointer cv; GPtrArray * const_arr; } NewFnData2;
/* invocation data for H_NEWPIPE_FN in metal2 mode */
typedef struct { char * name; gpointer fn; gpointer refl_ptr; } PipeFnData2;
/* invocation data for H_NEWLIB_URL */
typedef char * NewLibUrlData2;
/* invocation data for H_NEWLIB_DATA */
typedef id NewLibDataObjData2;

static GHashTable * g_pipe_records2;  /* pipe_ptr -> PipeRecord2* */
static GHashTable * g_lib_src2;       /* lib_ptr -> char* (source text, owned) */
static GHashTable * g_fn_to_lib2;     /* fn_ptr -> lib_ptr */
static GHashTable * g_lib_sha2;       /* lib_ptr -> char* (owned SHA256 of metallib binary) */
static GHashTable * g_lib_path2;      /* lib_ptr -> char* (owned filesystem path of metallib) */
static GHashTable * g_fn_const2;      /* fn_ptr  -> char* (owned SHA256 of constants description) */
static GHashTable * g_cv_entries2;    /* cv_ptr -> GPtrArray* of ConstVal2* (not owned by table) */
static GHashTable * g_fn_const_array2;/* fn_ptr -> GPtrArray* of ConstVal2* (owned) */
static char         g_v2_run_id[64];
/* unhooked-setter call counters: 0=texture 1=textures_range 2=sampler 3=samplers_range 4=threadgroup 5=buffer_stride */
static volatile guint64 g_unhooked_counts[6];
static volatile gboolean g_v2_unknown_const_type; /* TRUE if any setConstantValue: used an unknown MTLDataType */
static GPtrArray * g_retired_pipes2;              /* PipeRecord2* entries retired from g_pipe_records2 */
static Class       g_cv_cleanup_cls;              /* FPCVCleanup ObjC class for cv lifetime tracking */
static const char  g_cv_cleanup_key;              /* association key; only its address is used */

/* per-encoder setBuffer slot state */
/* NOTE: BufSlot2 and g_enc_bufs2 removed – replaced by EncSlot / g_enc_slots */

/* command-buffer timing */
typedef struct { guint64 seq; double t0, t1; guint64 launches, unowned; } CbRec2;
static GPtrArray * g_cbrecs2;
static GMutex      g_cbr_lock;
/* dispatches whose encoder has no known command buffer: these alone fall
 * back to "belongs to the next commit" */
static volatile guint64 g_v2_disp_in_cb = 0;
static volatile guint64 g_v2_cb_seq     = 0;
static volatile guint64 g_v2_unowned_disp = 0;
static volatile guint64 g_v2_owned_disp   = 0;

/* Command-buffer membership: each encoder maps to the command buffer that
 * created it (hooked encoder constructors), so launches are assigned to
 * their own command buffer even when several are encoded interleaved. */
typedef struct {
  gpointer    cb;
  guint64     launches;     /* dispatches encoded into this command buffer */
  gboolean    recording;    /* its sequence entries are recorded (decided at creation) */
  GPtrArray * seq;          /* SeqEntry2* of this command buffer (not owned) */
  GPtrArray * encoders;     /* encoders it created (unmapped at commit) */
} CbPending2;
static GHashTable * g_enc_cb2;      /* encoder ptr -> command buffer ptr */
static GHashTable * g_cb_pending2;  /* command buffer ptr -> CbPending2* (until commit) */

/* output paths */
static char g_v2_json_path[512];
static char g_v2_src_dir[512];     /* absolute path for .metal source files */
static char g_workload_name[64];
static char g_v2_binary_sha[65];

/* sample logging: write 1 out of every FPROF_SAMPLE dispatches (0=off) */
static guint g_v2_sample_n = 0;
static volatile guint64 g_v2_total_disp = 0;

static GumInvocationListener * g_metal2_lsnrs[40]; /* indexed by H_* kind (H_NEW_ENCODER=33) */

/* sequence recording (graph mode: FPROF_SEQUENCE_ROUNDS=N) */
typedef struct {
  guint8   kind;      /* 0=dispatch, 1=blit_copy, 2=exec_icb */
  char     pipeline[256];
  guint64  cb_seq;
  char     pipeline_id[65];   /* mirrors PipeRecord2.pipeline_id */
  struct { gpointer obj; guint64 len; guint64 offset; guint64 gpu_addr; char * small_hex; } bufs[32];
  struct { guint64 len; char * hex; } consts[32];
  /* blit_copy fields (kind==1) */
  gpointer blit_src;     guint64 blit_src_off; guint64 blit_src_gpu;
  gpointer blit_dst;     guint64 blit_dst_off; guint64 blit_dst_gpu;
  guint64  blit_size;
  /* per-dispatch geometry (for replay) */
  guint32  grid[3], group[3];
  guint8   dispatch_kind;   /* 0=threadgroups 1=threads 2=indirect */
  guint64  order;           /* encode order across all command buffers */
  gboolean committed;       /* cb_seq is final */
  gboolean has_call_site;   /* call_site is set (a backtrace was taken) */
  guint64  call_site;       /* cs_hash2 of the dispatch backtrace */
  /* indirect dispatch (dispatch_kind == 2): grid comes from the buffer */
  gpointer ind_buf;         /* retained until read, then released */
  guint64  ind_buf_id, ind_gpu, ind_off;
  gboolean ind_grid_known;  /* grid[] read from the buffer after completion */
  guint8   ind_storage;     /* MTLStorageMode of the buffer, 255 = not read */
} SeqEntry2;
static guint           g_v2_seq_rounds  = 0;      /* 0 = off */
static volatile gint   g_v2_seq_active  = 0;      /* 1 = recording */
static volatile guint  g_v2_seq_done    = 0;      /* CBs recorded */
static GPtrArray     * g_v2_seq_entries = NULL;
static guint64         g_v2_seq_order   = 0;      /* under g_lock */

/* Must be called with g_lock held. */
static CbPending2 *
cb_pending2_get (gpointer cb)
{
  CbPending2 * pend = g_hash_table_lookup (g_cb_pending2, cb);
  if (pend == NULL) {
    pend = g_new0 (CbPending2, 1);
    pend->cb = cb;
    pend->recording = g_v2_seq_entries != NULL &&
        __atomic_load_n (&g_v2_seq_active, __ATOMIC_ACQUIRE);
    pend->seq = g_ptr_array_new ();
    pend->encoders = g_ptr_array_new ();
    g_hash_table_insert (g_cb_pending2, cb, pend);
  }
  return pend;
}

/* Must be called with g_lock held. NULL if the encoder's constructor was not seen. */
static CbPending2 *
cb_pending2_for_encoder (gpointer enc)
{
  gpointer cb = g_hash_table_lookup (g_enc_cb2, enc);
  return cb != NULL ? cb_pending2_get (cb) : NULL;
}

/* Must be called with g_lock held. Records sq in the sequence: with its
 * command buffer (cb_seq set at commit) or, without one, under the next
 * commit's number. Returns FALSE (and records nothing) if this launch is not
 * part of the recorded sequence. */
static gboolean
seq_add2 (SeqEntry2 * sq, CbPending2 * pend)
{
  if (g_v2_seq_entries == NULL)
    return FALSE;
  gboolean record = pend != NULL ? pend->recording :
      __atomic_load_n (&g_v2_seq_active, __ATOMIC_ACQUIRE);
  if (!record)
    return FALSE;
  sq->order = g_v2_seq_order++;
  if (pend != NULL) {
    sq->committed = FALSE;
    g_ptr_array_add (pend->seq, sq);
  } else {
    sq->cb_seq = __atomic_load_n (&g_v2_cb_seq, __ATOMIC_RELAXED);
    sq->committed = TRUE;
  }
  g_ptr_array_add (g_v2_seq_entries, sq);
  return TRUE;
}

/* Completion handler side: read the grids of this command buffer's indirect
 * dispatches (MTLDispatchThreadgroupsIndirectArguments: uint32_t[3]) and
 * release the buffers retained at encode time. Only Shared and Managed
 * buffers have CPU-visible contents in the Metal API; for Private and
 * Memoryless ones the grid stays unknown (null). */
static void
cb_pending2_complete (CbPending2 * pend)
{
  for (guint i = 0; i < pend->seq->len; i++) {
    SeqEntry2 * sq = g_ptr_array_index (pend->seq, i);
    if (sq->kind != 0 || sq->dispatch_kind != 2 || sq->ind_buf == NULL)
      continue;
    id buf = (id) sq->ind_buf;
    NSUInteger len = ((NSUInteger (*)(id, SEL)) objc_msgSend) (buf,
        sel_registerName ("length"));
    NSUInteger mode = ((NSUInteger (*)(id, SEL)) objc_msgSend) (buf,
        sel_registerName ("storageMode"));  /* 0 Shared 1 Managed 2 Private 3 Memoryless */
    const guint8 * cp = mode <= 1 ? ((const guint8 * (*)(id, SEL)) objc_msgSend) (
        buf, sel_registerName ("contents")) : NULL;
    guint32 g[3];
    gboolean ok = cp != NULL && sq->ind_off + sizeof (g) <= (guint64) len;
    if (ok)
      memcpy (g, cp + sq->ind_off, sizeof (g));
    g_mutex_lock (&g_lock);
    if (ok) {
      memcpy (sq->grid, g, sizeof (g));
      sq->ind_grid_known = TRUE;
    }
    sq->ind_storage = (guint8) MIN (mode, 4);
    sq->ind_buf = NULL;
    g_mutex_unlock (&g_lock);
    ((void (*)(id, SEL)) objc_msgSend) (buf, sel_registerName ("release"));
  }
  g_ptr_array_free (pend->seq, TRUE);
  g_ptr_array_free (pend->encoders, TRUE);
  g_free (pend);
}

static void
compute_file_sha256 (const char * path, char out[65])
{
  out[0] = '\0';
  if (path == NULL) return;
  FILE * f = fopen (path, "rb");
  if (f == NULL) return;
  CC_SHA256_CTX ctx;
  CC_SHA256_Init (&ctx);
  guint8 buf[8192];
  size_t n;
  while ((n = fread (buf, 1, sizeof (buf), f)) > 0)
    CC_SHA256_Update (&ctx, buf, (CC_LONG) n);
  fclose (f);
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final (d, &ctx);
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
    snprintf (out + 2*i, 3, "%02x", d[i]);
  out[64] = '\0';
}

/* comparison for canonical sort: by-index entries (sorted by index) before by-name (sorted by name) */
static gint
constval2_cmp (gconstpointer a, gconstpointer b)
{
  const ConstVal2 * ca = *(const ConstVal2 * const *) a;
  const ConstVal2 * cb = *(const ConstVal2 * const *) b;
  if (!ca->by_name && !cb->by_name) return (gint)ca->index - (gint)cb->index;
  if (!ca->by_name &&  cb->by_name) return -1;
  if ( ca->by_name && !cb->by_name) return  1;
  return strcmp (ca->name, cb->name);
}

/* Build a canonical hash from the const_array (sorted); writes 64-char hex to out[65] */
static void
canonical_const_hash (GPtrArray * arr, char out[65])
{
  out[0] = '\0';
  if (arr == NULL || arr->len == 0) return;
  /* sort a temporary index array to leave the original order intact */
  guint n = arr->len;
  GPtrArray * sorted = g_ptr_array_new ();
  for (guint i = 0; i < n; i++) g_ptr_array_add (sorted, g_ptr_array_index (arr, i));
  g_ptr_array_sort (sorted, constval2_cmp);
  /* build canonical string: idx/name:type:hex,… */
  GString * gs = g_string_new (NULL);
  for (guint i = 0; i < sorted->len; i++) {
    ConstVal2 * cv = g_ptr_array_index (sorted, i);
    if (i) g_string_append_c (gs, ',');
    if (cv->by_name)
      g_string_append_printf (gs, "n:%s:", cv->name);
    else
      g_string_append_printf (gs, "i:%u:", cv->index);
    g_string_append_printf (gs, "%u:", cv->mtype);
    for (guint32 b = 0; b < cv->len; b++)
      g_string_append_printf (gs, "%02x", cv->data[b]);
  }
  sha256_hex (gs->str, gs->len, out);
  g_string_free (gs, TRUE);
  g_ptr_array_free (sorted, TRUE);
}

static void
compute_pipeline_id (PipeRecord2 * pr)
{
  if (pr->pipeline_id[0] != '\0') return;
  /* prefer source sha over binary sha; fall back to "nolib" */
  const char * lib_id = pr->src_sha256[0] ? pr->src_sha256 :
                        pr->lib_sha256[0]  ? pr->lib_sha256 : "nolib";
  /* use canonical hash of const_array when available; fall back to description hash */
  char canon[65];
  canonical_const_hash (pr->const_array, canon);
  const char * ch = canon[0] ? canon :
                    pr->const_hash[0] ? pr->const_hash : "";
  char buf[800];
  g_snprintf (buf, sizeof (buf), "%s|%s|%s", lib_id, pr->function, ch);
  sha256_hex (buf, strlen (buf), pr->pipeline_id);
}

static guint64
shape_hash2 (const ShapeKey2 * k)
{
  const guint8 * p = (const guint8 *) k;
  guint64 h = 14695981039346656037ULL;
  for (gsize i = 0; i < sizeof (*k); i++)
    { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

static guint64
cs_hash2 (const GumReturnAddressArray * ra)
{
  guint64 h = 14695981039346656037ULL;
  for (guint i = 0; i < ra->len; i++) {
    const guint8 * p = (const guint8 *) &ra->items[i];
    for (int j = 0; j < 8; j++)
      { h ^= p[j]; h *= 1099511628211ULL; }
  }
  return h;
}

/* Must be called with g_lock held. */
static PipeRecord2 *
pipe_record2_get (gpointer pipe)
{
  PipeRecord2 * r = g_hash_table_lookup (g_pipe_records2, pipe);
  if (r != NULL)
    return r;
  r = g_new0 (PipeRecord2, 1);
  r->shapes = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  r->call_sites = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  g_hash_table_insert (g_pipe_records2, pipe, r);
  /* populate function name from existing g_pipe_names */
  const char * nm = pipe ? g_hash_table_lookup (g_pipe_names, pipe) : NULL;
  if (nm)
    g_strlcpy (r->function, nm, sizeof (r->function));
  else
    g_snprintf (r->function, sizeof (r->function), "pipe@%p", pipe);
  return r;
}

/* Reset or create a PipeRecord2 for a pipeline pointer.
 * Always called from pipeline leave handlers; always overwrites on recycled ptrs. */
static PipeRecord2 *
pipe_record2_reset (gpointer pipe)
{
  PipeRecord2 * old = g_hash_table_lookup (g_pipe_records2, pipe);
  if (old != NULL) {
    g_hash_table_remove (g_pipe_records2, pipe);
    /* retire instead of free — caller holds g_lock; dispatch counts may already exist */
    old->retired = TRUE;
    g_ptr_array_add (g_retired_pipes2, old);
  }
  PipeRecord2 * r = g_new0 (PipeRecord2, 1);
  r->shapes     = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  r->call_sites = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  g_hash_table_insert (g_pipe_records2, pipe, r);
  return r;
}

/* Forward declarations for cv lifecycle helpers defined after on_metal2_device_created */
static void cv_cleanup_dealloc (id self, SEL _cmd);
static void cv_install_cleanup (id cv_obj);

static void
metal2_on_enter (GumInvocationContext * ic, gpointer user_data)
{
  int kind = GPOINTER_TO_INT (user_data);
  gpointer self = gum_invocation_context_get_nth_argument (ic, 0);

  /* --- encoder constructor on a command buffer: remember the command buffer --- */
  if (kind == H_NEW_ENCODER) {
    gpointer * slot = GUM_IC_GET_INVOCATION_DATA (ic, gpointer);
    *slot = self;
    return;
  }

  /* --- setComputePipelineState: (track encoder→pipeline) --- */
  if (kind == H_SETPIPE) {
    gpointer p = gum_invocation_context_get_nth_argument (ic, 2);
    g_mutex_lock (&g_lock);
    g_hash_table_insert (g_enc_pipe, self, p);
    g_mutex_unlock (&g_lock);
    return;
  }

  /* --- endEncoding: drop slot table and encoder→pipeline mapping --- */
  if (kind == H_ENDENCODING) {
    g_mutex_lock (&g_lock);
    EncSlot * slots = g_hash_table_lookup (g_enc_slots, self);
    if (slots != NULL) {
      for (int i = 0; i < 32; i++) {
        g_free (slots[i].buf_small_hex);
        g_free (slots[i].bytes_hex);
      }
      g_hash_table_remove (g_enc_slots, self);
      g_free (slots);
    }
    g_hash_table_remove (g_enc_pipe, self);
    g_hash_table_remove (g_enc_cb2, self);
    g_mutex_unlock (&g_lock);
    return;
  }

  /* --- setBuffer:offset:atIndex: (last writer wins: clears any SLOT_BYTES at same index) --- */
  if (kind == H_SETBUFFER) {
    gpointer buf = gum_invocation_context_get_nth_argument (ic, 2);
    gsize    off = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 3));
    gsize    idx = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 4));
    if (idx >= 32)
      return;
    gsize len = 0;
    guint64 gpa = 0;
    char * sxhex = NULL;
    if (buf != NULL) {
      len = (gsize) ((gsize (*)(id, SEL)) objc_msgSend) (
          (id) buf, sel_registerName ("length"));
      gpa = (guint64) ((guint64 (*)(id, SEL)) objc_msgSend) (
          (id) buf, sel_registerName ("gpuAddress"));
      if (len > 0 && len <= 256) {
        const guint8 * cp = (const guint8 *) ((gpointer (*)(id, SEL)) objc_msgSend) (
            (id) buf, sel_registerName ("contents"));
        if (cp != NULL) {
          sxhex = g_new (char, len * 2 + 1);
          for (gsize b = 0; b < len; b++)
            g_snprintf (sxhex + b * 2, 3, "%02x", cp[b]);
          sxhex[len * 2] = '\0';
        }
      }
    }
    g_mutex_lock (&g_lock);
    EncSlot * slots = g_hash_table_lookup (g_enc_slots, self);
    if (slots == NULL) {
      slots = g_new0 (EncSlot, 32);
      g_hash_table_insert (g_enc_slots, self, slots);
    }
    /* clear bytes fields; set buffer fields */
    g_free (slots[idx].bytes_hex);
    g_free (slots[idx].buf_small_hex);
    slots[idx].kind          = buf ? SLOT_BUFFER : SLOT_NONE;
    slots[idx].buf_len       = (guint64) len;
    slots[idx].buf_offset    = (guint64) off;
    slots[idx].buf_obj       = buf;
    slots[idx].buf_gpu_addr  = gpa;
    slots[idx].buf_small_hex = sxhex;
    slots[idx].bytes_len     = 0;
    slots[idx].bytes_hex     = NULL;
    g_mutex_unlock (&g_lock);
    return;
  }

  /* --- setBufferOffset:atIndex: (update offset of existing SLOT_BUFFER; no-op otherwise) --- */
  if (kind == H_SETBUFFER_OFFSET) {
    gsize off = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 2));
    gsize idx = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 3));
    if (idx >= 32)
      return;
    g_mutex_lock (&g_lock);
    EncSlot * slots = g_hash_table_lookup (g_enc_slots, self);
    if (slots != NULL && slots[idx].kind == SLOT_BUFFER)
      slots[idx].buf_offset = (guint64) off;
    g_mutex_unlock (&g_lock);
    return;
  }

  /* --- setBytes:length:atIndex: (last writer wins: clears any SLOT_BUFFER at same index) --- */
  if (kind == H_SETBYTES) {
    const guint8 * bytes = gum_invocation_context_get_nth_argument (ic, 2);
    gsize len = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 3));
    gsize idx = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 4));
    if (idx >= 32)
      return;
    char * hex = NULL;
    if (len > 0 && len <= 4096) {
      hex = g_new (char, len * 2 + 1);
      for (gsize b = 0; b < len; b++)
        g_snprintf (hex + b * 2, 3, "%02x", bytes[b]);
      hex[len * 2] = '\0';
    }
    g_mutex_lock (&g_lock);
    EncSlot * slots = g_hash_table_lookup (g_enc_slots, self);
    if (slots == NULL) {
      slots = g_new0 (EncSlot, 32);
      g_hash_table_insert (g_enc_slots, self, slots);
    }
    /* clear buffer fields; set bytes fields */
    g_free (slots[idx].buf_small_hex);
    g_free (slots[idx].bytes_hex);
    slots[idx].kind         = SLOT_BYTES;
    slots[idx].buf_len      = 0;
    slots[idx].buf_obj      = NULL;
    slots[idx].buf_small_hex = NULL;
    slots[idx].bytes_len    = (guint32) len;
    slots[idx].bytes_hex    = hex;
    memcpy (slots[idx].bytes_data, bytes, MIN (len, sizeof (slots[idx].bytes_data)));
    g_mutex_unlock (&g_lock);
    return;
  }

  /* --- newLibraryWithSource:options:error: --- */
  if (kind == H_NEWLIB_SRC) {
    id src_ns = gum_invocation_context_get_nth_argument (ic, 2);
    const char * utf8 = src_ns ? ns_utf8 (src_ns) : NULL;
    NewLibData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibData2);
    *slot = utf8 ? g_strdup (utf8) : NULL;
    return;
  }

  /* --- newFunctionWithName: (MTLLibrary) --- */
  if (kind == H_NEWFN_NAME) {
    id nm_ns = gum_invocation_context_get_nth_argument (ic, 2);
    const char * utf8 = nm_ns ? ns_utf8 (nm_ns) : NULL;
    NewFnData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewFnData2);
    slot->lib        = self;
    slot->name       = utf8 ? g_strdup (utf8) : NULL;
    slot->const_hash[0] = '\0';
    slot->const_arr  = NULL;
    slot->cv         = NULL;
    return;
  }

  /* --- newLibraryWithURL:error: --- */
  if (kind == H_NEWLIB_URL) {
    id url_obj = gum_invocation_context_get_nth_argument (ic, 2);
    const char * path = NULL;
    if (url_obj) {
      id path_ns = ((id (*)(id, SEL)) objc_msgSend) (url_obj, sel_registerName ("path"));
      path = path_ns ? ns_utf8 (path_ns) : NULL;
    }
    NewLibUrlData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibUrlData2);
    *slot = path ? g_strdup (path) : NULL;
    return;
  }

  /* --- newLibraryWithFile:error: (deprecated; MLX uses this to load pre-built metallibs) --- */
  if (kind == H_NEWLIB_FILE) {
    id path_ns = gum_invocation_context_get_nth_argument (ic, 2);
    const char * path = path_ns ? ns_utf8 (path_ns) : NULL;
    NewLibUrlData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibUrlData2);
    *slot = path ? g_strdup (path) : NULL;
    return;
  }

  /* --- newLibraryWithData:error: --- */
  if (kind == H_NEWLIB_DATA) {
    NewLibDataObjData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibDataObjData2);
    *slot = gum_invocation_context_get_nth_argument (ic, 2);
    return;
  }

  /* --- newDefaultLibrary / newDefaultLibraryWithBundle: --- */
  if (kind == H_NEWLIB_DEFAULT) {
    return;
  }

  /* --- newFunctionWithName:constantValues:error: --- */
  if (kind == H_NEWFN_CONSTANTS) {
    id nm_ns = gum_invocation_context_get_nth_argument (ic, 2);
    id cv    = gum_invocation_context_get_nth_argument (ic, 3);
    const char * nm = nm_ns ? ns_utf8 (nm_ns) : NULL;
    NewFnData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewFnData2);
    slot->lib  = self;
    slot->name = g_strdup (nm ? nm : "?");
    slot->cv   = (gpointer) cv;
    slot->const_hash[0] = '\0';
    slot->const_arr = NULL;
    if (cv != NULL) {
      /* const_hash from description is a fallback; canonical_const_hash() wins in compute_pipeline_id */
      id desc = ((id (*)(id, SEL)) objc_msgSend) (cv, sel_registerName ("description"));
      const char * ds = desc ? ns_utf8 (desc) : NULL;
      if (ds && ds[0])
        sha256_hex (ds, strlen (ds), slot->const_hash);
      else
        g_strlcpy (slot->const_hash, "unseen-cv", sizeof (slot->const_hash));
      /* copy const array (not steal) so the same cv can create multiple functions */
      g_mutex_lock (&g_lock);
      GPtrArray * src = g_hash_table_lookup (g_cv_entries2, cv);
      if (src && src->len > 0) {
        slot->const_arr = g_ptr_array_new_with_free_func (g_free);
        for (guint ci3 = 0; ci3 < src->len; ci3++) {
          ConstVal2 * src_entry = g_ptr_array_index (src, ci3);
          ConstVal2 * copy = g_new (ConstVal2, 1);
          *copy = *src_entry;
          g_ptr_array_add (slot->const_arr, copy);
        }
      }
      g_mutex_unlock (&g_lock);
    }
    return;
  }

  /* --- newFunctionWithDescriptor:error: (MLX uses this for JIT steel/rope/sdpa kernels) --- */
  if (kind == H_NEWFN_DESC) {
    id fn_desc = gum_invocation_context_get_nth_argument (ic, 2);
    id nm_ns   = fn_desc ? ((id (*)(id, SEL)) objc_msgSend) (fn_desc, sel_registerName ("name")) : nil;
    id cv      = fn_desc ? ((id (*)(id, SEL)) objc_msgSend) (fn_desc, sel_registerName ("constantValues")) : nil;
    const char * nm = nm_ns ? ns_utf8 (nm_ns) : NULL;
    NewFnData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewFnData2);
    slot->lib  = self;
    slot->name = g_strdup (nm ? nm : "?");
    slot->cv   = (gpointer) cv;
    slot->const_hash[0] = '\0';
    slot->const_arr = NULL;
    if (cv != NULL) {
      id desc_ns = ((id (*)(id, SEL)) objc_msgSend) (cv, sel_registerName ("description"));
      const char * ds = desc_ns ? ns_utf8 (desc_ns) : NULL;
      if (ds && ds[0])
        sha256_hex (ds, strlen (ds), slot->const_hash);
      else
        g_strlcpy (slot->const_hash, "unseen-cv", sizeof (slot->const_hash));
      g_mutex_lock (&g_lock);
      GPtrArray * src = g_hash_table_lookup (g_cv_entries2, cv);
      if (src && src->len > 0) {
        slot->const_arr = g_ptr_array_new_with_free_func (g_free);
        for (guint ci4 = 0; ci4 < src->len; ci4++) {
          ConstVal2 * src_entry = g_ptr_array_index (src, ci4);
          ConstVal2 * copy = g_new (ConstVal2, 1);
          *copy = *src_entry;
          g_ptr_array_add (slot->const_arr, copy);
        }
      }
      g_mutex_unlock (&g_lock);
    }
    return;
  }

  /* --- setBuffers:offsets:withRange: (arm64: arrays in args 2+3; NSRange in args 4+5) --- */
  if (kind == H_SETBUFFERS) {
    id *       bufs_arr = gum_invocation_context_get_nth_argument (ic, 2);
    gsize *    offs_arr = gum_invocation_context_get_nth_argument (ic, 3);
    gsize      rng_loc  = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 4));
    gsize      rng_len  = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 5));
    if (bufs_arr == NULL || rng_len == 0) return;
    for (gsize ri = 0; ri < rng_len; ri++) {
      gsize idx = rng_loc + ri;
      if (idx >= 32) break;
      id    buf = bufs_arr[ri];
      gsize off = offs_arr ? offs_arr[ri] : 0;
      gsize len  = 0;
      guint64 gpa = 0;
      char * sxhex = NULL;
      if (buf != NULL) {
        len = (gsize) ((gsize (*)(id, SEL)) objc_msgSend) (buf, sel_registerName ("length"));
        gpa = (guint64) ((guint64 (*)(id, SEL)) objc_msgSend) (buf, sel_registerName ("gpuAddress"));
        if (len > 0 && len <= 256) {
          const guint8 * cp = ((gpointer (*)(id, SEL)) objc_msgSend) (buf, sel_registerName ("contents"));
          if (cp != NULL) {
            sxhex = g_new (char, len * 2 + 1);
            for (gsize b = 0; b < len; b++)
              g_snprintf (sxhex + b * 2, 3, "%02x", cp[b]);
            sxhex[len * 2] = '\0';
          }
        }
      }
      g_mutex_lock (&g_lock);
      EncSlot * slots = g_hash_table_lookup (g_enc_slots, self);
      if (slots == NULL) {
        slots = g_new0 (EncSlot, 32);
        g_hash_table_insert (g_enc_slots, self, slots);
      }
      g_free (slots[idx].bytes_hex);
      g_free (slots[idx].buf_small_hex);
      slots[idx].kind          = buf ? SLOT_BUFFER : SLOT_NONE;
      slots[idx].buf_len       = (guint64) len;
      slots[idx].buf_offset    = (guint64) off;
      slots[idx].buf_obj       = (gpointer) buf;
      slots[idx].buf_gpu_addr  = gpa;
      slots[idx].buf_small_hex = sxhex;
      slots[idx].bytes_len     = 0;
      slots[idx].bytes_hex     = NULL;
      g_mutex_unlock (&g_lock);
    }
    return;
  }

  /* --- unhooked setter counts --- */
  if (kind == H_COUNT_TEXTURE)        { __atomic_fetch_add (&g_unhooked_counts[0], 1, __ATOMIC_RELAXED); return; }
  if (kind == H_COUNT_TEXTURES_RANGE) { __atomic_fetch_add (&g_unhooked_counts[1], 1, __ATOMIC_RELAXED); return; }
  if (kind == H_COUNT_SAMPLER)        { __atomic_fetch_add (&g_unhooked_counts[2], 1, __ATOMIC_RELAXED); return; }
  if (kind == H_COUNT_SAMPLERS_RANGE) { __atomic_fetch_add (&g_unhooked_counts[3], 1, __ATOMIC_RELAXED); return; }
  if (kind == H_COUNT_THREADGROUP_MEM){ __atomic_fetch_add (&g_unhooked_counts[4], 1, __ATOMIC_RELAXED); return; }
  if (kind == H_COUNT_BUFFER_STRIDE)  { __atomic_fetch_add (&g_unhooked_counts[5], 1, __ATOMIC_RELAXED); return; }

  /* --- setConstantValue:type:atIndex: (MTLFunctionConstantValues) --- */
  if (kind == H_SETCONSTVAL_IDX) {
    const guint8 * val = gum_invocation_context_get_nth_argument (ic, 2);
    guint32 mtype = (guint32) GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 3));
    guint32 idx   = (guint32) GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 4));
    guint32 sz    = metal_datatype_size (mtype);
    if (sz == 0) __atomic_store_n (&g_v2_unknown_const_type, TRUE, __ATOMIC_RELAXED);
    ConstVal2 * cv_entry = g_new0 (ConstVal2, 1);
    cv_entry->index   = idx;
    cv_entry->by_name = FALSE;
    cv_entry->mtype   = mtype;
    cv_entry->len     = (sz > 0) ? MIN (sz, 32) : 0;
    if (val && cv_entry->len > 0) memcpy (cv_entry->data, val, cv_entry->len);
    gboolean is_new_cv = FALSE;
    g_mutex_lock (&g_lock);
    GPtrArray * arr = g_hash_table_lookup (g_cv_entries2, self);
    if (arr == NULL) {
      is_new_cv = TRUE;
      arr = g_ptr_array_new_with_free_func (g_free);
      g_hash_table_insert (g_cv_entries2, self, arr);
    }
    /* last-writer-wins: update existing entry with same index if present */
    gboolean updated = FALSE;
    for (guint ei = 0; ei < arr->len; ei++) {
      ConstVal2 * existing = g_ptr_array_index (arr, ei);
      if (!existing->by_name && existing->index == idx) {
        *existing = *cv_entry;
        g_free (cv_entry);
        updated = TRUE;
        break;
      }
    }
    if (!updated) g_ptr_array_add (arr, cv_entry);
    g_mutex_unlock (&g_lock);
    /* install cleanup OUTSIDE g_lock — ObjC retain/release must not nest inside our mutex */
    if (is_new_cv) cv_install_cleanup ((id) self);
    return;
  }

  /* --- setConstantValue:type:withName: (MTLFunctionConstantValues) --- */
  if (kind == H_SETCONSTVAL_NAME) {
    const guint8 * val  = gum_invocation_context_get_nth_argument (ic, 2);
    guint32 mtype = (guint32) GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 3));
    id nm_ns      = gum_invocation_context_get_nth_argument (ic, 4);
    const char * nm = nm_ns ? ns_utf8 (nm_ns) : NULL;
    guint32 sz    = metal_datatype_size (mtype);
    if (sz == 0) __atomic_store_n (&g_v2_unknown_const_type, TRUE, __ATOMIC_RELAXED);
    ConstVal2 * cv_entry = g_new0 (ConstVal2, 1);
    cv_entry->index   = 0;
    cv_entry->by_name = TRUE;
    if (nm) g_strlcpy (cv_entry->name, nm, sizeof (cv_entry->name));
    cv_entry->mtype   = mtype;
    cv_entry->len     = (sz > 0) ? MIN (sz, 32) : 0;
    if (val && cv_entry->len > 0) memcpy (cv_entry->data, val, cv_entry->len);
    gboolean is_new_cv = FALSE;
    g_mutex_lock (&g_lock);
    GPtrArray * arr = g_hash_table_lookup (g_cv_entries2, self);
    if (arr == NULL) {
      is_new_cv = TRUE;
      arr = g_ptr_array_new_with_free_func (g_free);
      g_hash_table_insert (g_cv_entries2, self, arr);
    }
    /* last-writer-wins: update existing entry with same name if present */
    gboolean updated = FALSE;
    for (guint ei = 0; ei < arr->len; ei++) {
      ConstVal2 * existing = g_ptr_array_index (arr, ei);
      if (existing->by_name && strcmp (existing->name, cv_entry->name) == 0) {
        *existing = *cv_entry;
        g_free (cv_entry);
        updated = TRUE;
        break;
      }
    }
    if (!updated) g_ptr_array_add (arr, cv_entry);
    g_mutex_unlock (&g_lock);
    if (is_new_cv) cv_install_cleanup ((id) self);
    return;
  }

  /* --- setConstantValues:type:withRange: (MTLFunctionConstantValues, range variant) --- */
  if (kind == H_SETCONSTVAL_RANGE) {
    const guint8 * vals = gum_invocation_context_get_nth_argument (ic, 2);
    guint32 mtype  = (guint32) GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 3));
    guint32 loc    = (guint32) GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 4));
    guint32 length = (guint32) GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic, 5));
    guint32 sz     = metal_datatype_size (mtype);
    if (sz == 0) __atomic_store_n (&g_v2_unknown_const_type, TRUE, __ATOMIC_RELAXED);
    gboolean is_new_cv = FALSE;
    g_mutex_lock (&g_lock);
    GPtrArray * arr = g_hash_table_lookup (g_cv_entries2, self);
    if (arr == NULL) {
      is_new_cv = TRUE;
      arr = g_ptr_array_new_with_free_func (g_free);
      g_hash_table_insert (g_cv_entries2, self, arr);
    }
    for (guint32 i = 0; i < length && i < 64; i++) {
      guint32 cur_idx = loc + i;
      /* last-writer-wins per index */
      gboolean updated = FALSE;
      for (guint ei = 0; ei < arr->len; ei++) {
        ConstVal2 * existing = g_ptr_array_index (arr, ei);
        if (!existing->by_name && existing->index == cur_idx) {
          existing->mtype = mtype;
          existing->len   = (sz > 0) ? MIN (sz, 32) : 0;
          if (vals && existing->len > 0) memcpy (existing->data, vals + (gsize)i * sz, existing->len);
          else memset (existing->data, 0, 32);
          updated = TRUE;
          break;
        }
      }
      if (!updated) {
        ConstVal2 * cv_entry = g_new0 (ConstVal2, 1);
        cv_entry->index   = cur_idx;
        cv_entry->by_name = FALSE;
        cv_entry->mtype   = mtype;
        cv_entry->len     = (sz > 0) ? MIN (sz, 32) : 0;
        if (vals && cv_entry->len > 0) memcpy (cv_entry->data, vals + (gsize)i * sz, cv_entry->len);
        g_ptr_array_add (arr, cv_entry);
      }
    }
    g_mutex_unlock (&g_lock);
    if (is_new_cv) cv_install_cleanup ((id) self);
    return;
  }

  /* --- reset (MTLFunctionConstantValues) --- */
  if (kind == H_SETCONSTVAL_RESET) {
    g_mutex_lock (&g_lock);
    GPtrArray * arr = g_hash_table_lookup (g_cv_entries2, self);
    if (arr != NULL) {
      /* Empty the array in place. Do NOT remove it from the table: the cleanup
       * object is already attached; a subsequent setter would see arr==NULL,
       * insert a new entry, and attach a second cleanup whose dealloc fires
       * immediately (on replacement) and deletes the new list. Keeping the
       * entry avoids that phantom-dealloc race. */
      g_ptr_array_set_size (arr, 0);
    }
    g_mutex_unlock (&g_lock);
    return;
  }

  /* --- newComputePipelineState* (pipeline creation, metal2 version) --- */
  if (kind == H_NEWPIPE_FN || kind == H_NEWPIPE_FN_OPT || kind == H_NEWPIPE_DESC) {
    id arg = gum_invocation_context_get_nth_argument (ic, 2);
    id fn  = kind == H_NEWPIPE_DESC ?
        ((id (*)(id, SEL)) objc_msgSend) (arg, sel_registerName ("computeFunction")) : arg;
    const char * nm = fn ? ns_utf8 (((id (*)(id, SEL)) objc_msgSend) (fn,
        sel_registerName ("name"))) : NULL;
    PipeFnData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, PipeFnData2);
    slot->name = g_strdup (nm ? nm : "?");
    slot->fn   = (gpointer) fn;
    /* save reflection out-param pointer (arg 4 for FN_OPT and DESC) */
    slot->refl_ptr = (kind == H_NEWPIPE_FN_OPT || kind == H_NEWPIPE_DESC) ?
        gum_invocation_context_get_nth_argument (ic, 4) : NULL;
    return;
  }

  /* --- commit (add GPU-time completion handler) --- */
  if (kind == H_COMMIT) {
    /* unowned dispatches (encoder constructor not seen) keep the old rule:
     * they belong to the next commit */
    guint64 unowned = __atomic_exchange_n (&g_v2_disp_in_cb, 0, __ATOMIC_ACQ_REL);
    CbRec2 * rec = g_new0 (CbRec2, 1);
    g_mutex_lock (&g_lock);
    CbPending2 * pend = g_hash_table_lookup (g_cb_pending2, self);
    if (pend != NULL) {
      g_hash_table_remove (g_cb_pending2, self);
      for (guint ei = 0; ei < pend->encoders->len; ei++) {
        gpointer enc = g_ptr_array_index (pend->encoders, ei);
        if (g_hash_table_lookup (g_enc_cb2, enc) == self)
          g_hash_table_remove (g_enc_cb2, enc);
      }
    }
    guint64 seq = __atomic_fetch_add (&g_v2_cb_seq, 1, __ATOMIC_RELAXED);
    gboolean recorded = pend != NULL ? pend->recording :
        (g_v2_seq_entries != NULL && __atomic_load_n (&g_v2_seq_active, __ATOMIC_ACQUIRE));
    if (pend != NULL)
      for (guint si = 0; si < pend->seq->len; si++) {
        SeqEntry2 * sq = g_ptr_array_index (pend->seq, si);
        sq->cb_seq = seq;
        sq->committed = TRUE;
      }
    g_mutex_unlock (&g_lock);
    rec->seq      = seq;
    rec->launches = (pend != NULL ? pend->launches : 0) + unowned;
    rec->unowned  = unowned;
    typedef void (^CbHandler)(id);
    CbHandler h = Block_copy (^(id cb) {
      rec->t0 = ((double (*)(id, SEL)) objc_msgSend)(cb, sel_registerName ("GPUStartTime"));
      rec->t1 = ((double (*)(id, SEL)) objc_msgSend)(cb, sel_registerName ("GPUEndTime"));
      if (pend != NULL)
        cb_pending2_complete (pend);
      g_mutex_lock  (&g_cbr_lock);
      g_ptr_array_add (g_cbrecs2, rec);
      g_mutex_unlock (&g_cbr_lock);
    });
    ((void (*)(id, SEL, CbHandler)) objc_msgSend) (
        (id) self, sel_registerName ("addCompletedHandler:"), h);
    Block_release (h);
    /* sequence: count recorded CBs; stop starting new ones after
     * g_v2_seq_rounds. CBs already recording finish, so none is partial. */
    if (recorded) {
      guint done = __atomic_add_fetch (&g_v2_seq_done, 1, __ATOMIC_ACQ_REL);
      if (done >= g_v2_seq_rounds)
        __atomic_store_n (&g_v2_seq_active, 0, __ATOMIC_RELEASE);
    }
    return;
  }

  /* --- blit copy: copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size: --- */
  if (kind == H_BLIT_COPY) {
    if (g_v2_seq_entries == NULL)
      return;
    gpointer src_buf = gum_invocation_context_get_nth_argument (ic, 2);
    guint64  src_off = (guint64)(uintptr_t) gum_invocation_context_get_nth_argument (ic, 3);
    gpointer dst_buf = gum_invocation_context_get_nth_argument (ic, 4);
    guint64  dst_off = (guint64)(uintptr_t) gum_invocation_context_get_nth_argument (ic, 5);
    guint64  size    = (guint64)(uintptr_t) gum_invocation_context_get_nth_argument (ic, 6);
    guint64  src_gpa = src_buf ? (guint64)((guint64 (*)(id, SEL)) objc_msgSend)(
        (id) src_buf, sel_registerName ("gpuAddress")) : 0;
    guint64  dst_gpa = dst_buf ? (guint64)((guint64 (*)(id, SEL)) objc_msgSend)(
        (id) dst_buf, sel_registerName ("gpuAddress")) : 0;
    SeqEntry2 * sq = g_new0 (SeqEntry2, 1);
    sq->kind        = 1;
    sq->blit_src    = src_buf; sq->blit_src_off = src_off; sq->blit_src_gpu = src_gpa;
    sq->blit_dst    = dst_buf; sq->blit_dst_off = dst_off; sq->blit_dst_gpu = dst_gpa;
    sq->blit_size   = size;
    g_mutex_lock (&g_lock);
    gboolean kept = seq_add2 (sq, cb_pending2_for_encoder (self));
    g_mutex_unlock (&g_lock);
    if (!kept)
      g_free (sq);
    return;
  }

  /* --- executeCommandsInBuffer:withRange: (ICB) --- */
  if (kind == H_EXEC_ICB) {
    __atomic_add_fetch (&g_v2_total_disp, 1, __ATOMIC_RELAXED);
    fprintf (g_out, "metal2: executeCommandsInBuffer:withRange: detected (ICB)\n");
    if (g_v2_seq_entries != NULL) {
      SeqEntry2 * sq = g_new0 (SeqEntry2, 1);
      sq->kind   = 2;
      g_mutex_lock (&g_lock);
      gboolean kept = seq_add2 (sq, cb_pending2_for_encoder (self));
      g_mutex_unlock (&g_lock);
      if (!kept)
        g_free (sq);
    }
    return;
  }

  /* --- dispatch (aggregate) --- */
  if (kind != H_DISPATCH_TG && kind != H_DISPATCH_T && kind != H_DISPATCH_IND)
    return;

  /* dispatchThreadgroups:/dispatchThreads: take (MTLSize grid, MTLSize tg),
   * both passed by reference (24-byte structs). The indirect form takes
   * (id<MTLBuffer> buffer, NSUInteger offset, MTLSize tg): argument 2 is the
   * buffer object, never a grid. */
  gsize * grid = kind == H_DISPATCH_IND ? NULL :
      gum_invocation_context_get_nth_argument (ic, 2);
  gsize * tg   = gum_invocation_context_get_nth_argument (ic,
      kind == H_DISPATCH_IND ? 4 : 3);
  gpointer ind_buf = kind == H_DISPATCH_IND ?
      gum_invocation_context_get_nth_argument (ic, 2) : NULL;
  guint64 ind_off = kind == H_DISPATCH_IND ? (guint64) GPOINTER_TO_SIZE (
      gum_invocation_context_get_nth_argument (ic, 3)) : 0;
  guint64 ind_gpu = ind_buf != NULL ? ((guint64 (*)(id, SEL)) objc_msgSend) (
      (id) ind_buf, sel_registerName ("gpuAddress")) : 0;

  /* Backtrace (outside lock for lower hold time). */
  GumReturnAddressArray ra;
  gum_backtracer_generate (g_bt, ic->cpu_context, &ra);
  guint64 csh = cs_hash2 (&ra);

  ShapeKey2 sk;
  memset (&sk, 0, sizeof (sk));
  sk.kind = kind;
  if (grid) { sk.grid[0]=grid[0]; sk.grid[1]=grid[1]; sk.grid[2]=grid[2]; }
  if (tg)   { sk.tg[0]=tg[0];     sk.tg[1]=tg[1];     sk.tg[2]=tg[2]; }
  guint64 sh = shape_hash2 (&sk);

  guint64 n = __atomic_fetch_add (&g_v2_total_disp, 1, __ATOMIC_RELAXED);

  g_mutex_lock (&g_lock);

  /* Command-buffer membership by encoder */
  CbPending2 * pend = cb_pending2_for_encoder (self);
  if (pend != NULL) {
    pend->launches++;
    g_v2_owned_disp++;
  } else {
    __atomic_fetch_add (&g_v2_disp_in_cb, 1, __ATOMIC_RELAXED);
    g_v2_unowned_disp++;
  }

  gpointer pipe = g_hash_table_lookup (g_enc_pipe, self);
  PipeRecord2 * pr = pipe_record2_get (pipe ? pipe : GSIZE_TO_POINTER (0));
  pr->total_launches++;

  /* Shape */
  ShapeEntry2 * se = g_hash_table_lookup (pr->shapes, GSIZE_TO_POINTER ((gsize) sh));
  if (se == NULL) {
    se = g_new0 (ShapeEntry2, 1);
    se->key = sk;
    g_hash_table_insert (pr->shapes, GSIZE_TO_POINTER ((gsize) sh), se);
  }
  se->count++;

  /* Call site */
  CSEntry2 * ce = g_hash_table_lookup (pr->call_sites, GSIZE_TO_POINTER ((gsize) csh));
  if (ce == NULL) {
    ce = g_new0 (CSEntry2, 1);
    ce->ra = ra;
    ce->id = csh;
    g_hash_table_insert (pr->call_sites, GSIZE_TO_POINTER ((gsize) csh), ce);
  }
  ce->count++;

  /* Merge unified slots: only the winning kind (buffer XOR bytes) per slot index */
  if (pipe != NULL) {
    EncSlot * slots = g_hash_table_lookup (g_enc_slots, self);
    if (slots != NULL) {
      for (int i = 0; i < 32; i++) {
        if (slots[i].kind == SLOT_BUFFER) {
          guint64 blen = slots[i].buf_len;
          if (blen == 0) continue;
          if (!pr->bufs[i].seen || blen < pr->bufs[i].bmin)
            pr->bufs[i].bmin = blen;
          if (blen > pr->bufs[i].bmax)
            pr->bufs[i].bmax = blen;
          if (slots[i].buf_offset > pr->bufs[i].omax)
            pr->bufs[i].omax = slots[i].buf_offset;
          if (pr->bufs[i].small_hex == NULL && slots[i].buf_small_hex != NULL)
            pr->bufs[i].small_hex = g_strdup (slots[i].buf_small_hex);
          pr->bufs[i].seen = TRUE;
          pr->last_kind[i] = SLOT_BUFFER;
        } else if (slots[i].kind == SLOT_BYTES) {
          guint32 blen = slots[i].bytes_len;
          if (blen == 0) continue;
          if (!pr->consts[i].seen) {
            pr->consts[i].len = blen;
            memcpy (pr->consts[i].sample, slots[i].bytes_data,
                MIN ((gsize) blen, (gsize) 16));
            if (slots[i].bytes_hex != NULL)
              pr->consts[i].hex = g_strdup (slots[i].bytes_hex);
            pr->consts[i].seen = TRUE;
          }
          pr->last_kind[i] = SLOT_BYTES;
        }
      }
    }
  }

  /* sequence recording (graph mode) — read shared tables under g_lock */
  if (g_v2_seq_entries != NULL && (pend != NULL ? pend->recording :
      __atomic_load_n (&g_v2_seq_active, __ATOMIC_ACQUIRE))) {
    SeqEntry2 * sq = g_new0 (SeqEntry2, 1);
    const char * kname2 = pipe ? g_hash_table_lookup (g_pipe_names, pipe) : NULL;
    g_strlcpy (sq->pipeline, kname2 ? kname2 : "?", sizeof (sq->pipeline));
    if (pr != NULL && pr->pipeline_id[0])
      g_strlcpy (sq->pipeline_id, pr->pipeline_id, sizeof (sq->pipeline_id));
    sq->dispatch_kind = (guint8)(kind - H_DISPATCH_TG);
    sq->has_call_site = TRUE;
    sq->call_site = csh;
    if (kind == H_DISPATCH_IND) {
      sq->ind_storage = 255;
      sq->ind_buf_id = (guint64) (guintptr) ind_buf;
      sq->ind_gpu = ind_gpu;
      sq->ind_off = ind_off;
      /* read after completion; only a known command buffer has a handler */
      if (pend != NULL && ind_buf != NULL) {
        sq->ind_buf = ind_buf;
        ((id (*)(id, SEL)) objc_msgSend) ((id) ind_buf, sel_registerName ("retain"));
      }
    }
    if (grid) { sq->grid[0]=(guint32)grid[0]; sq->grid[1]=(guint32)grid[1]; sq->grid[2]=(guint32)grid[2]; }
    if (tg)   { sq->group[0]=(guint32)tg[0];  sq->group[1]=(guint32)tg[1];  sq->group[2]=(guint32)tg[2]; }
    /* copy only the winning binding kind per slot: buffer XOR bytes, never both */
    EncSlot * sslots = pipe ? g_hash_table_lookup (g_enc_slots, self) : NULL;
    if (sslots != NULL) {
      for (int i = 0; i < 32; i++) {
        if (sslots[i].kind == SLOT_BUFFER) {
          sq->bufs[i].obj      = sslots[i].buf_obj;
          sq->bufs[i].len      = sslots[i].buf_len;
          sq->bufs[i].offset   = sslots[i].buf_offset;
          sq->bufs[i].gpu_addr = sslots[i].buf_gpu_addr;
          if (sslots[i].buf_small_hex != NULL)
            sq->bufs[i].small_hex = g_strdup (sslots[i].buf_small_hex);
        } else if (sslots[i].kind == SLOT_BYTES) {
          sq->consts[i].len = (guint64) sslots[i].bytes_len;
          if (sslots[i].bytes_hex != NULL)
            sq->consts[i].hex = g_strdup (sslots[i].bytes_hex);
        }
      }
    }
    seq_add2 (sq, pend);
  }

  g_mutex_unlock (&g_lock);

  /* Optional sampled detail log */
  if (g_v2_sample_n > 0 && n % g_v2_sample_n == 0) {
    const char * kname = pipe ? g_hash_table_lookup (g_pipe_names, pipe) : NULL;
    if (!kname) kname = "?";
    fprintf (g_out, "sample#%llu kernel=%s grid=(%zu,%zu,%zu) tg=(%zu,%zu,%zu)%s\n",
        (unsigned long long) n, kname,
        sk.grid[0], sk.grid[1], sk.grid[2],
        sk.tg[0],   sk.tg[1],   sk.tg[2],
        kind == H_DISPATCH_IND ? " indirect (grid in buffer)" : "");
  }
}

static void
metal2_on_leave (GumInvocationContext * ic, gpointer user_data)
{
  int kind = GPOINTER_TO_INT (user_data);
  gpointer ret = gum_invocation_context_get_return_value (ic);

  if (kind == H_NEW_ENCODER) {
    gpointer * slot = GUM_IC_GET_INVOCATION_DATA (ic, gpointer);
    if (ret != NULL && *slot != NULL) {
      g_mutex_lock (&g_lock);
      g_hash_table_insert (g_enc_cb2, ret, *slot);
      CbPending2 * pend = cb_pending2_get (*slot);
      g_ptr_array_add (pend->encoders, ret);
      g_mutex_unlock (&g_lock);
    }
    return;
  }

  if (kind == H_NEWLIB_SRC) {
    NewLibData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibData2);
    if (ret != NULL && *slot != NULL) {
      g_mutex_lock (&g_lock);
      /* always overwrite: ObjC ARC recycles lib pointers after release,
       * so a stale entry at the same address must be replaced */
      char * old = g_hash_table_lookup (g_lib_src2, ret);
      if (old != NULL) g_free (old);
      g_hash_table_insert (g_lib_src2, ret, *slot);
      g_mutex_unlock (&g_lock);
    } else {
      g_free (*slot);
    }
    return;
  }

  if (kind == H_NEWFN_NAME) {
    NewFnData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewFnData2);
    if (ret != NULL) {
      g_mutex_lock (&g_lock);
      /* overwrite: ObjC may reuse fn pointer after release */
      g_hash_table_insert (g_fn_to_lib2, ret, slot->lib);
      /* plain newFunctionWithName: has no constants; clear any stale entries */
      g_hash_table_insert (g_fn_const2, ret, NULL);
      GPtrArray * old_arr = g_hash_table_lookup (g_fn_const_array2, ret);
      if (old_arr) g_ptr_array_free (old_arr, TRUE);
      g_hash_table_insert (g_fn_const_array2, ret, NULL);
      g_mutex_unlock (&g_lock);
    }
    g_free (slot->name);
    return;
  }

  if (kind == H_NEWPIPE_FN || kind == H_NEWPIPE_FN_OPT || kind == H_NEWPIPE_DESC) {
    PipeFnData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, PipeFnData2);
    if (ret != NULL) {
      g_mutex_lock (&g_lock);
      /* store in existing g_pipe_names for dispatch handler compatibility */
      g_hash_table_insert (g_pipe_names, ret, slot->name);
      PipeRecord2 * pr = pipe_record2_reset (ret);
      g_strlcpy (pr->function, slot->name, sizeof (pr->function));
      /* look up source: fn -> lib -> source, then verify by text search */
      gpointer lib = g_hash_table_lookup (g_fn_to_lib2, slot->fn);
      char * src = lib ? g_hash_table_lookup (g_lib_src2, lib) : NULL;
      /* verify that the function name actually appears in the resolved source;
       * fn->lib pointer aliasing can produce a wrong mapping */
      if (src != NULL && strstr (src, slot->name) == NULL) {
        src = NULL;
        GHashTableIter src_it; gpointer sk, sv;
        g_hash_table_iter_init (&src_it, g_lib_src2);
        while (g_hash_table_iter_next (&src_it, &sk, &sv)) {
          if (strstr ((char *) sv, slot->name) != NULL) {
            src = (char *) sv;
            break;
          }
        }
        if (src != NULL)
          fprintf (g_out, "metal2 source-remap kernel=%s (fn->lib alias corrected)\n",
              slot->name);
        else
          fprintf (g_out, "metal2 source-not-found kernel=%s\n", slot->name);
      }
      if (src != NULL) {
        sha256_hex (src, strlen (src), pr->src_sha256);
        g_snprintf (pr->src_path, sizeof (pr->src_path),
            "kernels/%s.metal", pr->src_sha256);
        char full[640];
        g_snprintf (full, sizeof (full), "%s/%s.metal",
            g_v2_src_dir, pr->src_sha256);
        if (access (full, F_OK) != 0) {
          FILE * sf = fopen (full, "w");
          if (sf) { fputs (src, sf); fclose (sf); }
        }
        fprintf (g_out, "metal2 source kernel=%s sha256=%s\n",
            slot->name, pr->src_sha256);
      }
      /* populate lib_sha256 and lib_path from metallib binary hooks (URL/data/default) */
      {
        char * lib_sha  = lib ? g_hash_table_lookup (g_lib_sha2,  lib) : NULL;
        char * lib_path = lib ? g_hash_table_lookup (g_lib_path2, lib) : NULL;
        if (lib_sha)  g_strlcpy (pr->lib_sha256, lib_sha,  65);
        if (lib_path) g_strlcpy (pr->lib_path,   lib_path, sizeof (pr->lib_path));
      }
      /* populate const_hash from function constants hooks */
      {
        char * fconst = g_hash_table_lookup (g_fn_const2, slot->fn);
        if (fconst) g_strlcpy (pr->const_hash, fconst, 65);
      }
      /* populate const_array from MTLFunctionConstantValues setter hooks */
      {
        GPtrArray * fn_arr = g_hash_table_lookup (g_fn_const_array2, slot->fn);
        if (fn_arr && fn_arr->len > 0 && pr->const_array == NULL) {
          pr->const_array = g_ptr_array_new_with_free_func (g_free);
          for (guint ci = 0; ci < fn_arr->len; ci++) {
            ConstVal2 * src = g_ptr_array_index (fn_arr, ci);
            ConstVal2 * dst = g_new (ConstVal2, 1);
            *dst = *src;
            g_ptr_array_add (pr->const_array, dst);
          }
        }
      }
      /* compute stable pipeline_id from lib/source sha + function + constants */
      compute_pipeline_id (pr);
      /* read MTLComputePipelineReflection argument info if available */
      if (!pr->args_valid && slot->refl_ptr != NULL) {
        id refl = *(id *) slot->refl_ptr;
        if (refl != NULL) {
          id args_arr = ((id (*)(id, SEL)) objc_msgSend) (
              refl, sel_registerName ("arguments"));
          if (args_arr != NULL) {
            NSUInteger count = ((NSUInteger (*)(id, SEL)) objc_msgSend) (
                args_arr, sel_registerName ("count"));
            for (NSUInteger ai = 0; ai < count; ai++) {
              id arg = ((id (*)(id, SEL, NSUInteger)) objc_msgSend) (
                  args_arr, sel_registerName ("objectAtIndex:"), ai);
              NSUInteger idx = ((NSUInteger (*)(id, SEL)) objc_msgSend) (
                  arg, sel_registerName ("index"));
              if (idx >= 32) continue;
              pr->args[idx].declared   = TRUE;
              pr->args[idx].arg_type   = (guint8) ((NSUInteger (*)(id, SEL)) objc_msgSend) (
                  arg, sel_registerName ("type"));
              pr->args[idx].arg_access = (guint8) ((NSUInteger (*)(id, SEL)) objc_msgSend) (
                  arg, sel_registerName ("access"));
              pr->args[idx].arg_size   = (guint32) ((NSUInteger (*)(id, SEL)) objc_msgSend) (
                  arg, sel_registerName ("bufferDataSize"));
            }
            /* only set args_valid when reflection actually returned data */
            if (count > 0)
              pr->args_valid = TRUE;
          }
        }
      }
      g_mutex_unlock (&g_lock);
    } else {
      g_free (slot->name);
    }
    return;
  }

  if (kind == H_NEWLIB_URL) {
    NewLibUrlData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibUrlData2);
    if (ret != NULL && *slot != NULL) {
      char sha[65];
      compute_file_sha256 (*slot, sha);
      if (sha[0]) {
        g_mutex_lock (&g_lock);
        g_hash_table_insert (g_lib_sha2, ret, g_strdup (sha));
        g_hash_table_insert (g_lib_path2, ret, g_strdup (*slot));
        g_mutex_unlock (&g_lock);
        fprintf (g_out, "metal2 lib-url sha256=%s path=%s\n", sha, *slot);
      }
    }
    g_free (*slot);
    return;
  }

  if (kind == H_NEWLIB_FILE) {
    NewLibUrlData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibUrlData2);
    if (ret != NULL && *slot != NULL) {
      char sha[65];
      compute_file_sha256 (*slot, sha);
      if (sha[0]) {
        g_mutex_lock (&g_lock);
        g_hash_table_insert (g_lib_sha2, ret, g_strdup (sha));
        g_hash_table_insert (g_lib_path2, ret, g_strdup (*slot));
        g_mutex_unlock (&g_lock);
        fprintf (g_out, "metal2 lib-file sha256=%s path=%s\n", sha, *slot);
      }
    }
    g_free (*slot);
    return;
  }

  if (kind == H_NEWLIB_DATA) {
    NewLibDataObjData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewLibDataObjData2);
    if (ret != NULL && *slot != NULL) {
      const guint8 * bytes = ((const guint8 * (*)(id, SEL)) objc_msgSend) (
          *slot, sel_registerName ("bytes"));
      NSUInteger blen = bytes ? ((NSUInteger (*)(id, SEL)) objc_msgSend) (
          *slot, sel_registerName ("length")) : 0;
      if (bytes != NULL && blen > 0) {
        char sha[65];
        sha256_hex (bytes, (size_t) blen, sha);
        g_mutex_lock (&g_lock);
        g_hash_table_insert (g_lib_sha2, ret, g_strdup (sha));
        g_mutex_unlock (&g_lock);
        fprintf (g_out, "metal2 lib-data sha256=%s len=%lu\n",
            sha, (unsigned long) blen);
      }
    }
    return;
  }

  if (kind == H_NEWLIB_DEFAULT) {
    if (ret != NULL) {
      char exe[1024] = "";
      uint32_t esz = sizeof (exe);
      _NSGetExecutablePath (exe, &esz);
      char mlib[1056] = "";
      char * sl = exe[0] ? strrchr (exe, '/') : NULL;
      if (sl) {
        g_snprintf (mlib, sizeof (mlib), "%.*s/default.metallib",
            (int)(sl - exe), exe);
      }
      char sha[65] = "";
      if (mlib[0]) compute_file_sha256 (mlib, sha);
      if (sha[0]) {
        g_mutex_lock (&g_lock);
        g_hash_table_insert (g_lib_sha2, ret, g_strdup (sha));
        g_hash_table_insert (g_lib_path2, ret, g_strdup (mlib));
        g_mutex_unlock (&g_lock);
        fprintf (g_out, "metal2 lib-default sha256=%s path=%s\n", sha, mlib);
      }
    }
    return;
  }

  if (kind == H_NEWFN_CONSTANTS || kind == H_NEWFN_DESC) {
    NewFnData2 * slot = GUM_IC_GET_INVOCATION_DATA (ic, NewFnData2);
    if (ret != NULL) {
      g_mutex_lock (&g_lock);
      g_hash_table_insert (g_fn_to_lib2, ret, slot->lib);
      /* store const_hash (write NULL to clear stale entry if hash is empty) */
      g_hash_table_insert (g_fn_const2, ret,
          slot->const_hash[0] ? g_strdup (slot->const_hash) : NULL);
      /* store const_array (transfer ownership; free old if any) */
      GPtrArray * old_arr = g_hash_table_lookup (g_fn_const_array2, ret);
      if (old_arr) g_ptr_array_free (old_arr, TRUE);
      g_hash_table_insert (g_fn_const_array2, ret, slot->const_arr);
      slot->const_arr = NULL;  /* ownership transferred */
      g_mutex_unlock (&g_lock);
    }
    g_free (slot->name);
    if (slot->const_arr) g_ptr_array_free (slot->const_arr, TRUE);
    return;
  }
}

static GumInvocationListener *
metal2_listener_for (int kind)
{
  if (g_metal2_lsnrs[kind] == NULL)
    g_metal2_lsnrs[kind] = gum_make_call_listener (metal2_on_enter,
        metal2_on_leave, GINT_TO_POINTER (kind), NULL);
  return g_metal2_lsnrs[kind];
}

static void
metal2_install_hooks (void)
{
  static gboolean done = FALSE;
  if (done) return;
  done = TRUE;

  static const HookSpec enc[] = {
    { H_DISPATCH_TG, "dispatchThreadgroups:threadsPerThreadgroup:" },
    { H_DISPATCH_T,  "dispatchThreads:threadsPerThreadgroup:" },
    { H_DISPATCH_IND,
      "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:"
      "threadsPerThreadgroup:" },
    { H_SETPIPE,          "setComputePipelineState:" },
    { H_SETBYTES,         "setBytes:length:atIndex:" },
    { H_SETBUFFER,        "setBuffer:offset:atIndex:" },
    { H_SETBUFFER_OFFSET, "setBufferOffset:atIndex:" },
    { H_ENDENCODING,      "endEncoding" },
    { H_EXEC_ICB,         "executeCommandsInBuffer:withRange:" },
    /* Metal 4 routes blit copies through compute encoder, not MTLBlitCommandEncoder */
    { H_BLIT_COPY,        "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:" },
    /* batch buffer setter */
    { H_SETBUFFERS,       "setBuffers:offsets:withRange:" },
    /* unhooked setter counts (non-zero marks capture incomplete) */
    { H_COUNT_TEXTURE,          "setTexture:atIndex:" },
    { H_COUNT_TEXTURES_RANGE,   "setTextures:withRange:" },
    { H_COUNT_SAMPLER,          "setSamplerState:atIndex:" },
    { H_COUNT_SAMPLERS_RANGE,   "setSamplerStates:withRange:" },
    { H_COUNT_THREADGROUP_MEM,  "setThreadgroupMemoryLength:atIndex:" },
    { H_COUNT_BUFFER_STRIDE,    "setBuffer:offset:attributeStride:atIndex:" },
  };
  static const HookSpec blit[] = {
    { H_BLIT_COPY, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:" },
  };
  static const HookSpec dev[] = {
    { H_NEWPIPE_FN,     "newComputePipelineStateWithFunction:error:" },
    { H_NEWPIPE_FN_OPT, "newComputePipelineStateWithFunction:options:reflection:error:" },
    { H_NEWPIPE_DESC,   "newComputePipelineStateWithDescriptor:options:reflection:error:" },
    { H_NEWLIB_SRC,     "newLibraryWithSource:options:error:" },
    /* metallib binary provenance */
    { H_NEWLIB_URL,     "newLibraryWithURL:error:" },
    { H_NEWLIB_DATA,    "newLibraryWithData:error:" },
    { H_NEWLIB_DEFAULT, "newDefaultLibrary" },
    { H_NEWLIB_FILE,    "newLibraryWithFile:error:" },
  };
  static const HookSpec lib[] = {
    { H_NEWFN_NAME,       "newFunctionWithName:" },
    { H_NEWFN_CONSTANTS,  "newFunctionWithName:constantValues:error:" },
    { H_NEWFN_DESC,       "newFunctionWithDescriptor:error:" },
  };
  static const HookSpec cb_spec[] = {
    { H_COMMIT, "commit" },
    /* encoder constructors: encoder -> command buffer membership */
    { H_NEW_ENCODER, "computeCommandEncoder" },
    { H_NEW_ENCODER, "computeCommandEncoderWithDispatchType:" },
    { H_NEW_ENCODER, "computeCommandEncoderWithDescriptor:" },
    { H_NEW_ENCODER, "blitCommandEncoder" },
    { H_NEW_ENCODER, "blitCommandEncoderWithDescriptor:" },
  };

  /* Use a local hook_protocol-style loop for metal2 listeners */
  Protocol * protos[5]; int nspecs[5];
  const HookSpec * specs[5];
  protos[0] = objc_getProtocol ("MTLComputeCommandEncoder");
  specs[0] = enc;  nspecs[0] = (int)(sizeof (enc)     / sizeof (enc[0]));
  protos[1] = objc_getProtocol ("MTLDevice");
  specs[1] = dev;  nspecs[1] = (int)(sizeof (dev)     / sizeof (dev[0]));
  protos[2] = objc_getProtocol ("MTLLibrary");
  specs[2] = lib;  nspecs[2] = (int)(sizeof (lib)     / sizeof (lib[0]));
  protos[3] = objc_getProtocol ("MTLCommandBuffer");
  specs[3] = cb_spec; nspecs[3] = (int)(sizeof (cb_spec) / sizeof (cb_spec[0]));
  protos[4] = objc_getProtocol ("MTLBlitCommandEncoder");
  specs[4] = blit; nspecs[4] = (int)(sizeof (blit)    / sizeof (blit[0]));

  int total = 0;
  gum_interceptor_begin_transaction (g_interceptor);
  for (int pi = 0; pi < 5; pi++) {
    Protocol * proto = protos[pi];
    if (proto == NULL) continue;
    unsigned int ncls = 0;
    Class * classes = objc_copyClassList (&ncls);
    for (unsigned int ci = 0; ci < ncls; ci++) {
      Class c = classes[ci];
      gboolean conforms = FALSE;
      for (Class k = c; k != NULL; k = class_getSuperclass (k))
        if (class_conformsToProtocol (k, proto)) conforms = TRUE;
      if (!conforms) continue;
      for (int si = 0; si < nspecs[pi]; si++) {
        Method m = class_getInstanceMethod (c, sel_registerName (specs[pi][si].sel));
        if (m == NULL) continue;
        IMP imp = method_getImplementation (m);
        if (g_hash_table_contains (g_hooked_imps, imp)) continue;
        g_hash_table_add (g_hooked_imps, imp);
        GumAttachReturn r = gum_interceptor_attach (g_interceptor, (gpointer) imp,
            metal2_listener_for (specs[pi][si].kind), NULL);
        fprintf (g_out, "metal2 hook -[%s %s] -> %s\n",
            class_getName (c), specs[pi][si].sel,
            r == GUM_ATTACH_OK ? "ok" : "FAILED");
        if (r == GUM_ATTACH_OK) total++;
      }
    }
    free (classes);
  }
  /* Extra pass: catch Metal 4 encoders that implement copyFromBuffer:... but don't
     conform to MTLBlitCommandEncoder or MTLComputeCommandEncoder.  Scan all classes. */
  {
    SEL copy_sel = sel_registerName (
        "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:");
    unsigned int ncls = 0;
    Class * classes = objc_copyClassList (&ncls);
    for (unsigned int ci = 0; ci < ncls; ci++) {
      Class c = classes[ci];
      Method m = class_getInstanceMethod (c, copy_sel);
      if (m == NULL) continue;
      IMP imp = method_getImplementation (m);
      if (g_hash_table_contains (g_hooked_imps, imp)) continue;
      g_hash_table_add (g_hooked_imps, imp);
      GumAttachReturn r = gum_interceptor_attach (g_interceptor, (gpointer) imp,
          metal2_listener_for (H_BLIT_COPY), NULL);
      fprintf (g_out, "metal2 hook (extra) -[%s copyFromBuffer:...] -> %s\n",
          class_getName (c), r == GUM_ATTACH_OK ? "ok" : "FAILED");
      if (r == GUM_ATTACH_OK) total++;
    }
    free (classes);
  }

  /* Hook MTLFunctionConstantValues and all concrete subclasses (class cluster) */
  {
    static const HookSpec cv_specs[] = {
      { H_SETCONSTVAL_IDX,   "setConstantValue:type:atIndex:" },
      { H_SETCONSTVAL_NAME,  "setConstantValue:type:withName:" },
      { H_SETCONSTVAL_RANGE, "setConstantValues:type:withRange:" },
      { H_SETCONSTVAL_RESET, "reset" },
    };
    Class cv_base = objc_getClass ("MTLFunctionConstantValues");
    if (cv_base != NULL) {
      unsigned int ncls2 = 0;
      Class * all_classes = objc_copyClassList (&ncls2);
      for (unsigned int ci2 = 0; ci2 < ncls2; ci2++) {
        Class c = all_classes[ci2];
        /* include the base class and every subclass */
        gboolean is_cv = (c == cv_base);
        if (!is_cv) {
          for (Class k = class_getSuperclass (c); k != NULL; k = class_getSuperclass (k))
            if (k == cv_base) { is_cv = TRUE; break; }
        }
        if (!is_cv) continue;
        for (int si = 0; si < 4; si++) {
          Method m = class_getInstanceMethod (c, sel_registerName (cv_specs[si].sel));
          if (m == NULL) continue;
          IMP imp = method_getImplementation (m);
          if (g_hash_table_contains (g_hooked_imps, imp)) continue;
          g_hash_table_add (g_hooked_imps, imp);
          GumAttachReturn r = gum_interceptor_attach (g_interceptor,
              (gpointer) imp, metal2_listener_for (cv_specs[si].kind), NULL);
          fprintf (g_out, "metal2 hook -[%s %s] -> %s\n",
              class_getName (c), cv_specs[si].sel,
              r == GUM_ATTACH_OK ? "ok" : "FAILED");
          if (r == GUM_ATTACH_OK) total++;
        }
      }
      free (all_classes);
    }
  }

  gum_interceptor_end_transaction (g_interceptor);
  fprintf (g_out, "metal2 hooks installed: %d\n", total);
  fflush (g_out);
}

static void
on_metal2_device_created (GumInvocationContext * ic, gpointer user_data)
{
  (void) ic; (void) user_data;
  metal2_install_hooks ();
}

/* cv_cleanup_dealloc — called when a MTLFunctionConstantValues is freed.
 * Removes the cv's entry from g_cv_entries2 to prevent stale data at recycled addresses. */
static void
cv_cleanup_dealloc (id self, SEL _cmd)
{
  Ivar iv = class_getInstanceVariable (g_cv_cleanup_cls, "tracked_ptr");
  gpointer cv_ptr = iv ? *(gpointer *)((char *)self + ivar_getOffset (iv)) : NULL;
  if (cv_ptr != NULL) {
    g_mutex_lock (&g_lock);
    GPtrArray * arr = g_hash_table_lookup (g_cv_entries2, cv_ptr);
    if (arr != NULL) {
      g_hash_table_steal (g_cv_entries2, cv_ptr);
      g_ptr_array_free (arr, TRUE);
    }
    g_mutex_unlock (&g_lock);
  }
  struct objc_super sup = { self, class_getSuperclass (g_cv_cleanup_cls) };
  ((void (*)(struct objc_super *, SEL)) objc_msgSendSuper) (&sup, sel_registerName ("dealloc"));
}

/* cv_install_cleanup — attach a FPCVCleanup object to cv_obj so its lifetime mirrors cv_obj. */
static void
cv_install_cleanup (id cv_obj)
{
  if (g_cv_cleanup_cls == Nil || cv_obj == nil) return;
  id cleanup = class_createInstance (g_cv_cleanup_cls, 0);
  if (cleanup == nil) return;
  Ivar iv = class_getInstanceVariable (g_cv_cleanup_cls, "tracked_ptr");
  if (iv) *(gpointer *)((char *)cleanup + ivar_getOffset (iv)) = (gpointer)cv_obj;
  /* OBJC_ASSOCIATION_RETAIN_NONATOMIC: runtime retains cleanup while cv_obj is alive */
  objc_setAssociatedObject (cv_obj, &g_cv_cleanup_key, cleanup,
      OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  /* Balance the implicit +1 from class_createInstance; association now owns the ref */
  ((void (*)(id, SEL)) objc_msgSend) (cleanup, sel_registerName ("release"));
}

static void
metal2_init (void)
{
  g_pipe_records2 = g_hash_table_new (NULL, NULL);
  g_lib_src2      = g_hash_table_new (NULL, NULL);
  g_fn_to_lib2    = g_hash_table_new (NULL, NULL);
  g_lib_sha2      = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  g_lib_path2     = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  g_fn_const2     = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  g_cv_entries2   = g_hash_table_new (NULL, NULL);
  g_fn_const_array2 = g_hash_table_new (NULL, NULL);
  g_enc_slots     = g_hash_table_new (NULL, NULL);
  g_enc_cb2       = g_hash_table_new (NULL, NULL);
  g_cb_pending2   = g_hash_table_new (NULL, NULL);
  g_retired_pipes2 = g_ptr_array_new ();
  memset ((void *) g_unhooked_counts, 0, sizeof (g_unhooked_counts));
  g_cbrecs2       = g_ptr_array_new ();
  g_mutex_init (&g_cbr_lock);
  /* reuse g_enc_pipe, g_pipe_names, g_hooked_imps from metal_init if already created */
  if (g_pipe_names   == NULL) g_pipe_names   = g_hash_table_new (NULL, NULL);
  if (g_enc_pipe     == NULL) g_enc_pipe     = g_hash_table_new (NULL, NULL);
  if (g_hooked_imps  == NULL) g_hooked_imps  = g_hash_table_new (NULL, NULL);
  if (g_bt == NULL) {
    g_bt = gum_backtracer_make_accurate ();
    if (g_bt == NULL)
      g_bt = gum_backtracer_make_fuzzy ();
  }

  const char * sn = getenv ("FPROF_SAMPLE");
  g_v2_sample_n = sn ? (guint) atoi (sn) : 0;

  const char * sr = getenv ("FPROF_SEQUENCE_ROUNDS");
  g_v2_seq_rounds = sr ? (guint) atoi (sr) : 0;
  if (g_v2_seq_rounds > 0) {
    g_v2_seq_entries = g_ptr_array_new ();
    __atomic_store_n (&g_v2_seq_active, 1, __ATOMIC_RELEASE);
    fprintf (g_out, "metal2 sequence: recording %u rounds\n", g_v2_seq_rounds);
  }

  const char * wl = getenv ("FPROF_WORKLOAD");
  g_strlcpy (g_workload_name, wl ? wl : "unknown", sizeof (g_workload_name));

  const char * jp = getenv ("FPROF_CAPTURE_JSON");
  if (jp) {
    g_strlcpy (g_v2_json_path, jp, sizeof (g_v2_json_path));
  } else {
    /* No FPROF_CAPTURE_JSON: refuse to silently write to HOME */
    fprintf (g_out, "metal2 FATAL: FPROF_CAPTURE_JSON is not set; "
        "capture output path is required\n");
    fflush (g_out);
    g_v2_json_path[0] = '\0';
    return;  /* don't proceed to g_path_get_dirname("") → ./kernels */
  }

  const char * rid = getenv ("FPROF_RUN_ID");
  g_strlcpy (g_v2_run_id, rid ? rid : "", sizeof (g_v2_run_id));

  /* src dir = directory of JSON output + "/kernels" */
  char * jdir = g_path_get_dirname (g_v2_json_path);
  g_snprintf (g_v2_src_dir, sizeof (g_v2_src_dir), "%s/kernels", jdir);
  g_free (jdir);
  g_mkdir_with_parents (g_v2_src_dir, 0755);

  fprintf (g_out, "metal2 init: json=%s src_dir=%s\n",
      g_v2_json_path, g_v2_src_dir);

  /* Compute binary SHA256 from the full executable path */
  {
    char exe_path[1024] = "";
    uint32_t exe_size = sizeof (exe_path);
    if (_NSGetExecutablePath (exe_path, &exe_size) == 0 && exe_path[0] != '\0') {
      char cmd[1200];
      snprintf (cmd, sizeof (cmd), "shasum -a 256 '%s' 2>/dev/null", exe_path);
      FILE * p = popen (cmd, "r");
      if (p) {
        fscanf (p, "%64s", g_v2_binary_sha);
        pclose (p);
      }
    }
  }

  /* Register FPCVCleanup ObjC class for MTLFunctionConstantValues lifetime tracking.
   * Instances are attached to cv objects via objc_setAssociatedObject; dealloc removes
   * g_cv_entries2[cv_ptr] so recycled addresses don't inherit stale constants. */
  if (g_cv_cleanup_cls == Nil) {
    Class NSObject_cls = objc_getClass ("NSObject");
    if (NSObject_cls != Nil) {
      g_cv_cleanup_cls = objc_getClass ("FPCVCleanup");
      if (g_cv_cleanup_cls == Nil) {
        g_cv_cleanup_cls = objc_allocateClassPair (NSObject_cls, "FPCVCleanup", 0);
        if (g_cv_cleanup_cls != Nil) {
          guint8 align = (sizeof (gpointer) == 8) ? 3 : 2;
          class_addIvar (g_cv_cleanup_cls, "tracked_ptr",
              sizeof (gpointer), align, "^v");
          class_addMethod (g_cv_cleanup_cls, sel_registerName ("dealloc"),
              (IMP) cv_cleanup_dealloc, "v@:");
          objc_registerClassPair (g_cv_cleanup_cls);
          fprintf (g_out, "metal2 init: FPCVCleanup registered\n");
        } else {
          fprintf (g_out, "metal2 init: FPCVCleanup registration FAILED\n");
        }
      }
    }
  }

  /* Lazy hook: AGX driver classes are only registered after MTLCreateSystemDefaultDevice.
   * Hook device-creation exports; on_metal2_device_created then calls install_hooks. */
  GumModule * metal = gum_process_find_module_by_name ("Metal");
  if (metal == NULL)
    metal = gum_module_load (
        "/System/Library/Frameworks/Metal.framework/Metal", NULL);
  if (metal != NULL) {
    GumInvocationListener * l = gum_make_call_listener (NULL,
        on_metal2_device_created, NULL, NULL);
    const char * fns[] = { "MTLCreateSystemDefaultDevice", "MTLCopyAllDevices", NULL };
    for (const char ** f = fns; *f != NULL; f++) {
      GumAddress a = gum_module_find_export_by_name (metal, *f);
      if (a != 0) {
        GumAttachReturn r = gum_interceptor_attach (g_interceptor,
            GSIZE_TO_POINTER (a), l, NULL);
        fprintf (g_out, "metal2 hook %s -> %s\n", *f,
            r == GUM_ATTACH_OK ? "ok" : "FAILED");
      }
    }
    g_object_unref (metal);
  }
}

static void
metal2_symbolize_cs (CSEntry2 * ce)
{
  if (ce->sym_done) return;
  ce->sym_done = TRUE;
  for (guint i = 0; i < ce->ra.len && i < 8; i++) {
    Dl_info info;
    if (dladdr (ce->ra.items[i], &info) && info.dli_sname) {
      char * d = demangle (info.dli_sname);
      const char * img = info.dli_fname ? strrchr (info.dli_fname, '/') : NULL;
      img = img ? img + 1 : "?";
      /* skip Metal/AGX internals */
      if (strstr (img, "AGX") || strcmp (img, "Metal") == 0) {
        g_free (d); ce->frames[i][0] = '\0'; continue;
      }
      g_snprintf (ce->frames[i], 256, "%s!%s", img, d);
      g_free (d);
    } else {
      g_snprintf (ce->frames[i], 256, "0x%llx",
          (unsigned long long)(guintptr) ce->ra.items[i]);
    }
  }
}

static gint
seq_entry2_cmp (gconstpointer a, gconstpointer b)
{
  const SeqEntry2 * x = *(SeqEntry2 * const *) a;
  const SeqEntry2 * y = *(SeqEntry2 * const *) b;
  if (x->cb_seq != y->cb_seq)
    return x->cb_seq < y->cb_seq ? -1 : 1;
  return x->order < y->order ? -1 : x->order > y->order ? 1 : 0;
}

static gint
cbrec2_cmp (gconstpointer a, gconstpointer b)
{
  const CbRec2 * x = *(CbRec2 * const *) a;
  const CbRec2 * y = *(CbRec2 * const *) b;
  return x->seq < y->seq ? -1 : x->seq > y->seq ? 1 : 0;
}

static void
metal2_dump (void)
{
  if (g_v2_json_path[0] == '\0') {
    fprintf (g_out, "metal2: no output path set, dump skipped\n");
    return;
  }

  /* Wait briefly for any in-flight completion handlers */
  g_usleep (200000);  /* 200 ms */

  /* Sort CB records by sequence */
  g_ptr_array_sort (g_cbrecs2, cbrec2_cmp);

  /* Collect all PipeRecord2 entries (active + retired) */
  GPtrArray * pipes = g_ptr_array_new ();
  {
    GHashTableIter it; gpointer k, v;
    g_hash_table_iter_init (&it, g_pipe_records2);
    while (g_hash_table_iter_next (&it, &k, &v))
      if (k != GSIZE_TO_POINTER (0))
        g_ptr_array_add (pipes, v);
  }
  for (guint ri = 0; ri < g_retired_pipes2->len; ri++)
    g_ptr_array_add (pipes, g_ptr_array_index (g_retired_pipes2, ri));

  /* Write JSON */
  FILE * jf = fopen (g_v2_json_path, "w");
  if (jf == NULL) {
    fprintf (g_out, "metal2: cannot open %s\n", g_v2_json_path);
    return;
  }

  /* schema v2 header: add pid, executable path, argv_sha256 */
  char exe_path_hdr[1024] = "";
  char argv_sha256_hdr[65] = "";
  {
    uint32_t esz = sizeof (exe_path_hdr);
    _NSGetExecutablePath (exe_path_hdr, &esz);
    char *** argv_ptr = _NSGetArgv ();
    if (argv_ptr != NULL && *argv_ptr != NULL) {
      CC_SHA256_CTX ctx;
      CC_SHA256_Init (&ctx);
      for (char ** ap = *argv_ptr; *ap != NULL; ap++)
        CC_SHA256_Update (&ctx, *ap, (CC_LONG)(strlen (*ap) + 1));
      unsigned char d[CC_SHA256_DIGEST_LENGTH];
      CC_SHA256_Final (d, &ctx);
      for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
        snprintf (argv_sha256_hdr + 2*i, 3, "%02x", d[i]);
    }
  }
  fprintf (jf, "{\n");
  fprintf (jf, "  \"schema\": \"dbtp.capture/2\",\n");
  fprintf (jf, "  \"tool\": \"frida\",\n");
  fprintf (jf, "  \"pid\": %d,\n", (int) getpid ());
  fprintf (jf, "  \"executable\": ");
  json_write_str (jf, exe_path_hdr[0] ? exe_path_hdr : "unknown");
  fprintf (jf, ",\n");
  fprintf (jf, "  \"argv_sha256\": ");
  json_write_str (jf, argv_sha256_hdr[0] ? argv_sha256_hdr : "");
  fprintf (jf, ",\n");
  fprintf (jf, "  \"workload\": ");
  json_write_str (jf, g_workload_name);
  fprintf (jf, ",\n");
  fprintf (jf, "  \"binary_sha256\": ");
  json_write_str (jf, g_v2_binary_sha);
  fprintf (jf, ",\n");
  fprintf (jf, "  \"run_id\": ");
  json_write_str (jf, g_v2_run_id[0] ? g_v2_run_id : "");
  fprintf (jf, ",\n");
  /* Pre-scan for kernels with no library provenance (neither source nor metallib hook) */
  gboolean has_unknown_lib_origin = FALSE;
  for (guint pi = 0; pi < pipes->len; pi++) {
    PipeRecord2 * pr = g_ptr_array_index (pipes, pi);
    if (!pr->src_sha256[0] && !pr->lib_sha256[0])
      has_unknown_lib_origin = TRUE;
  }

  /* unhooked setter counts — non-zero marks the capture incomplete */
  {
    guint64 total_unhooked = 0;
    for (int ui = 0; ui < 6; ui++) total_unhooked += g_unhooked_counts[ui];
    gboolean incomplete = (total_unhooked > 0) || g_v2_unknown_const_type
                          || has_unknown_lib_origin;
    fprintf (jf, "  \"incomplete\": %s,\n", incomplete ? "true" : "false");
    fprintf (jf, "  \"unhooked_calls\": {"
        "\"setTexture_atIndex\":%llu,"
        "\"setTextures_withRange\":%llu,"
        "\"setSamplerState_atIndex\":%llu,"
        "\"setSamplerStates_withRange\":%llu,"
        "\"setThreadgroupMemoryLength_atIndex\":%llu,"
        "\"setBuffer_offset_attributeStride_atIndex\":%llu},\n",
        (unsigned long long) g_unhooked_counts[0],
        (unsigned long long) g_unhooked_counts[1],
        (unsigned long long) g_unhooked_counts[2],
        (unsigned long long) g_unhooked_counts[3],
        (unsigned long long) g_unhooked_counts[4],
        (unsigned long long) g_unhooked_counts[5]);
  }
  /* command-buffer membership: "encoder" when every dispatch's encoder was
   * traced to the command buffer that created it */
  {
    guint64 owned = g_v2_owned_disp, unowned = g_v2_unowned_disp;
    fprintf (jf, "  \"cb_membership\": \"%s\",\n",
        unowned == 0 ? "encoder" : owned == 0 ? "next_commit" : "mixed");
    fprintf (jf, "  \"dispatches_without_encoder_owner\": %llu,\n",
        (unsigned long long) unowned);
    fprintf (jf, "  \"assumes_one_active_encoder_per_cb\": %s,\n",
        unowned > 0 ? "true" : "false");
  }
  fprintf (jf, "  \"kernels\": [\n");

  for (guint pi = 0; pi < pipes->len; pi++) {
    PipeRecord2 * pr = g_ptr_array_index (pipes, pi);
    if (pi > 0) fprintf (jf, ",\n");
    /* ensure pipeline_id is computed before writing */
    compute_pipeline_id (pr);
    fprintf (jf, "    {\n");
    if (pr->retired)
      fprintf (jf, "      \"retired\": true,\n");
    fprintf (jf, "      \"pipeline_id\": ");
    json_write_str (jf, pr->pipeline_id[0] ? pr->pipeline_id : "");
    fprintf (jf, ",\n");
    fprintf (jf, "      \"function\": ");
    json_write_str (jf, pr->function);
    fprintf (jf, ",\n");

    if (pr->src_sha256[0]) {
      fprintf (jf, "      \"source_sha256\": ");
      json_write_str (jf, pr->src_sha256);
      fprintf (jf, ",\n");
      fprintf (jf, "      \"source_file\": ");
      json_write_str (jf, pr->src_path);
      fprintf (jf, ",\n");
    } else {
      fprintf (jf, "      \"source_sha256\": null,\n");
      fprintf (jf, "      \"source_file\": null,\n");
    }
    /* metallib provenance (URL/data/file/default; null for source-compiled libraries) */
    if (pr->lib_sha256[0]) {
      fprintf (jf, "      \"library_sha256\": ");
      json_write_str (jf, pr->lib_sha256);
      fprintf (jf, ",\n");
      fprintf (jf, "      \"library_path\": ");
      json_write_str (jf, pr->lib_path[0] ? pr->lib_path : "");
      fprintf (jf, ",\n");
      fprintf (jf, "      \"library_origin\": \"metallib\",\n");
    } else if (pr->src_sha256[0]) {
      fprintf (jf, "      \"library_sha256\": null,\n");
      fprintf (jf, "      \"library_path\": null,\n");
      fprintf (jf, "      \"library_origin\": \"source\",\n");
    } else {
      /* Library was created by a constructor we do not hook; provenance unknown */
      fprintf (jf, "      \"library_sha256\": null,\n");
      fprintf (jf, "      \"library_path\": null,\n");
      fprintf (jf, "      \"library_origin\": \"unknown\",\n");
    }
    /* function_constants: array in canonical sort order (same order as pipeline_id hash) */
    if (pr->const_array != NULL && pr->const_array->len > 0) {
      GPtrArray * sorted_cv = g_ptr_array_new ();
      for (guint ci = 0; ci < pr->const_array->len; ci++)
        g_ptr_array_add (sorted_cv, g_ptr_array_index (pr->const_array, ci));
      g_ptr_array_sort (sorted_cv, constval2_cmp);
      fprintf (jf, "      \"function_constants\": [");
      gboolean first_cv = TRUE;
      for (guint ci = 0; ci < sorted_cv->len; ci++) {
        ConstVal2 * cv_entry = g_ptr_array_index (sorted_cv, ci);
        if (!first_cv) fprintf (jf, ",");
        first_cv = FALSE;
        if (cv_entry->by_name) {
          fprintf (jf, "{\"name\":");
          json_write_str (jf, cv_entry->name);
        } else {
          fprintf (jf, "{\"index\":%u", cv_entry->index);
        }
        fprintf (jf, ",\"type\":%u,\"hex\":\"", cv_entry->mtype);
        for (guint32 b = 0; b < cv_entry->len; b++)
          fprintf (jf, "%02x", cv_entry->data[b]);
        fprintf (jf, "\"}");
      }
      fprintf (jf, "],\n");
      g_ptr_array_free (sorted_cv, FALSE);
    } else {
      fprintf (jf, "      \"function_constants\": null,\n");
    }
    /* function_constants_hash kept separately for pipeline_id computation and debugging */
    if (pr->const_hash[0]) {
      fprintf (jf, "      \"function_constants_hash\": ");
      json_write_str (jf, pr->const_hash);
      fprintf (jf, ",\n");
    } else {
      fprintf (jf, "      \"function_constants_hash\": null,\n");
    }
    fprintf (jf, "      \"launches\": %llu,\n",
        (unsigned long long) pr->total_launches);

    /* shapes */
    fprintf (jf, "      \"shapes\": [");
    {
      gboolean first = TRUE;
      GHashTableIter it; gpointer k, v;
      g_hash_table_iter_init (&it, pr->shapes);
      while (g_hash_table_iter_next (&it, &k, &v)) {
        ShapeEntry2 * se = v;
        if (!first) fprintf (jf, ", ");
        first = FALSE;
        const char * kind_str = se->key.kind == 0 ? "threadgroups" :
                                se->key.kind == 1 ? "threads" : "indirect";
        fprintf (jf, "{\"kind\":\"%s\",", kind_str);
        if (se->key.kind == 2)   /* per-launch grids are in sequence[] */
          fprintf (jf, "\"grid\":null,");
        else
          fprintf (jf, "\"grid\":[%zu,%zu,%zu],",
              se->key.grid[0], se->key.grid[1], se->key.grid[2]);
        fprintf (jf, "\"group\":[%zu,%zu,%zu],"
            "\"count\":%llu}",
            se->key.tg[0],   se->key.tg[1],   se->key.tg[2],
            (unsigned long long) se->count);
      }
    }
    fprintf (jf, "],\n");

    /* buffers: emit only when last_kind[i] == SLOT_BUFFER (guards cross-dispatch ambiguity) */
    fprintf (jf, "      \"buffers\": [");
    {
      gboolean first = TRUE;
      for (int i = 0; i < 32; i++) {
        if (!pr->bufs[i].seen) continue;
        if (pr->last_kind[i] != SLOT_BUFFER) continue;
        if (!first) fprintf (jf, ", ");
        first = FALSE;
        fprintf (jf, "{\"index\":%d,\"buffer_length_min\":%llu,"
            "\"buffer_length_max\":%llu,\"offset_max\":%llu",
            i, (unsigned long long) pr->bufs[i].bmin,
            (unsigned long long) pr->bufs[i].bmax,
            (unsigned long long) pr->bufs[i].omax);
        if (pr->bufs[i].small_hex != NULL) {
          fprintf (jf, ",\"small_hex\":");
          json_write_str (jf, pr->bufs[i].small_hex);
        }
        fprintf (jf, "}");
      }
    }
    fprintf (jf, "],\n");

    /* constants: emit only when last_kind[i] == SLOT_BYTES */
    fprintf (jf, "      \"constants\": [");
    {
      gboolean first = TRUE;
      for (int i = 0; i < 32; i++) {
        if (!pr->consts[i].seen) continue;
        if (pr->last_kind[i] != SLOT_BYTES) continue;
        if (!first) fprintf (jf, ", ");
        first = FALSE;
        fprintf (jf, "{\"index\":%d,\"length\":%u,\"sample_hex\":\"", i, pr->consts[i].len);
        gsize slen = MIN ((gsize) pr->consts[i].len, (gsize) 16);
        for (gsize b = 0; b < slen; b++)
          fprintf (jf, "%02x", pr->consts[i].sample[b]);
        fprintf (jf, "\"");
        if (pr->consts[i].hex != NULL) {
          fprintf (jf, ",\"hex\":");
          json_write_str (jf, pr->consts[i].hex);
        }
        fprintf (jf, "}");
      }
    }
    fprintf (jf, "],\n");

    /* arguments (from MTLComputePipelineReflection, null if unavailable) */
    if (pr->args_valid) {
      static const char * const arg_type_str[] = {
          "buffer", "threadgroup", "texture", "sampler" };
      /* MTLArgumentAccess: 0=read_only 1=read_write 2=write_only (Metal SDK order) */
      static const char * const arg_access_str[] = {
          "read_only", "read_write", "write_only" };
      fprintf (jf, "      \"arguments\": [");
      {
        gboolean first = TRUE;
        for (int i = 0; i < 32; i++) {
          if (!pr->args[i].declared) continue;
          if (!first) fprintf (jf, ",");
          first = FALSE;
          guint8 t = pr->args[i].arg_type;
          guint8 a = pr->args[i].arg_access;
          const char * ts = t < 4 ? arg_type_str[t] : "unknown";
          const char * as = a < 3 ? arg_access_str[a] : "unknown";
          fprintf (jf, "{\"index\":%d,\"type\":\"%s\",\"access\":\"%s\","
              "\"size\":%u}", i, ts, as, pr->args[i].arg_size);
        }
      }
      fprintf (jf, "],\n");
    } else {
      fprintf (jf, "      \"arguments\": null,\n");
    }

    /* call_sites */
    fprintf (jf, "      \"call_sites\": [");
    {
      gboolean first = TRUE;
      GHashTableIter it; gpointer k, v;
      g_hash_table_iter_init (&it, pr->call_sites);
      while (g_hash_table_iter_next (&it, &k, &v)) {
        CSEntry2 * ce = v;
        metal2_symbolize_cs (ce);
        if (!first) fprintf (jf, ", ");
        first = FALSE;
        fprintf (jf, "{\"id\":\"%016llx\",\"frames\":[",
            (unsigned long long) ce->id);
        gboolean ff = TRUE;
        for (guint fi = 0; fi < ce->ra.len && fi < 8; fi++) {
          if (ce->frames[fi][0] == '\0') continue;
          if (!ff) fprintf (jf, ", ");
          ff = FALSE;
          json_write_str (jf, ce->frames[fi]);
        }
        fprintf (jf, "],\"count\":%llu}", (unsigned long long) ce->count);
      }
    }
    fprintf (jf, "]\n");
    fprintf (jf, "    }");
  }
  fprintf (jf, "\n  ],\n");

  /* command_buffers */
  fprintf (jf, "  \"command_buffers\": [\n");
  for (guint ci = 0; ci < g_cbrecs2->len; ci++) {
    CbRec2 * cr = g_ptr_array_index (g_cbrecs2, ci);
    if (ci > 0) fprintf (jf, ",\n");
    fprintf (jf, "    {\"seq\":%llu,\"gpu_start_s\":%.9f,"
        "\"gpu_end_s\":%.9f,\"launches\":%llu",
        (unsigned long long) cr->seq,
        cr->t0, cr->t1,
        (unsigned long long) cr->launches);
    if (cr->unowned > 0)
      fprintf (jf, ",\"launches_by_next_commit_rule\":%llu",
          (unsigned long long) cr->unowned);
    fprintf (jf, "}");
  }
  fprintf (jf, "\n  ]");

  /* sequence: entries of committed command buffers, in GPU submission order
   * (command buffer, then encode order); entries of command buffers that
   * were never committed are dropped and counted */
  GPtrArray * seq_out = g_ptr_array_new ();
  guint seq_dropped = 0;
  g_mutex_lock (&g_lock);
  if (g_v2_seq_entries != NULL)
    for (guint si = 0; si < g_v2_seq_entries->len; si++) {
      SeqEntry2 * sq = g_ptr_array_index (g_v2_seq_entries, si);
      if (sq->committed)
        g_ptr_array_add (seq_out, sq);
      else
        seq_dropped++;
    }
  g_mutex_unlock (&g_lock);
  g_ptr_array_sort (seq_out, seq_entry2_cmp);

  /* sequence metadata */
  if (g_v2_seq_rounds > 0) {
    fprintf (jf, ",\n  \"sequence_uncommitted_dropped\": %u", seq_dropped);
    gboolean seq_capped = (g_v2_seq_done >= g_v2_seq_rounds) &&
        ((guint) g_cbrecs2->len > g_v2_seq_done);
    fprintf (jf, ",\n  \"sequence_rounds_cap\": %u", g_v2_seq_rounds);
    fprintf (jf, ",\n  \"sequence_cbs_recorded\": %u", g_v2_seq_done);
    fprintf (jf, ",\n  \"sequence_capped\": %s", seq_capped ? "true" : "false");
  }

  /* sequence (graph mode) */
  if (seq_out->len > 0) {
    fprintf (jf, ",\n  \"sequence\": [\n");
    for (guint si = 0; si < seq_out->len; si++) {
      SeqEntry2 * sq = g_ptr_array_index (seq_out, si);
      if (si > 0) fprintf (jf, ",\n");
      if (sq->kind == 1) {
        /* blit copy entry */
        fprintf (jf, "    {\"cb\":%llu,\"kind\":\"copy\","
            "\"src\":\"0x%llx\",\"src_gpu\":\"0x%llx\",\"src_offset\":%llu,"
            "\"dst\":\"0x%llx\",\"dst_gpu\":\"0x%llx\",\"dst_offset\":%llu,"
            "\"size\":%llu}",
            (unsigned long long) sq->cb_seq,
            (unsigned long long)(uintptr_t) sq->blit_src,
            (unsigned long long) sq->blit_src_gpu,
            (unsigned long long) sq->blit_src_off,
            (unsigned long long)(uintptr_t) sq->blit_dst,
            (unsigned long long) sq->blit_dst_gpu,
            (unsigned long long) sq->blit_dst_off,
            (unsigned long long) sq->blit_size);
      } else if (sq->kind == 2) {
        /* executeCommandsInBuffer (ICB) */
        fprintf (jf, "    {\"cb\":%llu,\"kind\":\"exec_icb\"}",
            (unsigned long long) sq->cb_seq);
      } else {
        /* dispatch entry */
        {
          const char * dkind_str = sq->dispatch_kind == 0 ? "threadgroups" :
                                   sq->dispatch_kind == 1 ? "threads" : "indirect";
          fprintf (jf, "    {\"cb\":%llu,\"kind\":\"dispatch\",\"pipeline_id\":",
              (unsigned long long) sq->cb_seq);
          json_write_str (jf, sq->pipeline_id[0] ? sq->pipeline_id : "");
          fprintf (jf, ",\"pipeline\":");
          json_write_str (jf, sq->pipeline);
          fprintf (jf, ",\"dispatch_kind\":\"%s\"", dkind_str);
          if (sq->dispatch_kind != 2 || sq->ind_grid_known)
            fprintf (jf, ",\"grid\":[%u,%u,%u]",
                sq->grid[0], sq->grid[1], sq->grid[2]);
          else
            fprintf (jf, ",\"grid\":null");
          fprintf (jf, ",\"group\":[%u,%u,%u]",
              sq->group[0], sq->group[1], sq->group[2]);
          if (sq->dispatch_kind == 2) {
            static const char * const storage_str[] = { "shared", "managed",
                "private", "memoryless", "unknown" };
            fprintf (jf, ",\"indirect_buffer\":{\"id\":\"0x%llx\","
                "\"gpu_address\":\"0x%llx\",\"offset\":%llu",
                (unsigned long long) sq->ind_buf_id,
                (unsigned long long) sq->ind_gpu,
                (unsigned long long) sq->ind_off);
            if (sq->ind_storage != 255)
              fprintf (jf, ",\"storage\":\"%s\"", storage_str[MIN (sq->ind_storage, 4)]);
            fprintf (jf, "},\"grid_source\":\"%s\"",
                sq->ind_grid_known ? "indirect_buffer_after_completion" :
                "unavailable");
          }
          if (sq->has_call_site)
            fprintf (jf, ",\"call_site\":\"%016llx\"",
                (unsigned long long) sq->call_site);
          fprintf (jf, ",\"buffers\":[");
          {
            gboolean first = TRUE;
            for (int i = 0; i < 32; i++) {
              if (sq->bufs[i].len == 0 && sq->bufs[i].obj == NULL) continue;
              if (!first) fprintf (jf, ",");
              first = FALSE;
              fprintf (jf, "{\"index\":%d,\"id\":\"0x%llx\",\"gpu_address\":\"0x%llx\","
                  "\"offset\":%llu,\"buffer_length\":%llu,\"range_length\":null",
                  i, (unsigned long long)(uintptr_t) sq->bufs[i].obj,
                  (unsigned long long) sq->bufs[i].gpu_addr,
                  (unsigned long long) sq->bufs[i].offset,
                  (unsigned long long) sq->bufs[i].len);
              if (sq->bufs[i].small_hex != NULL) {
                fprintf (jf, ",\"small_hex\":");
                json_write_str (jf, sq->bufs[i].small_hex);
              }
              fprintf (jf, "}");
            }
          }
          fprintf (jf, "],\"constants\":[");
          {
            gboolean first = TRUE;
            for (int i = 0; i < 32; i++) {
              if (sq->consts[i].len == 0) continue;
              if (!first) fprintf (jf, ",");
              first = FALSE;
              fprintf (jf, "{\"index\":%d,\"length\":%llu",
                  i, (unsigned long long) sq->consts[i].len);
              if (sq->consts[i].hex != NULL) {
                fprintf (jf, ",\"hex\":");
                json_write_str (jf, sq->consts[i].hex);
              }
              fprintf (jf, "}");
            }
          }
          fprintf (jf, "]}");
        }
      }
    }
    fprintf (jf, "\n  ]");
  }

  fprintf (jf, "\n}\n");
  fclose (jf);
  g_ptr_array_free (seq_out, TRUE);

  fprintf (g_out, "metal2 JSON written: %s\n", g_v2_json_path);

  /* Print text summary to g_out */
  guint64 total_disp = 0, total_pipes = 0;
  guint src_captured = 0;
  for (guint pi = 0; pi < pipes->len; pi++) {
    PipeRecord2 * pr = g_ptr_array_index (pipes, pi);
    total_disp  += pr->total_launches;
    total_pipes++;
    if (pr->src_sha256[0]) src_captured++;
  }
  double gpu_sum = 0.0;
  for (guint ci = 0; ci < g_cbrecs2->len; ci++) {
    CbRec2 * cr = g_ptr_array_index (g_cbrecs2, ci);
    gpu_sum += cr->t1 - cr->t0;
  }
  fprintf (g_out, "\n# metal2 summary: distinct_kernels=%llu total_launches=%llu "
      "source_captured=%u command_buffers=%u gpu_time_sum_ms=%.2f\n",
      (unsigned long long) total_pipes, (unsigned long long) total_disp,
      src_captured, g_cbrecs2->len, gpu_sum * 1000.0);
  for (guint pi = 0; pi < pipes->len; pi++) {
    PipeRecord2 * pr = g_ptr_array_index (pipes, pi);
    fprintf (g_out, "kernel %s launches=%llu%s\n",
        pr->function, (unsigned long long) pr->total_launches,
        pr->src_sha256[0] ? " [src]" : "");
  }
  fflush (g_out);
  g_ptr_array_free (pipes, TRUE);
}

static void
metal_backtrace (GumInvocationContext * ic, GString * out)
{
  GumReturnAddressArray ra;
  gum_backtracer_generate (g_bt, ic->cpu_context, &ra);
  int shown = 0;
  for (guint i = 0; i < ra.len && shown < 8; i++)
  {
    Dl_info info;
    if (!dladdr (ra.items[i], &info))
      continue;
    const char * img = info.dli_fname ? strrchr (info.dli_fname, '/') : NULL;
    img = img ? img + 1 : "?";
    if (strstr (img, "AGX") != NULL || strcmp (img, "Metal") == 0)
      continue;
    char * d = demangle (info.dli_sname ? info.dli_sname : "?");
    if (strlen (d) > 90)
      d[90] = '\0';
    g_string_append_printf (out, "%s%s!%s", shown ? " < " : "", img, d);
    g_free (d);
    shown++;
  }
  if (g_pyo != NULL && g_py_tstate != NULL)
  {
    gpointer ts = g_py_tstate ();
    if (ts == NULL)
    {
      /* GIL released (detached thread state): walk interpreter threads
       * and match PyThread_get_thread_ident() == pthread_self(). */
      const guint8 * rt = (const guint8 *) g_pyo;
      gpointer interp = *(gpointer *) (rt +
          g_pyo->runtime_state.interpreters_head);
      gpointer t = interp ? *(gpointer *) ((guint8 *) interp +
          g_pyo->interpreter_state.threads_head) : NULL;
      while (t != NULL)
      {
        unsigned long tid = *(unsigned long *) ((guint8 *) t +
            g_pyo->thread_state.thread_id);
        if (tid == (unsigned long) pthread_self ())
        {
          ts = t;
          break;
        }
        t = *(gpointer *) ((guint8 *) t + g_pyo->thread_state.next);
      }
      g_string_append (out, ts ? " | gil=released" : " | gil=released,no-tstate");
    }
    gpointer frame = ts ? *(gpointer *) ((guint8 *) ts +
        g_pyo->thread_state.current_frame) : NULL;
    g_string_append (out, " | py:");
    int depth = 0;
    while (frame != NULL && depth < 6)
    {
      gpointer code = py_frame_code (frame);
      if (code != NULL)
      {
        char nm[96];
        py_read_str (*(gpointer *) ((guint8 *) code +
            g_pyo->code_object.qualname), nm, sizeof (nm));
        g_string_append_printf (out, " %s", nm);
        depth++;
      }
      frame = *(gpointer *) ((guint8 *) frame +
          g_pyo->interpreter_frame.previous);
    }
  }
}

static void
metal_on_enter (GumInvocationContext * ic, gpointer user_data)
{
  int kind = GPOINTER_TO_INT (user_data);
  gpointer self = gum_invocation_context_get_nth_argument (ic, 0);
  if (kind == H_SETPIPE)
  {
    gpointer p = gum_invocation_context_get_nth_argument (ic, 2);
    g_mutex_lock (&g_lock);
    g_hash_table_insert (g_enc_pipe, self, p);
    g_mutex_unlock (&g_lock);
    return;
  }
  if (kind == H_COMMIT)
  {
    g_commit_n++;
    return;
  }
  if (kind == H_SETBYTES)
  {
    const guint8 * bytes = gum_invocation_context_get_nth_argument (ic, 2);
    gsize len = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic,
        3));
    gsize idx = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic,
        4));
    if (idx >= 32)
      return;
    g_mutex_lock (&g_lock);
    BytesSlot * slots = g_hash_table_lookup (g_enc_bytes, self);
    if (slots == NULL)
    {
      slots = g_new0 (BytesSlot, 32);
      g_hash_table_insert (g_enc_bytes, self, slots);
    }
    slots[idx].len = len;
    memcpy (slots[idx].data, bytes, MIN (len, sizeof (slots[idx].data)));
    g_mutex_unlock (&g_lock);
    return;
  }
  if (kind == H_NEWPIPE_FN || kind == H_NEWPIPE_DESC ||
      kind == H_NEWPIPE_FN_OPT)
  {
    id arg = gum_invocation_context_get_nth_argument (ic, 2);
    id fn = kind == H_NEWPIPE_DESC ?
        ((id (*) (id, SEL)) objc_msgSend) (arg,
            sel_registerName ("computeFunction")) : arg;
    const char * nm = fn ? ns_utf8 (((id (*) (id, SEL)) objc_msgSend) (fn,
        sel_registerName ("name"))) : NULL;
    char ** slot = GUM_IC_GET_INVOCATION_DATA (ic, char *);
    *slot = g_strdup (nm ? nm : "?");
    return;
  }
  /* dispatch */
  gsize * grid = gum_invocation_context_get_nth_argument (ic, 2);
  gsize * tg = gum_invocation_context_get_nth_argument (ic,
      kind == H_DISPATCH_IND ? 4 : 3);
  g_mutex_lock (&g_lock);
  gpointer pipe = g_hash_table_lookup (g_enc_pipe, self);
  const char * name = pipe ? g_hash_table_lookup (g_pipe_names, pipe) : NULL;
  if (name == NULL)
    name = "<unknown pipeline>";
  guint64 * cnt = g_hash_table_lookup (g_kernel_counts, name);
  if (cnt == NULL)
  {
    cnt = g_new0 (guint64, 1);
    g_hash_table_insert (g_kernel_counts, g_strdup (name), cnt);
  }
  (*cnt)++;
  guint64 n = ++g_dispatch_n;
  /* MLX steel GEMM kernels take GEMMParams / GEMMSpiltKParams via setBytes;
   * both start with int M, N, K (mlx/backend/metal/kernels/steel/gemm/
   * params.h). Fused kernels put the batch count in grid.z. */
  char gemm[128] = "";
  BytesSlot * slots = g_hash_table_lookup (g_enc_bytes, self);
  gboolean fused = g_str_has_prefix (name, "steel_gemm_fused");
  gboolean splitk = g_str_has_prefix (name, "steel_gemm_splitk_") &&
      !g_str_has_prefix (name, "steel_gemm_splitk_accum");
  if (slots != NULL && (fused || splitk) && kind == H_DISPATCH_TG)
  {
    gsize want = fused ? 72 : 52;
    for (int i = 0; i < 32; i++)
    {
      if (slots[i].len != want)
        continue;
      const gint32 * p = (const gint32 *) slots[i].data;
      guint64 batch = fused ? grid[2] : 1;
      guint64 fl = 2ULL * p[0] * p[1] * p[2] * batch;
      g_gemm_flops_total += fl;
      g_snprintf (gemm, sizeof (gemm), " gemm M=%d N=%d K=%d batch=%llu "
          "flops=%llu", p[0], p[1], p[2], (unsigned long long) batch,
          (unsigned long long) fl);
      break;
    }
  }
  g_mutex_unlock (&g_lock);
  GString * bt = g_string_new (NULL);
  metal_backtrace (ic, bt);
  if (kind == H_DISPATCH_IND)
    fprintf (g_out, "dispatch#%llu kernel=%s indirect tg=(%zu,%zu,%zu) bt: %s\n",
        (unsigned long long) n, name, tg[0], tg[1], tg[2], bt->str);
  else
    fprintf (g_out, "dispatch#%llu %s kernel=%s %s=(%zu,%zu,%zu) "
        "threadsPerThreadgroup=(%zu,%zu,%zu) total_threads=%zu%s bt: %s\n",
        (unsigned long long) n,
        kind == H_DISPATCH_TG ? "dispatchThreadgroups" : "dispatchThreads",
        name, kind == H_DISPATCH_TG ? "threadgroups" : "threads",
        grid[0], grid[1], grid[2], tg[0], tg[1], tg[2],
        kind == H_DISPATCH_TG ? grid[0] * grid[1] * grid[2] * tg[0] * tg[1] *
        tg[2] : grid[0] * grid[1] * grid[2], gemm, bt->str);
  g_string_free (bt, TRUE);
}

static void
metal_on_leave (GumInvocationContext * ic, gpointer user_data)
{
  int kind = GPOINTER_TO_INT (user_data);
  if (kind != H_NEWPIPE_FN && kind != H_NEWPIPE_DESC &&
      kind != H_NEWPIPE_FN_OPT)
    return;
  char ** slot = GUM_IC_GET_INVOCATION_DATA (ic, char *);
  gpointer ret = gum_invocation_context_get_return_value (ic);
  if (ret != NULL)
  {
    g_mutex_lock (&g_lock);
    g_hash_table_insert (g_pipe_names, ret, *slot);
    g_mutex_unlock (&g_lock);
    fprintf (g_out, "pipeline %p function=%s\n", ret, *slot);
  }
  else
  {
    g_free (*slot);
  }
}

static GumInvocationListener * g_metal_listeners[16];

static GumInvocationListener *
metal_listener_for (int kind)
{
  if (g_metal_listeners[kind] == NULL)
    g_metal_listeners[kind] = gum_make_call_listener (metal_on_enter,
        metal_on_leave, GINT_TO_POINTER (kind), NULL);
  return g_metal_listeners[kind];
}

static int
hook_protocol (const char * proto_name, const HookSpec * specs, int nspecs)
{
  Protocol * proto = objc_getProtocol (proto_name);
  if (proto == NULL)
    return 0;
  unsigned int ncls = 0;
  Class * classes = objc_copyClassList (&ncls);
  int hooked = 0;
  for (unsigned int i = 0; i < ncls; i++)
  {
    Class c = classes[i];
    gboolean conforms = FALSE;
    for (Class k = c; k != NULL; k = class_getSuperclass (k))
      if (class_conformsToProtocol (k, proto))
        conforms = TRUE;
    if (!conforms)
      continue;
    for (int s = 0; s < nspecs; s++)
    {
      Method m = class_getInstanceMethod (c, sel_registerName (specs[s].sel));
      if (m == NULL)
        continue;
      IMP imp = method_getImplementation (m);
      if (g_hash_table_contains (g_hooked_imps, imp))
        continue;
      g_hash_table_add (g_hooked_imps, imp);
      GumAttachReturn r = gum_interceptor_attach (g_interceptor, (gpointer) imp,
          metal_listener_for (specs[s].kind), NULL);
      fprintf (g_out, "hook %s -[%s %s] imp=%p -> %s\n", proto_name,
          class_getName (c), specs[s].sel, imp,
          r == GUM_ATTACH_OK ? "ok" : "FAILED");
      if (r == GUM_ATTACH_OK)
        hooked++;
    }
  }
  free (classes);
  return hooked;
}

static void
metal_install_hooks (void)
{
  if (g_metal_hooked)
    return;
  g_metal_hooked = TRUE;
  static const HookSpec enc[] = {
    { H_DISPATCH_TG, "dispatchThreadgroups:threadsPerThreadgroup:" },
    { H_DISPATCH_T, "dispatchThreads:threadsPerThreadgroup:" },
    { H_DISPATCH_IND,
      "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:"
      "threadsPerThreadgroup:" },
    { H_SETPIPE, "setComputePipelineState:" },
    { H_SETBYTES, "setBytes:length:atIndex:" },
  };
  static const HookSpec dev[] = {
    { H_NEWPIPE_FN, "newComputePipelineStateWithFunction:error:" },
    { H_NEWPIPE_FN_OPT,
      "newComputePipelineStateWithFunction:options:reflection:error:" },
    { H_NEWPIPE_DESC,
      "newComputePipelineStateWithDescriptor:options:reflection:error:" },
  };
  static const HookSpec cb[] = { { H_COMMIT, "commit" } };
  gum_interceptor_begin_transaction (g_interceptor);
  int n = hook_protocol ("MTLComputeCommandEncoder", enc, 5);
  n += hook_protocol ("MTLDevice", dev, 3);
  n += hook_protocol ("MTLCommandBuffer", cb, 1);
  gum_interceptor_end_transaction (g_interceptor);
  fprintf (g_out, "metal hooks installed: %d\n", n);
  fflush (g_out);
}

static void
on_device_created (GumInvocationContext * ic, gpointer user_data)
{
  metal_install_hooks ();
}

static void
metal_dump (void)
{
  fprintf (g_out, "\n# metal summary: dispatches=%llu command_buffer_commits="
      "%llu distinct_kernels=%u steel_gemm_flops_from_params=%llu\n",
      (unsigned long long) g_dispatch_n, (unsigned long long) g_commit_n,
      g_hash_table_size (g_kernel_counts),
      (unsigned long long) g_gemm_flops_total);
  GHashTableIter it;
  gpointer k, v;
  g_hash_table_iter_init (&it, g_kernel_counts);
  while (g_hash_table_iter_next (&it, &k, &v))
    fprintf (g_out, "kernel %s dispatches=%llu\n", (char *) k,
        (unsigned long long) *(guint64 *) v);
  fflush (g_out);
}

static void
metal_init (void)
{
  g_pipe_names = g_hash_table_new (NULL, NULL);
  g_enc_pipe = g_hash_table_new (NULL, NULL);
  g_kernel_counts = g_hash_table_new (g_str_hash, g_str_equal);
  g_hooked_imps = g_hash_table_new (NULL, NULL);
  g_enc_bytes = g_hash_table_new (NULL, NULL);
  g_bt = gum_backtracer_make_accurate ();
  if (g_bt == NULL)
    g_bt = gum_backtracer_make_fuzzy ();
  /* Metal may not be loaded yet (MLX loads it with libmlx); hook device
   * creation in the Metal framework once present, else hook dlopen paths. */
  GumModule * metal = gum_process_find_module_by_name ("Metal");
  if (metal == NULL)
    metal = gum_module_load (
        "/System/Library/Frameworks/Metal.framework/Metal", NULL);
  if (metal != NULL)
  {
    GumInvocationListener * l = gum_make_call_listener (NULL,
        on_device_created, NULL, NULL);
    const char * fns[] = { "MTLCreateSystemDefaultDevice", "MTLCopyAllDevices",
        NULL };
    for (const char ** f = fns; *f != NULL; f++)
    {
      GumAddress a = gum_module_find_export_by_name (metal, *f);
      if (a != 0)
      {
        GumAttachReturn r = gum_interceptor_attach (g_interceptor,
            GSIZE_TO_POINTER (a), l, NULL);
        fprintf (g_out, "hook %s at %p -> %s\n", *f, GSIZE_TO_POINTER (a),
            r == GUM_ATTACH_OK ? "ok" : "FAILED");
      }
    }
    g_object_unref (metal);
  }
}

/* ------------------------------------------------------------------ */
/* Interceptor-only call counting                                      */
/* ------------------------------------------------------------------ */
static GPtrArray * g_icount_names;
static guint64 g_icounts[64];
static guint64 g_gemm_flops[64];

static void
count_on_enter (GumInvocationContext * ic, gpointer user_data)
{
  int i = GPOINTER_TO_INT (user_data);
  __atomic_fetch_add (&g_icounts[i], 1, __ATOMIC_RELAXED);
  const char * nm = g_ptr_array_index (g_icount_names, i);
  if (strncmp (nm, "cblas_sgemm", 11) == 0 || strncmp (nm, "cblas_dgemm", 11) == 0)
  {
    /* cblas_?gemm (order, transA, transB, M, N, K, ...): 2*M*N*K FLOPs */
    guint64 m = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic,
        3)) & 0xffffffff;
    guint64 n = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic,
        4)) & 0xffffffff;
    guint64 k = GPOINTER_TO_SIZE (gum_invocation_context_get_nth_argument (ic,
        5)) & 0xffffffff;
    fprintf (g_out, "%s M=%llu N=%llu K=%llu -> 2*M*N*K=%llu FLOPs\n", nm,
        (unsigned long long) m, (unsigned long long) n,
        (unsigned long long) k, (unsigned long long) (2 * m * n * k));
    __atomic_fetch_add (&g_gemm_flops[i], 2 * m * n * k, __ATOMIC_RELAXED);
  }
}

typedef void (* RangeFunc) (const char * name, GumAddress start,
    GumAddress end, gpointer user_data);
static void for_main_symbols (const char * list, RangeFunc fn,
    gpointer user_data);
static void first_range (const char * name, GumAddress start, GumAddress end,
    gpointer user_data);

static void
intercept_init (void)
{
  const char * fl = getenv ("FPROF_FUNCS");
  if (fl == NULL)
    return;
  char ** names = g_strsplit (fl, ",", -1);
  GumModule * mm = gum_process_get_main_module ();
  g_icount_names = g_ptr_array_new ();
  gum_interceptor_begin_transaction (g_interceptor);
  for (int i = 0; names[i] != NULL && i < 64; i++)
    g_ptr_array_add (g_icount_names, g_strdup (names[i]));
  for (int i = 0; names[i] != NULL && i < 64; i++)
  {
    GumAddress a = gum_module_find_symbol_by_name (mm, names[i]);
    if (a == 0)
      a = gum_module_find_global_export_by_name (names[i]);
    if (a == 0)
      for_main_symbols (names[i], first_range, &a);
    GumInvocationListener * l = gum_make_call_listener (count_on_enter, NULL,
        GINT_TO_POINTER (i), NULL);
    GumAttachReturn r = a ? gum_interceptor_attach (g_interceptor,
        GSIZE_TO_POINTER (a), l, NULL) : -1;
    fprintf (g_out, "attach %s at 0x%llx -> %s\n", names[i],
        (unsigned long long) a, r == GUM_ATTACH_OK ? "ok" : "FAILED");
  }
  gum_interceptor_end_transaction (g_interceptor);
  /* main module is (transfer none) */
  g_strfreev (names);
}

static void
intercept_dump (void)
{
  if (g_icount_names == NULL)
    return;
  fprintf (g_out, "# interceptor call counts\n");
  for (guint i = 0; i < g_icount_names->len; i++)
    fprintf (g_out, "%s calls=%llu%s\n",
        (char *) g_ptr_array_index (g_icount_names, i),
        (unsigned long long) g_icounts[i],
        g_gemm_flops[i] ? g_strdup_printf (" api_flops=%llu",
            (unsigned long long) g_gemm_flops[i]) : "");
  fflush (g_out);
}

/* ------------------------------------------------------------------ */
/* Main-module symbol ranges (for exclusion and static disassembly)    */
/* ------------------------------------------------------------------ */
static void
for_main_symbols (const char * list, RangeFunc fn, gpointer user_data)
{
  GumModule * mm = gum_process_get_main_module ();
  GArray * syms = g_array_new (FALSE, FALSE, sizeof (Sym));
  gum_module_enumerate_symbols (mm, collect_sym, syms);
  g_array_sort (syms, sym_cmp);
  const GumMemoryRange * r = gum_module_get_range (mm);
  char ** names = g_strsplit (list, ",", -1);
  for (guint i = 0; i < syms->len; i++)
  {
    Sym * sy = &g_array_index (syms, Sym, i);
    char * dn = demangle (sy->name);
    for (char ** n = names; *n != NULL; n++)
    {
      if (**n != '\0' && strstr (dn, *n) != NULL)
      {
        GumAddress end = i + 1 < syms->len ?
            g_array_index (syms, Sym, i + 1).addr :
            r->base_address + r->size;
        fn (dn, sy->addr, end, user_data);
        break;
      }
    }
    g_free (dn);
  }
  g_strfreev (names);
  g_array_free (syms, TRUE);
  /* main module is (transfer none) */
}

static void
first_range (const char * name, GumAddress start, GumAddress end,
    gpointer user_data)
{
  GumAddress * out = user_data;
  if (*out == 0)
    *out = start;
}

typedef struct { GumAddress a; gsize n; } SecRange;

static gboolean
find_text (const GumSectionDetails * d, gpointer user_data)
{
  SecRange * r = user_data;
  if (strstr (d->id, "__text") != NULL || strcmp (d->name, "__text") == 0)
  {
    r->a = d->address;
    r->n = d->size;
    return FALSE;
  }
  return TRUE;
}

/* Decodes every word of a module's __text with Capstone and reports the
 * mnemonic census and the words Capstone cannot decode. */
static void
census_module (const char * modname, const char * dump_path)
{
  GumModule * m = gum_process_find_module_by_name (modname);
  if (m == NULL)
  {
    fprintf (g_out, "census: module %s not loaded\n", modname);
    return;
  }
  SecRange r = { 0, 0 };
  gum_module_enumerate_sections (m, find_text, &r);
  csh cs;
  cs_open (CS_ARCH_ARM64, CS_MODE_ARM, &cs);
  /* FPROF_CLASSIFY_DUMP=<file>: append classify()'s result for every
   * distinct decoded word, as a regression corpus for classifier changes */
  const char * cdump = getenv ("FPROF_CLASSIFY_DUMP");
  FILE * cf = cdump != NULL ? fopen (cdump, "a") : NULL;
  GHashTable * seen = cf != NULL ? g_hash_table_new (NULL, NULL) : NULL;
  if (cf != NULL)
    cs_option (cs, CS_OPT_DETAIL, CS_OPT_ON);
  GHashTable * hist = g_hash_table_new_full (g_str_hash, g_str_equal, g_free,
      g_free);
  GHashTable * bad = g_hash_table_new (NULL, NULL);
  guint64 ok = 0, undec = 0;
  cs_insn * insn = cs_malloc (cs);
  for (gsize off = 0; off + 4 <= r.n; off += 4)
  {
    const uint8_t * code = GSIZE_TO_POINTER (r.a + off);
    size_t sz = 4;
    uint64_t addr = r.a + off;
    if (cs_disasm_iter (cs, &code, &sz, &addr, insn))
    {
      ok++;
      guint64 * c = g_hash_table_lookup (hist, insn->mnemonic);
      if (c == NULL)
      {
        c = g_new0 (guint64, 1);
        g_hash_table_insert (hist, g_strdup (insn->mnemonic), c);
      }
      (*c)++;
      guint32 w = *(guint32 *) GSIZE_TO_POINTER (r.a + off);
      if (cf != NULL && !g_hash_table_contains (seen, GUINT_TO_POINTER (w)))
      {
        g_hash_table_add (seen, GUINT_TO_POINTER (w));
        Block one;
        guint16 mnb[1];
        memset (&one, 0, sizeof (one));
        one.mn = mnb;
        classify (insn, &one);
        int cl = 0;
        for (int k = 0; k < C_N; k++)
          if (one.n_cls[k])
            cl = k;
        fprintf (cf, "%08x %s %s dp=%u sp=%u hp=%u ld=%u st=%u fp=%u sve=%u "
            "fmopa=%u\n", w, insn->mnemonic, cls_names[cl], one.flops_dp,
            one.flops_sp, one.flops_hp, one.ld, one.st, one.n_fp_arith,
            one.n_smeop, one.n_fmopa);
      }
    }
    else
    {
      undec++;
      guint32 w = *(guint32 *) GSIZE_TO_POINTER (r.a + off);
      g_hash_table_add (bad, GUINT_TO_POINTER (w));
    }
  }
  cs_free (insn, 1);
  cs_close (&cs);
  fprintf (g_out, "census %s __text=0x%llx size=%zu decoded=%llu "
      "undecodable_words=%llu distinct_undecodable=%u\n", modname,
      (unsigned long long) r.a, r.n, (unsigned long long) ok,
      (unsigned long long) undec, g_hash_table_size (bad));
  const char * sme[] = { "smstart", "smstop", "fmopa", "fmops", "bfmopa",
      "smopa", "umopa", "zero", "ld1w", "st1w", "ld1d", "st1d", "ldr", "mova",
      "fmla", "fmul", "fadd", "rdsvl", "addsvl", "ptrue", "whilelo", "psel",
      "luti4", "movt", NULL };
  for (const char ** k = sme; *k != NULL; k++)
  {
    guint64 * c = g_hash_table_lookup (hist, *k);
    fprintf (g_out, "  %s=%llu", *k, (unsigned long long) (c ? *c : 0));
  }
  fprintf (g_out, "\n");
  FILE * f = dump_path ? fopen (dump_path, "w") : NULL;
  if (f != NULL)
  {
    GHashTableIter it;
    gpointer k;
    g_hash_table_iter_init (&it, bad);
    while (g_hash_table_iter_next (&it, &k, NULL))
    {
      guint32 w = GPOINTER_TO_UINT (k);
      fprintf (f, "0x%02x 0x%02x 0x%02x 0x%02x\n", w & 0xff, (w >> 8) & 0xff,
          (w >> 16) & 0xff, w >> 24);
    }
    fclose (f);
  }
  g_hash_table_unref (hist);
  g_hash_table_unref (bad);
  if (cf != NULL)
  {
    fclose (cf);
    g_hash_table_unref (seen);
  }
  g_object_unref (m);
}

static void
exclude_range (const char * name, GumAddress start, GumAddress end,
    gpointer user_data)
{
  GumMemoryRange range = { start, end - start };
  gum_stalker_exclude (g_stalker, &range);
  fprintf (g_out, "exclude %s [0x%llx, 0x%llx)\n", name,
      (unsigned long long) start, (unsigned long long) end);
}

static void
disasm_range (const char * name, GumAddress start, GumAddress end,
    gpointer user_data)
{
  csh cs;
  cs_insn * insn;
  if (cs_open (CS_ARCH_ARM64, CS_MODE_ARM, &cs) != CS_ERR_OK)
    return;
  cs_option (cs, CS_OPT_DETAIL, CS_OPT_ON);
  size_t n = cs_disasm (cs, GSIZE_TO_POINTER (start), end - start, start, 0,
      &insn);
  fprintf (g_out, "\n# static decode of %s: %zu bytes, %zu instructions "
      "decoded\n", name, (size_t) (end - start), n);
  guint16 mn_buf[1];
  for (size_t i = 0; i < n; i++)
  {
    Block one;
    memset (&one, 0, sizeof (one));
    one.mn = mn_buf;
    classify (&insn[i], &one);
    int c = 0;
    for (int k = 0; k < C_N; k++)
      if (one.n_cls[k])
        c = k;
    fprintf (g_out, "0x%llx  %-10s %-40s class=%s flops_dp=%u flops_sp=%u "
        "flops_hp=%u ld=%u st=%u%s\n", (unsigned long long) insn[i].address,
        insn[i].mnemonic, insn[i].op_str, cls_names[c], one.flops_dp,
        one.flops_sp, one.flops_hp, one.ld, one.st,
        one.n_smeop ? " [sve/sme]" : "");
    if (getenv ("FPROF_DISASM_DETAIL") != NULL)
    {
      /* Capstone's structured operands, for checking classify against them */
      const cs_arm64 * d = &insn[i].detail->arm64;
      fprintf (g_out, "    detail id=%u ops=%u writeback=%d post_index=%d\n",
          insn[i].id, d->op_count, d->writeback, d->post_index);
      for (int k = 0; k < d->op_count; k++)
      {
        const cs_arm64_op * op = &d->operands[k];
        fprintf (g_out, "      op%d type=%d vas=%d vidx=%d access=%u", k, op->type,
            op->vas, op->vector_index, op->access);
        if (op->type == ARM64_OP_REG)
          fprintf (g_out, " reg=%s(%d)", cs_reg_name (cs, op->reg), op->reg);
        else if (op->type == ARM64_OP_MEM)
          fprintf (g_out, " mem base=%s index=%s disp=%d",
              op->mem.base ? cs_reg_name (cs, op->mem.base) : "-",
              op->mem.index ? cs_reg_name (cs, op->mem.index) : "-", op->mem.disp);
        else if (op->type == ARM64_OP_SME_INDEX)
          fprintf (g_out, " sme reg=%s base=%s disp=%d",
              op->sme_index.reg ? cs_reg_name (cs, op->sme_index.reg) : "-",
              op->sme_index.base ? cs_reg_name (cs, op->sme_index.base) : "-",
              op->sme_index.disp);
        else if (op->type == ARM64_OP_IMM || op->type == ARM64_OP_CIMM)
          fprintf (g_out, " imm=%lld", (long long) op->imm);
        else if (op->type == ARM64_OP_SYS)
          fprintf (g_out, " sys=%d", (int) op->sys);
        fprintf (g_out, "\n");
      }
    }
  }
  if (n * 4 < end - start)
    fprintf (g_out, "# decode stopped at 0x%llx (undecodable or padding)\n",
        (unsigned long long) (start + n * 4));
  cs_free (insn, n);
  cs_close (&cs);
}

/* ------------------------------------------------------------------ */
/* Thread following and main() replacement                             */
/* ------------------------------------------------------------------ */
typedef struct { void * (* fn) (void *); void * arg; } ThreadStart;
static int (* orig_pthread_create) (pthread_t *, const pthread_attr_t *,
    void * (*) (void *), void *);
static gboolean g_following = FALSE;

static void *
thread_tramp (void * p)
{
  ThreadStart s = *(ThreadStart *) p;
  free (p);
  __atomic_fetch_add (&g_threads_followed, 1, __ATOMIC_RELAXED);
  gum_stalker_follow_me (g_stalker, g_transformer, NULL);
  void * r = s.fn (s.arg);
  gum_stalker_unfollow_me (g_stalker);
  if (g_cp_on)
    cp_thread_done ();
  return r;
}

static int
my_pthread_create (pthread_t * t, const pthread_attr_t * attr,
    void * (* fn) (void *), void * arg)
{
  if (!g_following || !g_follow_threads)
    return orig_pthread_create (t, attr, fn, arg);
  ThreadStart * s = malloc (sizeof (ThreadStart));
  s->fn = fn;
  s->arg = arg;
  return orig_pthread_create (t, attr, thread_tramp, s);
}

static int (* orig_main) (int, char **, char **, char **);

static void
dump_all (void)
{
  if (g_dumped)
    return;
  g_dumped = TRUE;
  if (strcmp (g_mode, "stalker") == 0)
  {
    if (g_cp_on)
      cp_freeze ();
    dump_stalker_report ();
    if (g_cp_on)
      cp_write (g_cp_path);
  }
  else if (strcmp (g_mode, "intercept") == 0)
    intercept_dump ();
  else if (strcmp (g_mode, "metal") == 0)
    metal_dump ();
  else if (strcmp (g_mode, "metal2") == 0)
    metal2_dump ();
  else
    fprintf (g_out, "# mode=%s, nothing to report\n", g_mode);
  if (g_out != stderr)
    fclose (g_out);
}

static void
on_exit_handler (void)
{
  if (g_following && gum_stalker_is_following_me (g_stalker))
  {
    gum_stalker_unfollow_me (g_stalker);
    g_following = FALSE;
    g_t1 = mach_absolute_time ();
  }
  dump_all ();
}

static int
my_main (int argc, char ** argv, char ** envp, char ** apple)
{
  int r;
  if (strcmp (g_mode, "stalker") == 0)
  {
    g_t0 = mach_absolute_time ();
    g_following = TRUE;
    gum_stalker_follow_me (g_stalker, g_transformer, NULL);
    r = orig_main (argc, argv, envp, apple);
    gum_stalker_unfollow_me (g_stalker);
    g_following = FALSE;
    g_t1 = mach_absolute_time ();
  }
  else
  {
    r = orig_main (argc, argv, envp, apple);
  }
  dump_all ();
  return r;
}

#include <signal.h>
#include <sys/ucontext.h>
#include <unistd.h>

static void
on_fault (int sig, siginfo_t * si, void * uc_)
{
  ucontext_t * uc = uc_;
  guint64 svcr;
  /* mrs SVCR; if the handler runs in streaming mode, leave it (smstop) so
   * that the NEON code in dladdr/printf below does not fault again. */
  __asm__ volatile ("mrs %0, S3_3_C4_C2_2" : "=r" (svcr));
  if (svcr & 3)
    __asm__ volatile (".inst 0xd503467f" ::: "memory");
  guint64 pc = uc->uc_mcontext->__ss.__pc;
  guint32 word = *(guint32 *) pc;
  char buf[512];
  Dl_info info;
  const char * where = "?";
  const char * sym = "?";
  if (dladdr ((void *) pc, &info))
  {
    where = info.dli_fname ? info.dli_fname : "?";
    sym = info.dli_sname ? info.dli_sname : "?";
  }
  csh cs;
  cs_insn * insn;
  char dis[128] = "<undecodable>";
  if (cs_open (CS_ARCH_ARM64, CS_MODE_ARM, &cs) == CS_ERR_OK)
  {
    if (cs_disasm (cs, (const uint8_t *) &word, 4, pc, 1, &insn) == 1)
    {
      g_snprintf (dis, sizeof (dis), "%s %s", insn->mnemonic, insn->op_str);
      cs_free (insn, 1);
    }
    cs_close (&cs);
  }
  Dl_info linfo;
  const char * lsym = "?";
  if (dladdr ((void *) uc->uc_mcontext->__ss.__lr, &linfo) &&
      linfo.dli_sname != NULL)
    lsym = linfo.dli_sname;
  int n = snprintf (buf, sizeof (buf), "FAULT lr_sym=%s sig=%d pc=0x%llx word=0x%08x "
      "insn='%s' image=%s sym=%s lr=0x%llx svcr_in_handler=0x%llx\n", lsym, sig,
      (unsigned long long) pc, word, dis, where, sym,
      (unsigned long long) uc->uc_mcontext->__ss.__lr,
      (unsigned long long) svcr);
  write (2, buf, n);
  if (g_out != stderr)
  {
    fputs (buf, g_out);
    fflush (g_out);
  }
  GumAddress addrs[2] = { g_compiling, g_last_compiled };
  const char * what[2] = { "block_being_compiled", "last_block_compiled" };
  for (int i = 0; i < 2; i++)
  {
    if (addrs[i] == 0)
      continue;
    Dl_info bi;
    if (dladdr (GSIZE_TO_POINTER (addrs[i]), &bi))
      n = snprintf (buf, sizeof (buf), "FAULT %s=0x%llx in %s!%s+0x%llx\n",
          what[i], (unsigned long long) addrs[i],
          bi.dli_fname ? strrchr (bi.dli_fname, '/') + 1 : "?",
          bi.dli_sname ? bi.dli_sname : "?",
          (unsigned long long) (addrs[i] - (GumAddress) bi.dli_saddr));
    else
      n = snprintf (buf, sizeof (buf), "FAULT %s=0x%llx\n", what[i],
          (unsigned long long) addrs[i]);
    write (2, buf, n);
    if (g_out != stderr)
      fputs (buf, g_out);
  }
  if (g_out != stderr)
    fflush (g_out);
  signal (sig, SIG_DFL);
  _exit (128 + sig);
}

__attribute__ ((constructor)) static void
fprof_init (void)
{
  const char * mode = getenv ("FPROF_MODE");
  if (mode != NULL)
    g_mode = mode;
  const char * outp = getenv ("FPROF_OUT");
  g_out = outp != NULL ? fopen (outp, "w") : stderr;
  if (g_out == NULL)
    g_out = stderr;
  setvbuf (g_out, NULL, _IOLBF, 0);
  unsetenv ("DYLD_INSERT_LIBRARIES");  /* do not inject into children */

  gum_init_embedded ();
  g_interceptor = gum_interceptor_obtain ();
  g_blocks = g_ptr_array_new ();
  g_mn_ids = g_hash_table_new (g_str_hash, g_str_equal);
  g_mn_names = g_ptr_array_new ();
  g_blr = g_hash_table_new (NULL, NULL);
  g_br = g_hash_table_new (br_hash, br_equal);
  pthread_key_create (&g_prev_tls, NULL);
  g_mods = g_ptr_array_new ();

  {
    /* dc zva block size: DCZID_EL0.BS (bits 3:0) is log2 of the block in
     * 4-byte words; DZP (bit 4) set means dc zva is prohibited */
    guint64 dczid;
    __asm__ volatile ("mrs %0, dczid_el0" : "=r" (dczid));
    g_dczva_bytes = (dczid & 16) ? 0 : 4u << (dczid & 15);
  }
  size_t sz = sizeof (g_svl_bytes);
  guint svl = 0;
  if (sysctlbyname ("hw.optional.arm.sme_max_svl_b", &svl, &sz, NULL, 0) == 0
      && svl != 0)
    g_svl_bytes = svl;

  const char * pyenv = getenv ("FPROF_PY");
  g_py = pyenv != NULL && pyenv[0] == '1';
  const char * thr = getenv ("FPROF_THREADS");
  if (thr != NULL && thr[0] == '0')
    g_follow_threads = FALSE;
  g_cp_path = getenv ("FPROF_CALLPATHS");
  if (g_cp_path != NULL && g_cp_path[0] != '\0' &&
      strcmp (g_mode, "stalker") == 0)
  {
    const char * lim = getenv ("FPROF_CALL_EVENTS");
    if (lim != NULL && lim[0] != '\0')
      g_cp_limit = g_ascii_strtoull (lim, NULL, 10);
    g_cp_threads = g_ptr_array_new ();
    g_cp_faddr = g_array_new (FALSE, FALSE, sizeof (GumAddress));
    g_rt_images = g_ptr_array_new ();
    struct task_dyld_info dyld_info;
    mach_msg_type_number_t count = TASK_DYLD_INFO_COUNT;
    if (task_info (mach_task_self (), TASK_DYLD_INFO,
        (task_info_t) &dyld_info, &count) == KERN_SUCCESS)
      g_rt_infos = GSIZE_TO_POINTER (dyld_info.all_image_info_addr);
    pthread_key_create (&g_cp_tls, NULL);
    g_cp_on = TRUE;
  }

  GumModule * mm = gum_process_get_main_module ();
  GumAddress main_addr = gum_module_find_export_by_name (mm, "main");
  if (main_addr == 0)
    main_addr = gum_module_find_symbol_by_name (mm, "main");
  fprintf (g_out, "# fprof mode=%s main=%s!main@0x%llx svl_bytes=%u\n", g_mode,
      gum_module_get_name (mm), (unsigned long long) main_addr, g_svl_bytes);
  g_main_addr = main_addr;
  if (g_cp_on)
    fprintf (g_out, "# callpaths: FPROF_CALLPATHS=%s event_limit=%llu per thread\n",
        g_cp_path, (unsigned long long) g_cp_limit);
  /* main module is (transfer none) */

  if (g_py)
    fprintf (g_out, "# python debug offsets: %s\n",
        py_init () ? "found _PyRuntime (xdebugpy)" : "NOT FOUND");

  if (strcmp (g_mode, "stalker") == 0)
  {
    g_stalker = gum_stalker_new ();
    const char * tr = getenv ("FPROF_TRANSFORM");
    if (tr != NULL && tr[0] == '0')
      g_transformer = gum_stalker_transformer_make_default ();
    else
      g_transformer = gum_stalker_transformer_make_from_callback (transform,
          NULL, NULL);
    const char * exm = getenv ("FPROF_EXCLUDE_MODULES");
    if (exm != NULL)
    {
      dlopen ("/System/Library/Frameworks/Accelerate.framework/Accelerate",
          RTLD_NOW);
      char ** mods = g_strsplit (exm, ",", -1);
      for (char ** mn = mods; *mn != NULL; mn++)
      {
        GumModule * em = gum_process_find_module_by_name (*mn);
        if (em == NULL)
          continue;
        const GumMemoryRange * rr = gum_module_get_range (em);
        gum_stalker_exclude (g_stalker, rr);
        fprintf (g_out, "exclude module %s [0x%llx, +0x%zx)\n", *mn,
            (unsigned long long) rr->base_address, rr->size);
        g_object_unref (em);
      }
      g_strfreev (mods);
    }
    const char * ex = getenv ("FPROF_EXCLUDE");
    if (ex != NULL)
      for_main_symbols (ex, exclude_range, NULL);
    GumAddress pc = gum_module_find_global_export_by_name ("pthread_create");
    gum_interceptor_replace (g_interceptor, GSIZE_TO_POINTER (pc),
        my_pthread_create, (gpointer *) &orig_pthread_create, NULL);
  }
  else if (strcmp (g_mode, "intercept") == 0)
  {
    intercept_init ();
  }
  else if (strcmp (g_mode, "metal") == 0)
  {
    metal_init ();
  }
  else if (strcmp (g_mode, "metal2") == 0)
  {
    metal2_init ();
  }
  else if (strcmp (g_mode, "disasm") == 0)
  {
    const char * fl = getenv ("FPROF_FUNCS");
    if (fl != NULL)
      for_main_symbols (fl, disasm_range, NULL);
    const char * cm = getenv ("FPROF_CENSUS");   /* module name[,name...] */
    if (cm != NULL)
    {
      dlopen ("/System/Library/Frameworks/Accelerate.framework/Accelerate",
          RTLD_NOW);
      const char * extra = getenv ("FPROF_CENSUS_LOAD");  /* path[,path...] */
      if (extra != NULL)
      {
        char ** paths = g_strsplit (extra, ",", -1);
        for (char ** pp = paths; *pp != NULL; pp++)
          if (dlopen (*pp, RTLD_NOW) == NULL)
            fprintf (g_out, "census: dlopen %s failed: %s\n", *pp, dlerror ());
        g_strfreev (paths);
      }
      char ** mods = g_strsplit (cm, ",", -1);
      for (char ** mp = mods; *mp != NULL; mp++)
        census_module (*mp, getenv ("FPROF_CENSUS_DUMP"));
      g_strfreev (mods);
    }
    const char * at = getenv ("FPROF_DISASM_AT");  /* "0xADDR:LEN[,..]" or
                                                      "symbol+0xOFF:LEN" */
    if (at != NULL)
    {
      char ** items = g_strsplit (at, ",", -1);
      for (char ** it = items; *it != NULL; it++)
      {
        char * colon = strchr (*it, ':');
        if (colon == NULL)
          continue;
        *colon = '\0';
        GumAddress a = 0;
        char * plus = strchr (*it, '+');
        if ((*it)[0] == '0' && (*it)[1] == 'x')
        {
          a = g_ascii_strtoull (*it, NULL, 16);
        }
        else if (plus != NULL)
        {
          *plus = '\0';
          void * h = dlsym (RTLD_DEFAULT, *it);
          if (h == NULL)
          {
            /* force-load Accelerate so libBLAS symbols resolve */
            dlopen ("/System/Library/Frameworks/Accelerate.framework/"
                "Accelerate", RTLD_NOW);
            h = dlsym (RTLD_DEFAULT, *it);
          }
          a = h ? (GumAddress) h + g_ascii_strtoull (plus + 1, NULL, 16) : 0;
        }
        if (a != 0)
          disasm_range (*it, a, a + g_ascii_strtoull (colon + 1, NULL, 0),
              NULL);
      }
      g_strfreev (items);
    }
    fflush (g_out);
  }
  if (main_addr != 0)
  {
    gum_interceptor_replace (g_interceptor, GSIZE_TO_POINTER (main_addr),
        my_main, (gpointer *) &orig_main, NULL);
    g_main_tramp = gum_strip_code_address ((GumAddress) orig_main);
  }
  atexit (on_exit_handler);
  if (getenv ("FPROF_NOSIG") == NULL)
  {
    struct sigaction sa;
    memset (&sa, 0, sizeof (sa));
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO;
    sigaction (SIGILL, &sa, NULL);
    sigaction (SIGSEGV, &sa, NULL);
    sigaction (SIGBUS, &sa, NULL);
  }
}
