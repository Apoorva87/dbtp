// SPDX-License-Identifier: MIT
/*
 * fprof: a small evaluation agent built on the source-built frida-gum devkit.
 *
 * Injected with DYLD_INSERT_LIBRARIES (no frida-server, no task_for_pid).
 * Modes (FPROF_MODE):
 *   stalker   (default) follow main() and every thread it creates with Stalker;
 *             a transformer classifies each instruction once per block (Capstone
 *             detail via the iterator), and one callout per block counts its
 *             executions. Per-block static stats x execution count = dynamic
 *             counts: blocks, calls, instruction mix, FLOPs, bytes.
 *   intercept Interceptor-only call counting of FPROF_FUNCS (comma list).
 *   metal     Interceptor hooks on Metal ObjC methods (compute dispatches,
 *             pipeline creation) with CPU backtraces.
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
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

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
} Block;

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
/* Operand parsing helpers (text from Capstone's op_str)               */
/* ------------------------------------------------------------------ */
typedef struct {
  char kind;      /* x w v q d s h b z p a(za) or 0 */
  int lanes;      /* vector lanes (1 for scalar) */
  int elem;       /* element bytes */
  int bytes;      /* register bytes as data */
  int num;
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

static gboolean
parse_reg (const char * tok, Reg * r)
{
  memset (r, 0, sizeof (*r));
  while (*tok == ' ' || *tok == '{')
    tok++;
  if (strncmp (tok, "za", 2) == 0)
  {
    const char * dot = strchr (tok, '.');
    r->kind = 'a';
    r->elem = dot != NULL ? elem_of (dot[1]) : 1;
    r->lanes = r->elem ? g_svl_bytes / r->elem : 0;
    r->bytes = g_svl_bytes;
    return TRUE;
  }
  char k = tok[0];
  if (!isdigit ((unsigned char) tok[1]))
  {
    if (strncmp (tok, "sp", 2) == 0 || strncmp (tok, "wsp", 3) == 0 ||
        strncmp (tok, "xzr", 3) == 0 || strncmp (tok, "wzr", 3) == 0)
    {
      r->kind = tok[0] == 'w' ? 'w' : 'x';
      r->bytes = r->kind == 'w' ? 4 : 8;
      r->lanes = 1;
      r->elem = r->bytes;
      return TRUE;
    }
    if (strncmp (tok, "pn", 2) == 0 && isdigit ((unsigned char) tok[2]))
    {
      r->kind = 'p';
      return TRUE;
    }
    if (strncmp (tok, "fp", 2) == 0 || strncmp (tok, "lr", 2) == 0)
    {
      r->kind = 'x';
      r->bytes = 8;
      r->lanes = 1;
      r->elem = 8;
      r->num = tok[0] == 'f' ? 29 : 30;
      return TRUE;
    }
    return FALSE;
  }
  r->num = atoi (tok + 1);
  const char * dot = tok + 1;
  while (isdigit ((unsigned char) *dot))
    dot++;
  switch (k)
  {
    case 'x': r->kind = 'x'; r->bytes = 8; r->lanes = 1; r->elem = 8; break;
    case 'w': r->kind = 'w'; r->bytes = 4; r->lanes = 1; r->elem = 4; break;
    case 'q': case 'd': case 's': case 'h': case 'b':
      r->kind = k; r->elem = elem_of (k); r->bytes = r->elem; r->lanes = 1;
      break;
    case 'v':
      r->kind = 'v';
      if (*dot == '.')
      {
        dot++;
        if (isdigit ((unsigned char) *dot))
        {
          int n = atoi (dot);
          while (isdigit ((unsigned char) *dot))
            dot++;
          r->elem = elem_of (*dot);
          r->lanes = n;
          r->bytes = n * r->elem;
        }
        else
        {
          r->elem = elem_of (*dot);  /* element form v0.d[1] or {v0.d} */
          r->lanes = 1;
          r->bytes = r->elem;
        }
      }
      else
      {
        r->lanes = 1; r->elem = 16; r->bytes = 16;
      }
      break;
    case 'z':
      r->kind = 'z';
      r->elem = (*dot == '.') ? elem_of (dot[1]) : 16;
      if (r->elem == 0)
        r->elem = 16;
      r->lanes = g_svl_bytes / r->elem;
      r->bytes = g_svl_bytes;
      break;
    case 'p':
      r->kind = 'p'; r->bytes = g_svl_bytes / 8; break;
    default:
      return FALSE;
  }
  return TRUE;
}

/* Splits op_str into top-level comma tokens (not inside [] or {}). */
static int
split_ops (const char * s, char toks[8][64])
{
  int n = 0, depth = 0, len = 0;
  for (; *s != '\0' && n < 8; s++)
  {
    char c = *s;
    if (c == '[' || c == '{') depth++;
    if (c == ']' || c == '}') depth--;
    if (c == ',' && depth == 0)
    {
      toks[n][len] = '\0';
      n++;
      len = 0;
      continue;
    }
    if (len == 0 && c == ' ')
      continue;
    if (len < 63)
      toks[n][len++] = c;
  }
  if (len > 0 && n < 8)
  {
    toks[n][len] = '\0';
    n++;
  }
  return n;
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

static const char * const fma_set[] = { "fmla", "fmls", "fmadd", "fmsub",
    "fnmadd", "fnmsub", "fmlal", "fmlal2", "fmlsl", "fmlsl2", "frecps",
    "frsqrts", "fmad", "fmsb", "fnmla", "fnmls", "fnmad", "fnmsb", "bfmla",
    "bfmls", "fcmla", NULL };
static const char * const fop_set[] = { "fadd", "fsub", "fmul", "fdiv",
    "fsqrt", "fnmul", "fabd", "fmulx", "faddp", "fsubr", "fdivr", "fadda",
    "bfadd", "bfsub", "bfmul", "fscale", NULL };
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

/* Bytes moved by a SIMD/SVE/SME register list "{...}" for this mnemonic. */
static int
list_bytes (const char * mn, const char * tok)
{
  char inner[64];
  const char * open = strchr (tok, '{');
  const char * close = strchr (tok, '}');
  if (open == NULL || close == NULL || close - open - 1 >= 63)
    return 0;
  memcpy (inner, open + 1, close - open - 1);
  inner[close - open - 1] = '\0';
  int nregs = 1;
  Reg first;
  char * dash = strstr (inner, " - ");
  char sub[8][64];
  int nsub = split_ops (inner, sub);
  if (!parse_reg (sub[0], &first))
    return 0;
  if (dash != NULL)
  {
    Reg last;
    if (parse_reg (dash + 3, &last))
      nregs = (last.num - first.num + 32) % 32 + 1;
  }
  else
  {
    nregs = nsub;
  }
  gboolean replicate = mn[strlen (mn) - 1] == 'r' &&
      (has_prefix (mn, "ld1r") || has_prefix (mn, "ld2r") ||
       has_prefix (mn, "ld3r") || has_prefix (mn, "ld4r"));
  gboolean indexed = strchr (close, '[') != NULL && close[1] == '[';
  if (first.kind == 'v')
  {
    if (replicate || indexed)
      return nregs * first.elem;
    return nregs * first.bytes;
  }
  if (first.kind == 'z' || first.kind == 'a')
  {
    /* ld1w / st1w / ld1b ... : memory element size from mnemonic letter */
    int mem = 0;
    size_t n = strlen (mn);
    char c = mn[n - 1];
    if (has_prefix (mn, "ld1") || has_prefix (mn, "st1") ||
        has_prefix (mn, "ldnt1") || has_prefix (mn, "stnt1") ||
        has_prefix (mn, "ldff1") || has_prefix (mn, "ldnf1") ||
        has_prefix (mn, "ld2") || has_prefix (mn, "st2") ||
        has_prefix (mn, "ld3") || has_prefix (mn, "st3") ||
        has_prefix (mn, "ld4") || has_prefix (mn, "st4"))
    {
      mem = c == 'b' ? 1 : c == 'h' ? 2 : c == 'w' ? 4 : c == 'd' ? 8 :
          c == 'q' ? 16 : 0;
    }
    if (strstr (mn, "1r") != NULL)   /* ld1rw: one element replicated */
      return mem;
    int lanes = first.elem ? (int) g_svl_bytes / first.elem : 0;
    return nregs * lanes * (mem ? mem : first.elem);
  }
  return nregs * first.bytes;
}

static void
classify (const cs_insn * insn, Block * b)
{
  char mn[32];
  g_strlcpy (mn, insn->mnemonic, sizeof (mn));
  /* Apple-style "fmla.4s": keep base mnemonic, remember arrangement. */
  char * mdot = strchr (mn, '.');
  gboolean is_bcond = has_prefix (mn, "b.") || has_prefix (mn, "bc.");
  if (mdot != NULL && !is_bcond)
    *mdot = '\0';
  const char * ops = insn->op_str;
  char toks[8][64];
  int nt = split_ops (ops, toks);
  Reg r0;
  gboolean have_r0 = nt > 0 && parse_reg (toks[0], &r0);

  gboolean touches_sve = FALSE, touches_v = FALSE;
  for (int i = 0; i < nt; i++)
  {
    const char * t = toks[i];
    while (*t == '{' || *t == ' ')
      t++;
    if ((t[0] == 'z' && (isdigit ((unsigned char) t[1]) || t[1] == 'a')) ||
        (t[0] == 'p' && isdigit ((unsigned char) t[1]) &&
         strpbrk (t, "./") != NULL) ||
        (t[0] == 'p' && t[1] == 'n' && isdigit ((unsigned char) t[2])))
      touches_sve = TRUE;
    if (t[0] == 'v' && isdigit ((unsigned char) t[1]) && strchr (t, '.'))
      touches_v = TRUE;
  }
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
  if (str_in (mn, outer_set) && nt >= 5)
  {
    Reg za, zs;
    if (parse_reg (toks[0], &za) && parse_reg (toks[nt - 1], &zs) &&
        za.elem > 0 && zs.elem > 0)
    {
      int outs = (g_svl_bytes / za.elem) * (g_svl_bytes / za.elem);
      flops = outs * 2 * (za.elem / zs.elem);
      elem = zs.elem;
      b->n_fmopa++;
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
      if (strcmp (mn, "faddv") == 0 && nt >= 3)
      {
        Reg src;
        if (parse_reg (toks[nt - 1], &src))
        {
          lanes = src.lanes - 1;
          elem = src.elem;
        }
      }
      else if (strcmp (mn, "faddp") == 0 && r0.kind != 'v' && r0.kind != 'z')
      {
        lanes = 1;  /* scalar pairwise add of two lanes */
      }
      if (r0.kind == 'v' && mdot != NULL)
      {
        /* Apple syntax: arrangement lives in the mnemonic (fmla.4s) */
        int n = atoi (mdot + 1);
        const char * t = mdot + 1;
        while (isdigit ((unsigned char) *t))
          t++;
        if (n > 0)
        {
          lanes = n;
          elem = elem_of (*t);
        }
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

  /* Bytes */
  if (is_load || is_store)
  {
    int bytes = 0;
    if (nt > 0 && toks[0][0] == '{')
    {
      bytes = list_bytes (mn, toks[0]);
    }
    else if (nt > 0 && has_prefix (toks[0], "za"))
    {
      bytes = g_svl_bytes;  /* ldr/str za[wN, #i] */
    }
    else
    {
      int first = 0;
      if (str_in (mn, (const char * const[]) { "stxr", "stlxr", "stxp",
          "stlxp", "stxrb", "stlxrb", "stxrh", "stlxrh", NULL }))
        first = 1;
      int ov = narrow_override (mn);
      int ntok = 0;
      for (int i = first; i < nt; i++)
      {
        if (toks[i][0] == '[')
          break;
        Reg r;
        if (!parse_reg (toks[i], &r))
          break;
        if (r.kind == 'p' && is_load == !is_store)
          ;
        bytes += ov ? ov : r.bytes;
        ntok++;
        if (atomic && !has_prefix (mn, "casp"))
          break;  /* ldadd xs, xt, [xn]: one access of reg size */
      }
      if (atomic && has_prefix (mn, "casp"))
        bytes = ntok > 0 ? bytes / 2 : 0;
    }
    if (is_load)
      b->ld += bytes;
    if (is_store)
      b->st += bytes;
  }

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
  guint64 calls, blocks, insns, flops_dp, flops_sp, fp_arith, ld, st;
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

static void
py_attribute (Block * b)
{
  gpointer ts = g_py_tstate ();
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
            f->calls++;
          g_py_last_frame = frame;
          g_py_last = f;
        }
      }
    }
  }
  f->blocks++;
  f->insns += b->n_insn;
  f->flops_dp += b->flops_dp;
  f->flops_sp += b->flops_sp;
  f->fp_arith += b->n_fp_arith;
  f->ld += b->ld;
  f->st += b->st;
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
  if (g_pyo != NULL)
    py_attribute (b);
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
    if (strcmp (m, "bl") == 0)
    {
      tmp.bl_target = (GumAddress) insn->detail->arm64.operands[0].imm;
    }
    else if (strcmp (m, "blr") == 0 || strcmp (m, "blraaz") == 0 ||
        strcmp (m, "blrabz") == 0 || strcmp (m, "blraa") == 0 ||
        strcmp (m, "blrab") == 0)
    {
      Reg r;
      if (parse_reg (insn->op_str, &r))
        gum_stalker_iterator_put_callout (it, on_blr,
            GINT_TO_POINTER (r.num), NULL);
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
  guint64 calls, entries, blocks_distinct, block_execs, insns;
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

static void
dump_stalker_report (void)
{
  GHashTable * funcs = g_hash_table_new (g_str_hash, g_str_equal);
  GHashTable * mn_all = g_hash_table_new_full (NULL, NULL, NULL, g_free);
  guint64 tot_insn = 0, tot_blocks = 0, tot_cls[C_N] = { 0 };
  guint64 tot_dp = 0, tot_sp = 0, tot_hp = 0, tot_ld = 0, tot_st = 0;
  guint64 distinct = 0;

  for (guint i = 0; i < g_blocks->len; i++)
  {
    Block * b = g_ptr_array_index (g_blocks, i);
    if (b->exec == 0 && b->bl_target == 0)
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
      Func * callee = func_get (funcs, b->bl_target);
      callee->calls += b->exec;
    }
  }
  GHashTableIter it;
  gpointer k, v;
  g_hash_table_iter_init (&it, g_blr);
  while (g_hash_table_iter_next (&it, &k, &v))
  {
    Func * callee = func_get (funcs, GPOINTER_TO_SIZE (k));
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
      "executions targeting the function start, entries = executions of the "
      "block at the function start\n", top);
  fprintf (g_out, "function\tcalls\tentries\tdistinct_blocks\tblock_execs\t"
      "insns\tflops_dp\tflops_sp\tflops_hp\tfp_arith_insns\tld_bytes\t"
      "st_bytes\tsve_sme_insns\tfmopa\tmix\n");
  for (guint i = 0; i < arr->len && (int) i < top; i++)
  {
    Func * f = g_ptr_array_index (arr, i);
    fprintf (g_out, "%s\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t"
        "%llu\t%llu\t%llu\t%llu\t", f->name,
        (unsigned long long) f->calls, (unsigned long long) f->entries,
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
          fprintf (g_out, "%s calls=%llu entries=%llu distinct_blocks=%llu "
              "block_execs=%llu insns=%llu flops_dp=%llu flops_sp=%llu "
              "fp_arith=%llu ld=%llu st=%llu sve_sme=%llu fmopa=%llu\n",
              f->name, (unsigned long long) f->calls,
              (unsigned long long) f->entries,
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
        "flops_dp\tfp_arith_insns\tld_bytes\tst_bytes\n");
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
      m->fp_arith += f->fp_arith; m->ld += f->ld; m->st += f->st;
    }
    vals = g_list_prepend (vals, &g_py_native);
    for (GList * l = vals; l != NULL; l = l->next)
    {
      PyFunc * f = l->data;
      if (f->insns < 1000 && f->calls < 10)
        continue;
      fprintf (g_out, "%s\t%s:%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n",
          f->name, f->file, f->firstlineno, (unsigned long long) f->calls,
          (unsigned long long) f->blocks, (unsigned long long) f->insns,
          (unsigned long long) f->flops_dp, (unsigned long long) f->fp_arith,
          (unsigned long long) f->ld, (unsigned long long) f->st);
    }
    g_list_free (vals);
  }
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
    H_NEWPIPE_DESC, H_COMMIT, H_NEWPIPE_FN_OPT, H_SETBYTES };

typedef struct { gsize len; guint8 data[96]; } BytesSlot;
static GHashTable * g_enc_bytes;   /* encoder -> BytesSlot[32] */
static guint64 g_gemm_flops_total;

static const char *
ns_utf8 (id s)
{
  if (s == NULL)
    return NULL;
  return ((const char * (*) (id, SEL)) objc_msgSend) (s,
      sel_registerName ("UTF8String"));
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
        "ld=%u st=%u%s\n", (unsigned long long) insn[i].address,
        insn[i].mnemonic, insn[i].op_str, cls_names[c], one.flops_dp,
        one.flops_sp, one.ld, one.st, one.n_smeop ? " [sve/sme]" : "");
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
    dump_stalker_report ();
  else if (strcmp (g_mode, "intercept") == 0)
    intercept_dump ();
  else if (strcmp (g_mode, "metal") == 0)
    metal_dump ();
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
    if (!g_following) {
      g_t0 = mach_absolute_time ();
      g_following = TRUE;
      gum_stalker_follow_me (g_stalker, g_transformer, NULL);
    }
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
  g_mods = g_ptr_array_new ();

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

  GumModule * mm = gum_process_get_main_module ();
  GumAddress main_addr = gum_module_find_export_by_name (mm, "main");
  if (main_addr == 0)
    main_addr = gum_module_find_symbol_by_name (mm, "main");
  fprintf (g_out, "# fprof mode=%s main=%s!main@0x%llx svl_bytes=%u\n", g_mode,
      gum_module_get_name (mm), (unsigned long long) main_addr, g_svl_bytes);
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
  else if (strcmp (g_mode, "disasm") == 0)
  {
    const char * fl = getenv ("FPROF_FUNCS");
    if (fl != NULL)
      for_main_symbols (fl, disasm_range, NULL);
    const char * cm = getenv ("FPROF_CENSUS");   /* module name */
    if (cm != NULL)
    {
      dlopen ("/System/Library/Frameworks/Accelerate.framework/Accelerate",
          RTLD_NOW);
      census_module (cm, getenv ("FPROF_CENSUS_DUMP"));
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
  /* Start Stalker BEFORE replacing main so the trampoline at main's address
     is translated under Stalker, giving 1 call and correct byte attribution. */
  if (strcmp (g_mode, "stalker") == 0 && main_addr != 0) {
    g_t0 = mach_absolute_time ();
    g_following = TRUE;
    gum_stalker_follow_me (g_stalker, g_transformer, NULL);
  }
  if (main_addr != 0)
    gum_interceptor_replace (g_interceptor, GSIZE_TO_POINTER (main_addr),
        my_main, (gpointer *) &orig_main, NULL);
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
