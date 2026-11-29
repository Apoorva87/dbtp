// SPDX-License-Identifier: MIT
// Builds against QEMU's GPL-2.0-or-later plugin API. Binaries built from it fall under GPL-2.0-or-later.
/*
 * dbtprof: per-function profile for guest user code under qemu-system-aarch64.
 *
 * Built only on the public QEMU TCG plugin API (include/plugins/qemu-plugin.h).
 * For each address region (one static guest binary each, from an `nm` file):
 *   - calls per function      (inline counter on the function's first insn)
 *   - translation blocks      (distinct TB start addresses, TB executions)
 *   - instruction mix         (inline counter per function and mnemonic)
 *   - FLOPs                   (scalar/NEON: static lanes, FMA = 2, inline add;
 *                              SVE/SME: runtime, reads predicate registers and
 *                              the streaming vector length in a callback)
 *   - bytes loaded / stored   (memory callback, size from the meminfo)
 *
 * Arguments:
 *   syms=<file>   `nm -S -n -C --defined-only` output of a static, non-PIE
 *                 guest binary; may repeat (one region per file)
 *   out=<file>    report path on the host
 *   mem=on|off    count memory bytes (default on)
 *   flops=on|off  count FLOPs (default on)
 */
#include <ctype.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <glib.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define MAXC (1 << 20)              /* counters per vCPU */
typedef struct { uint64_t c[MAXC]; } Counters;

enum { P_H, P_S, P_D, P_OTHER, NPREC };
static const char *prec_name[NPREC] = { "fp16", "fp32", "fp64", "other" };

typedef struct Region Region;
typedef struct {
    uint64_t start, end;
    char *name;
    Region *region;
    gboolean used;
    /* counter indexes */
    int c_calls, c_insns, c_tbexec, c_fpinsn, c_vecinsn, c_svesme;
    int c_flops[NPREC], c_rtflops[NPREC];
    int c_ldb, c_stb, c_ldn, c_stn;
    GHashTable *tbs;                /* vaddr -> GINT counter idx */
} Sym;

struct Region {
    char *file;
    uint64_t lo, hi;
    GArray *syms;                   /* Sym*, sorted by start */
    Sym *unknown;
};

static GPtrArray *regions;
static struct qemu_plugin_scoreboard *sb;
static int ncounters;
static GMutex lock;
static GHashTable *mix;             /* "symptr|mnemonic" -> GINT idx */
static GPtrArray *mix_keys;         /* struct MixKey* */
static char *out_path;
static bool do_mem = true, do_flops = true, do_regs = false;
static uint64_t seen_svl_bits;

typedef struct { Sym *sym; char *mnem; int idx; } MixKey;

/* Register handles (same layout for every vCPU of one CPU model). */
static struct qemu_plugin_register *reg_p[16], *reg_svg, *reg_vg, *reg_svcr;
static gboolean regs_ready;

/* ---------------------------------------------------------------- counters */
static int new_counter(void)
{
    if (ncounters >= MAXC) {
        return 0;                   /* counter 0 is a dump slot */
    }
    return ncounters++;
}

static inline uint64_t *vcpu_counters(unsigned int vcpu)
{
    return ((Counters *)qemu_plugin_scoreboard_find(sb, vcpu))->c;
}

static uint64_t csum(int idx)
{
    uint64_t s = 0;
    for (int i = 0; i < qemu_plugin_num_vcpus(); i++) {
        s += vcpu_counters(i)[idx];
    }
    return s;
}

static qemu_plugin_u64 cu64(int idx)
{
    qemu_plugin_u64 e = { .score = sb, .offset = idx * sizeof(uint64_t) };
    return e;
}

static void sym_alloc(Sym *s)
{
    if (s->used) {
        return;
    }
    s->used = TRUE;
    s->c_calls = new_counter();
    s->c_insns = new_counter();
    s->c_tbexec = new_counter();
    s->c_fpinsn = new_counter();
    s->c_vecinsn = new_counter();
    s->c_svesme = new_counter();
    for (int p = 0; p < NPREC; p++) {
        s->c_flops[p] = new_counter();
        s->c_rtflops[p] = new_counter();
    }
    s->c_ldb = new_counter();
    s->c_stb = new_counter();
    s->c_ldn = new_counter();
    s->c_stn = new_counter();
    s->tbs = g_hash_table_new(g_int64_hash, g_int64_equal);
}

/* ----------------------------------------------------------------- symbols */
static int sym_cmp(gconstpointer a, gconstpointer b)
{
    const Sym *x = *(Sym * const *)a, *y = *(Sym * const *)b;
    return x->start < y->start ? -1 : x->start > y->start;
}

static gboolean load_syms(const char *file)
{
    FILE *f = fopen(file, "r");
    if (!f) {
        return FALSE;
    }
    Region *r = g_new0(Region, 1);
    r->file = g_path_get_basename(file);
    r->syms = g_array_new(FALSE, FALSE, sizeof(Sym *));
    r->lo = UINT64_MAX;
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        uint64_t a, sz;
        char type;
        int n = 0;
        if (sscanf(line, "%" SCNx64 " %" SCNx64 " %c %n", &a, &sz, &type, &n) < 3 || !n) {
            continue;
        }
        if (strchr("tTwW", type) == NULL || sz == 0) {
            continue;
        }
        char *name = g_strstrip(g_strdup(line + n));
        Sym *s = g_new0(Sym, 1);
        s->start = a;
        s->end = a + sz;
        s->name = name;
        s->region = r;
        g_array_append_val(r->syms, s);
        r->lo = MIN(r->lo, s->start);
        r->hi = MAX(r->hi, s->end);
    }
    fclose(f);
    g_array_sort(r->syms, sym_cmp);
    r->unknown = g_new0(Sym, 1);
    r->unknown->name = g_strdup("[no symbol]");
    r->unknown->region = r;
    g_ptr_array_add(regions, r);
    return r->syms->len > 0;
}

static Region *find_region(uint64_t va)
{
    for (guint i = 0; i < regions->len; i++) {
        Region *r = g_ptr_array_index(regions, i);
        if (va >= r->lo && va < r->hi) {
            return r;
        }
    }
    return NULL;
}

static Sym *find_sym(Region *r, uint64_t va)
{
    int lo = 0, hi = (int)r->syms->len - 1, best = -1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        Sym *s = g_array_index(r->syms, Sym *, mid);
        if (s->start <= va) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    /* aliases share a start: walk back to the first one that covers va */
    for (int i = best; i >= 0; i--) {
        Sym *s = g_array_index(r->syms, Sym *, i);
        if (va >= s->start && va < s->end) {
            return s;
        }
        if (s->end <= va && i < best - 8) {
            break;
        }
    }
    return r->unknown;
}

/* ------------------------------------------------------- FP classification */
typedef enum { K_NONE, K_FP_STATIC, K_FP_OTHER, K_SVE_RT } Kind;

typedef struct {
    Kind kind;
    int prec;
    uint64_t flops;                 /* static FLOPs per execution */
    gboolean vector;                /* NEON vector or SVE/SME */
    gboolean svesme;
    /* runtime (SVE/SME) description */
    int esize;                      /* bytes per element */
    int pg1, pg2;                   /* governing predicates, -1 = all true */
    int mult;                       /* 2 for FMA-type, 1 otherwise */
    gboolean outer;                 /* outer product: lanes(pg1)*lanes(pg2) */
    int nvec;                       /* SME2 vgx2/vgx4 multi-vector */
} FpInfo;

static const char *fma_ops[] = {
    "fmla", "fmls", "fmadd", "fmsub", "fnmadd", "fnmsub", "fmad", "fmsb",
    "fnmla", "fnmls", "fnmad", "fnmsb", "fmopa", "fmops", "bfmopa", "bfmops",
    "fmlal", "fmlal2", "fmlsl", "fmlsl2", "bfmla", "bfmls", "bfmlalb", "bfmlalt",
    NULL };
static const char *arith_ops[] = {
    "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fnmul", "fabd", "fmax", "fmin",
    "fmaxnm", "fminnm", "fmulx", "faddp", "fmaxp", "fminp", "fmaxnmp", "fminnmp",
    "frecps", "frsqrts", "fsubr", "fdivr", "fscale", "bfadd", "bfsub", "bfmul",
    NULL };
static const char *reduce_ops[] = {
    "faddv", "fmaxv", "fminv", "fmaxnmv", "fminnmv", "fadda", NULL };

static gboolean in_list(const char *m, const char **l)
{
    for (; *l; l++) {
        if (!strcmp(m, *l)) {
            return TRUE;
        }
    }
    return FALSE;
}

static int prec_of_char(char c)
{
    switch (c) {
    case 'h': return P_H;
    case 's': return P_S;
    case 'd': return P_D;
    default: return P_OTHER;
    }
}

static int esize_of_prec(int p)
{
    return p == P_H ? 2 : p == P_S ? 4 : p == P_D ? 8 : 0;
}

/* NEON arrangement "v0.2d" -> lanes and precision; scalar "d0" -> 1 lane. */
static gboolean neon_operand(const char *op, int *lanes, int *prec)
{
    if (op[0] == 'v' && isdigit((unsigned char)op[1])) {
        const char *dot = strchr(op, '.');
        if (!dot) {
            return FALSE;
        }
        if (isdigit((unsigned char)dot[1])) {
            *lanes = atoi(dot + 1);
            const char *p = dot + 1;
            while (isdigit((unsigned char)*p)) {
                p++;
            }
            *prec = prec_of_char(*p);
            return TRUE;
        }
        *lanes = 1;                 /* element v0.d[1] */
        *prec = prec_of_char(dot[1]);
        return TRUE;
    }
    if (strchr("hsd", op[0]) && isdigit((unsigned char)op[1])) {
        *lanes = 1;
        *prec = prec_of_char(op[0]);
        return TRUE;
    }
    return FALSE;
}

/* split "fmla v0.2d, v1.2d, v2.d[0]" into mnemonic and operand strings */
static int split_disas(char *d, char **mnem, char **ops, int maxops)
{
    char *sp = strchr(d, ' ');
    *mnem = d;
    if (!sp) {
        return 0;
    }
    *sp = 0;
    char *p = sp + 1;
    int n = 0, depth = 0;
    char *startp = p;
    for (; ; p++) {
        if (*p == '{' || *p == '[') {
            depth++;
        } else if (*p == '}' || *p == ']') {
            depth--;
        } else if ((*p == ',' && depth == 0) || *p == 0) {
            gboolean end = (*p == 0);
            *p = 0;
            while (*startp == ' ') {
                startp++;
            }
            if (n < maxops) {
                ops[n++] = startp;
            }
            if (end) {
                break;
            }
            startp = p + 1;
        }
    }
    return n;
}

static int pred_index(const char *op)
{
    /* "p0/m", "p1/z", "p2" */
    if (op[0] == 'p' && isdigit((unsigned char)op[1])) {
        return atoi(op + 1);
    }
    return -1;
}

/* element size char of an SVE/SME operand: "z0.s", "za0.s", "za.s[w8, 0]",
 * "{ z0.s - z3.s }" */
static int sve_prec(const char *op)
{
    const char *dot = strchr(op, '.');
    return dot ? prec_of_char(dot[1]) : P_OTHER;
}

static gboolean is_sve_operand(const char *op)
{
    while (*op == '{' || *op == ' ') {
        op++;
    }
    return (op[0] == 'z' && (isdigit((unsigned char)op[1]) || op[1] == 'a'));
}

static FpInfo classify(const struct qemu_plugin_insn *insn, char **mnem_out)
{
    FpInfo fi = { .kind = K_NONE, .prec = P_OTHER, .pg1 = -1, .pg2 = -1,
                  .mult = 1, .nvec = 1 };
    uint32_t op = 0;
    qemu_plugin_insn_data(insn, &op, sizeof(op));
    char *d = qemu_plugin_insn_disas(insn);
    char *mnem, *ops[8] = { 0 };
    int nops = d ? split_disas(d, &mnem, ops, 8) : 0;
    if (!d) {
        mnem = "?";
    }

    /* SME FMOPA/FMOPS fp32 (non-widening), decoded from the opcode so the
     * result does not depend on the disassembler. */
    if ((op & 0xffe0001c) == 0x80800000) {
        fi.kind = K_SVE_RT;
        fi.prec = P_S;
        fi.esize = 4;
        fi.mult = 2;
        fi.outer = TRUE;
        fi.pg1 = (op >> 10) & 7;
        fi.pg2 = (op >> 13) & 7;
        fi.vector = fi.svesme = TRUE;
        *mnem_out = g_strdup((op & 0x10) ? "fmops" : "fmopa");
        g_free(d);
        return fi;
    }

    *mnem_out = g_strdup(mnem);
    if (mnem[0] != 'f' && mnem[0] != 'b') {
        /* not FP; still flag SVE/SME register use for the mix */
        for (int i = 0; i < nops; i++) {
            if (is_sve_operand(ops[i])) {
                fi.svesme = fi.vector = TRUE;
            }
        }
        if (!strcmp(mnem, "smstart") || !strcmp(mnem, "smstop")) {
            fi.svesme = TRUE;
        }
        g_free(d);
        return fi;
    }

    gboolean fma = in_list(mnem, fma_ops);
    gboolean arith = in_list(mnem, arith_ops);
    gboolean reduce = in_list(mnem, reduce_ops);
    gboolean sve = FALSE;
    for (int i = 0; i < nops; i++) {
        if (is_sve_operand(ops[i])) {
            sve = TRUE;
        }
    }

    if (!fma && !arith && !reduce) {
        /* fmov, fcvt*, fcmp, fneg, fabs, frint*, scvtf ... : FP but 0 FLOPs */
        if (mnem[0] == 'f' && nops > 0) {
            int lanes, prec;
            fi.kind = K_FP_OTHER;
            if (neon_operand(ops[0], &lanes, &prec)) {
                fi.prec = prec;
                fi.vector = (ops[0][0] == 'v');
            }
            fi.svesme = fi.vector = fi.vector || sve;
        }
        g_free(d);
        return fi;
    }

    fi.mult = fma ? 2 : 1;
    if (sve && nops > 0) {
        fi.kind = K_SVE_RT;
        fi.vector = fi.svesme = TRUE;
        fi.prec = sve_prec(ops[0]);
        if (fi.prec == P_OTHER && nops > 1) {
            fi.prec = sve_prec(ops[1]);
        }
        fi.esize = esize_of_prec(fi.prec);
        if (strstr(ops[0], "vgx4")) {
            fi.nvec = 4;
        } else if (strstr(ops[0], "vgx2")) {
            fi.nvec = 2;
        }
        int np = 0;
        for (int i = 0; i < nops; i++) {
            int p = pred_index(ops[i]);
            if (p >= 0) {
                if (np == 0) {
                    fi.pg1 = p;
                } else if (np == 1) {
                    fi.pg2 = p;
                }
                np++;
            }
        }
        fi.outer = (!strcmp(mnem, "fmopa") || !strcmp(mnem, "fmops") ||
                    !strcmp(mnem, "bfmopa") || !strcmp(mnem, "bfmops"));
        if (reduce) {
            fi.mult = 1;            /* lanes-1 handled at runtime */
        }
        g_free(d);
        return fi;
    }

    /* scalar FP or NEON */
    int lanes = 1, prec = P_OTHER;
    if (nops > 0 && neon_operand(ops[0], &lanes, &prec)) {
        fi.kind = K_FP_STATIC;
        fi.prec = prec;
        fi.vector = (ops[0][0] == 'v');
        if (reduce && nops > 1) {
            int sl, sp;
            if (neon_operand(ops[1], &sl, &sp)) {
                lanes = sl - 1;     /* fmaxv s0, v1.4s: 3 ops */
            }
        }
        fi.flops = (uint64_t)lanes * fi.mult;
    } else {
        fi.kind = K_FP_OTHER;
    }
    g_free(d);
    return fi;
}

/* --------------------------------------------------- runtime SVE/SME FLOPs */
typedef struct {
    FpInfo fi;
    Sym *sym;
} RtOp;

static uint64_t read_u64reg(struct qemu_plugin_register *r)
{
    GByteArray *b = g_byte_array_new();
    uint64_t v = 0;
    if (r && qemu_plugin_read_register(r, b) && b->len >= 1) {
        memcpy(&v, b->data, MIN(b->len, sizeof(v)));
    }
    g_byte_array_free(b, TRUE);
    return v;
}

/* active elements of predicate p for element size esz in a VL of vl bytes */
static uint64_t pred_active(int p, int esz, int vlbytes)
{
    int lanes = vlbytes / esz;
    if (p < 0) {
        return lanes;
    }
    GByteArray *b = g_byte_array_new();
    uint64_t n = 0;
    if (qemu_plugin_read_register(reg_p[p], b)) {
        for (int i = 0; i < lanes; i++) {
            int bit = i * esz;      /* one predicate bit per vector byte */
            if (bit / 8 < (int)b->len && (b->data[bit / 8] >> (bit % 8)) & 1) {
                n++;
            }
        }
    }
    g_byte_array_free(b, TRUE);
    return n;
}

static void rt_flops_cb(unsigned int vcpu, void *udata)
{
    RtOp *o = udata;
    uint64_t svcr = read_u64reg(reg_svcr);
    uint64_t g = (svcr & 1) ? read_u64reg(reg_svg) : read_u64reg(reg_vg);
    int vlbytes = (int)g * 8;       /* granules of 64 bits */
    if (svcr & 1) {
        seen_svl_bits = (uint64_t)vlbytes * 8;
    }
    if (vlbytes <= 0 || o->fi.esize <= 0) {
        return;
    }
    uint64_t f;
    if (o->fi.outer) {
        f = pred_active(o->fi.pg1, o->fi.esize, vlbytes) *
            pred_active(o->fi.pg2, o->fi.esize, vlbytes);
    } else {
        f = pred_active(o->fi.pg1, o->fi.esize, vlbytes);
    }
    f *= o->fi.mult * o->fi.nvec;
    vcpu_counters(vcpu)[o->sym->c_rtflops[o->fi.prec]] += f;
}

/* ------------------------------------------------------------ memory bytes */
static void mem_cb(unsigned int vcpu, qemu_plugin_meminfo_t info,
                   uint64_t vaddr, void *udata)
{
    Sym *s = udata;
    uint64_t *c = vcpu_counters(vcpu);
    uint64_t sz = 1ULL << qemu_plugin_mem_size_shift(info);
    if (qemu_plugin_mem_is_store(info)) {
        c[s->c_stb] += sz;
        c[s->c_stn]++;
    } else {
        c[s->c_ldb] += sz;
        c[s->c_ldn]++;
    }
}

/* ------------------------------------------------------------- translation */
static int mix_counter(Sym *s, const char *mnem)
{
    char *key = g_strdup_printf("%p|%s", (void *)s, mnem);
    gpointer v;
    if (g_hash_table_lookup_extended(mix, key, NULL, &v)) {
        g_free(key);
        return GPOINTER_TO_INT(v);
    }
    MixKey *mk = g_new0(MixKey, 1);
    mk->sym = s;
    mk->mnem = g_strdup(mnem);
    mk->idx = new_counter();
    g_hash_table_insert(mix, key, GINT_TO_POINTER(mk->idx));
    g_ptr_array_add(mix_keys, mk);
    return mk->idx;
}

static void vcpu_tb_trans(struct qemu_plugin_tb *tb, void *ud)
{
    uint64_t tbva = qemu_plugin_tb_vaddr(tb);
    Region *r = find_region(tbva);
    if (!r) {
        return;
    }
    g_mutex_lock(&lock);
    Sym *ts = find_sym(r, tbva);
    sym_alloc(ts);
    int tbc;
    gpointer v;
    if (g_hash_table_lookup_extended(ts->tbs, &tbva, NULL, &v)) {
        tbc = GPOINTER_TO_INT(v);
    } else {
        uint64_t *k = g_new(uint64_t, 1);
        *k = tbva;
        tbc = new_counter();
        g_hash_table_insert(ts->tbs, k, GINT_TO_POINTER(tbc));
    }
    qemu_plugin_register_vcpu_tb_exec_inline_per_vcpu(
        tb, QEMU_PLUGIN_INLINE_ADD_U64, cu64(tbc), 1);
    qemu_plugin_register_vcpu_tb_exec_inline_per_vcpu(
        tb, QEMU_PLUGIN_INLINE_ADD_U64, cu64(ts->c_tbexec), 1);

    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        uint64_t va = qemu_plugin_insn_vaddr(insn);
        Sym *s = find_sym(r, va);
        sym_alloc(s);
        if (va == s->start) {
            qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(s->c_calls), 1);
        }
        char *mnem = NULL;
        FpInfo fi = classify(insn, &mnem);
        qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
            insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(mix_counter(s, mnem)), 1);
        qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
            insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(s->c_insns), 1);
        if (fi.kind != K_NONE) {
            qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(s->c_fpinsn), 1);
        }
        if (fi.vector) {
            qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(s->c_vecinsn), 1);
        }
        if (fi.svesme) {
            qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(s->c_svesme), 1);
        }
        if (do_flops && fi.kind == K_FP_STATIC && fi.flops) {
            qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(s->c_flops[fi.prec]),
                fi.flops);
        }
        if (do_flops && fi.kind == K_SVE_RT && regs_ready) {
            RtOp *o = g_new0(RtOp, 1);   /* lives as long as the TB may */
            o->fi = fi;
            o->sym = s;
            qemu_plugin_register_vcpu_insn_exec_cb(
                insn, rt_flops_cb, QEMU_PLUGIN_CB_R_REGS, o);
        }
        if (do_mem) {
            qemu_plugin_register_vcpu_mem_cb(insn, mem_cb, QEMU_PLUGIN_CB_NO_REGS,
                                             QEMU_PLUGIN_MEM_RW, s);
        }
        g_free(mnem);
    }
    g_mutex_unlock(&lock);
}

static void vcpu_init(unsigned int vcpu, void *ud)
{
    g_mutex_lock(&lock);
    if (!regs_ready) {
        g_autoptr(GArray) regs = qemu_plugin_get_registers();
        for (guint i = 0; i < regs->len; i++) {
            qemu_plugin_reg_descriptor *rd =
                &g_array_index(regs, qemu_plugin_reg_descriptor, i);
            if (rd->name[0] == 'p' && isdigit((unsigned char)rd->name[1])) {
                int n = atoi(rd->name + 1);
                if (n >= 0 && n < 16) {
                    reg_p[n] = rd->handle;
                }
            } else if (!strcmp(rd->name, "svg")) {
                reg_svg = rd->handle;
            } else if (!strcmp(rd->name, "vg")) {
                reg_vg = rd->handle;
            } else if (!strcmp(rd->name, "svcr")) {
                reg_svcr = rd->handle;
            }
        }
        regs_ready = reg_p[0] && reg_svg && reg_svcr;
        if (do_regs) {
            GString *g = g_string_new("dbtprof: register names:");
            for (guint i = 0; i < regs->len; i++) {
                qemu_plugin_reg_descriptor *rd =
                    &g_array_index(regs, qemu_plugin_reg_descriptor, i);
                g_string_append_printf(g, " %s", rd->name);
            }
            g_string_append_c(g, '\n');
            qemu_plugin_outs(g->str);
            g_string_free(g, TRUE);
        }
        char *m = g_strdup_printf("dbtprof: %u registers visible; p0-p15 %s, "
                                  "svg %s, svcr %s, vg %s\n", regs->len,
                                  reg_p[0] ? "yes" : "no", reg_svg ? "yes" : "no",
                                  reg_svcr ? "yes" : "no", reg_vg ? "yes" : "no");
        qemu_plugin_outs(m);
        g_free(m);
    }
    g_mutex_unlock(&lock);
}

/* ------------------------------------------------------------------ report */
static gint cmp_u64_desc(gconstpointer a, gconstpointer b, gpointer user)
{
    uint64_t *vals = user;
    int x = *(const int *)a, y = *(const int *)b;
    return vals[x] < vals[y] ? 1 : vals[x] > vals[y] ? -1 : 0;
}

static void report_sym(FILE *f, Sym *s)
{
    uint64_t insns = csum(s->c_insns);
    if (insns == 0) {
        return;
    }
    uint64_t fl[NPREC], rt[NPREC], tot = 0;
    for (int p = 0; p < NPREC; p++) {
        fl[p] = csum(s->c_flops[p]);
        rt[p] = csum(s->c_rtflops[p]);
        tot += fl[p] + rt[p];
    }
    /* distinct TBs that ran */
    GHashTableIter it;
    gpointer k, v;
    uint64_t ntb = 0;
    g_hash_table_iter_init(&it, s->tbs);
    while (g_hash_table_iter_next(&it, &k, &v)) {
        if (csum(GPOINTER_TO_INT(v))) {
            ntb++;
        }
    }
    fprintf(f, "FUNC %s | calls=%" PRIu64 " insns=%" PRIu64 " tb_exec=%" PRIu64
            " tb_distinct=%" PRIu64 " fp_insns=%" PRIu64 " vec_insns=%" PRIu64
            " sve_sme_insns=%" PRIu64 " flops=%" PRIu64,
            s->name, csum(s->c_calls), insns, csum(s->c_tbexec), ntb,
            csum(s->c_fpinsn), csum(s->c_vecinsn), csum(s->c_svesme), tot);
    for (int p = 0; p < NPREC; p++) {
        if (fl[p] || rt[p]) {
            fprintf(f, " flops_%s=%" PRIu64, prec_name[p], fl[p] + rt[p]);
        }
        if (rt[p]) {
            fprintf(f, " (sve_sme_runtime_%s=%" PRIu64 ")", prec_name[p], rt[p]);
        }
    }
    fprintf(f, " ld_bytes=%" PRIu64 " st_bytes=%" PRIu64 " ld_ops=%" PRIu64
            " st_ops=%" PRIu64 "\n", csum(s->c_ldb), csum(s->c_stb),
            csum(s->c_ldn), csum(s->c_stn));
}

static void plugin_exit(void *p)
{
    FILE *f = out_path ? fopen(out_path, "w") : NULL;
    if (!f) {
        f = stderr;
    }
    fprintf(f, "# dbtprof report; counters used=%d of %d; streaming VL seen=%"
            PRIu64 " bits\n", ncounters, MAXC, seen_svl_bits);
    for (guint ri = 0; ri < regions->len; ri++) {
        Region *r = g_ptr_array_index(regions, ri);
        fprintf(f, "REGION %s lo=0x%" PRIx64 " hi=0x%" PRIx64 " syms=%u\n",
                r->file, r->lo, r->hi, r->syms->len);
        uint64_t rt_insn = 0, rt_tb = 0, rt_flops = 0, rt_ld = 0, rt_st = 0;
        for (guint i = 0; i <= r->syms->len; i++) {
            Sym *s = i < r->syms->len ? g_array_index(r->syms, Sym *, i) : r->unknown;
            if (!s->used) {
                continue;
            }
            report_sym(f, s);
            rt_insn += csum(s->c_insns);
            rt_tb += csum(s->c_tbexec);
            for (int q = 0; q < NPREC; q++) {
                rt_flops += csum(s->c_flops[q]) + csum(s->c_rtflops[q]);
            }
            rt_ld += csum(s->c_ldb);
            rt_st += csum(s->c_stb);
        }
        fprintf(f, "TOTAL %s | insns=%" PRIu64 " tb_exec=%" PRIu64 " flops=%" PRIu64
                " ld_bytes=%" PRIu64 " st_bytes=%" PRIu64 "\n", r->file, rt_insn,
                rt_tb, rt_flops, rt_ld, rt_st);
    }
    /* instruction mix: per function, mnemonics sorted by count */
    uint64_t *vals = g_new0(uint64_t, ncounters);
    for (int i = 0; i < ncounters; i++) {
        vals[i] = csum(i);
    }
    GArray *order = g_array_new(FALSE, FALSE, sizeof(int));
    for (guint i = 0; i < mix_keys->len; i++) {
        MixKey *mk = g_ptr_array_index(mix_keys, i);
        if (vals[mk->idx]) {
            g_array_append_val(order, i);
        }
    }
    uint64_t *mixvals = g_new0(uint64_t, mix_keys->len);
    for (guint i = 0; i < mix_keys->len; i++) {
        mixvals[i] = vals[((MixKey *)g_ptr_array_index(mix_keys, i))->idx];
    }
    g_array_sort_with_data(order, cmp_u64_desc, mixvals);
    for (guint i = 0; i < order->len; i++) {
        MixKey *mk = g_ptr_array_index(mix_keys, g_array_index(order, int, i));
        fprintf(f, "MIX %s | %s | %s=%" PRIu64 "\n", mk->sym->region->file,
                mk->sym->name, mk->mnem, mixvals[g_array_index(order, int, i)]);
    }
    if (f != stderr) {
        fclose(f);
    }
    qemu_plugin_outs("dbtprof: report written\n");
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id,
                                           const qemu_info_t *info,
                                           int argc, char **argv)
{
    regions = g_ptr_array_new();
    mix = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
    mix_keys = g_ptr_array_new();
    for (int i = 0; i < argc; i++) {
        char **kv = g_strsplit(argv[i], "=", 2);
        if (!strcmp(kv[0], "syms") && kv[1]) {
            if (!load_syms(kv[1])) {
                fprintf(stderr, "dbtprof: cannot load %s\n", kv[1]);
                return -1;
            }
        } else if (!strcmp(kv[0], "out") && kv[1]) {
            out_path = g_strdup(kv[1]);
        } else if (!strcmp(kv[0], "mem") && kv[1]) {
            qemu_plugin_bool_parse(kv[0], kv[1], &do_mem);
        } else if (!strcmp(kv[0], "regs") && kv[1]) {
            qemu_plugin_bool_parse(kv[0], kv[1], &do_regs);
        } else if (!strcmp(kv[0], "flops") && kv[1]) {
            qemu_plugin_bool_parse(kv[0], kv[1], &do_flops);
        } else {
            fprintf(stderr, "dbtprof: bad option %s\n", argv[i]);
            return -1;
        }
        g_strfreev(kv);
    }
    if (regions->len == 0) {
        fprintf(stderr, "dbtprof: need syms=<nm file>\n");
        return -1;
    }
    sb = qemu_plugin_scoreboard_new(sizeof(Counters));
    ncounters = 1;                  /* 0 = overflow slot */
    qemu_plugin_register_vcpu_init_cb(id, vcpu_init, NULL);
    qemu_plugin_register_vcpu_tb_trans_cb(id, vcpu_tb_trans, NULL);
    qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
    return 0;
}
