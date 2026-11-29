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
 *   - FLOPs                   (framework/docs/flop-policy.md; classify.h.
 *                              scalar/NEON: static lanes, inline add;
 *                              SVE/SME: runtime, reads predicate registers and
 *                              the streaming vector length in a callback)
 *   - bytes loaded / stored   (memory callback, size from the meminfo), plus
 *                              the helper-written bytes below
 *
 * FEAT_MOPS CPY* and SET*, and DC ZVA and GZVA, are emulated by helpers that
 * memset or memmove host memory directly (target/arm/tcg/helper-a64.c:832,
 * 983, 1028, 1364, 1441, reached through tlb_vaddr_to_host(), which does not
 * force the slow path for plugin memory callbacks; accel/tcg/cputlb.c:1473).
 * No memory callback fires for them, so the plugin counts their bytes itself
 * (qemu/notes/2026-11-29-review-fixes.md; no upstream fix exists):
 *   - MOPS: from the size register Xn read before each P/M/E step. A step
 *     is credited all remaining bytes; the next step of the same sequence
 *     (or a re-execution after a fault or interrupt) on the same guest
 *     thread takes back what is still remaining. Threads are keyed by
 *     (TTBR0_EL1 base, TPIDR_EL0), so a migration between vCPUs is safe.
 *   - DC ZVA: zva_bytes per execution (4 << DCZID_EL0.BS; DCZID_EL0 is not
 *     visible through the register API). An execution that takes an
 *     exception (from_pc == its pc) is taken back; it runs again.
 * Memory callbacks are not registered on these instructions, so their
 * helpers' slow-path byte accesses are not counted twice.
 *
 * Arguments:
 *   syms=<file>     `nm -S -n -C --defined-only` output of a static, non-PIE
 *                   guest binary; may repeat (one region per file)
 *   out=<file>      report path on the host
 *   mem=on|off      count memory bytes (default on)
 *   flops=on|off    count FLOPs (default on)
 *   regs=on|off     log the register names the plugin can see (default off)
 *   zva_bytes=<n>   DC ZVA block size; 0 (default) = unknown, and DC ZVA
 *                   executions are reported as helper_unsized
 */
#include <ctype.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <glib.h>
#include <qemu-plugin.h>
#include "classify.h"

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define MAXC (1 << 20)              /* counters per vCPU */
typedef struct { uint64_t c[MAXC]; } Counters;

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
    int c_hld, c_hst, c_hops, c_hreexec, c_hunsized, c_undec, c_fpunc;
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
static uint64_t zva_bytes;

typedef struct { Sym *sym; char *mnem; int idx; } MixKey;

/* Register handles (same layout for every vCPU of one CPU model). */
static struct qemu_plugin_register *reg_p[16], *reg_svg, *reg_vg, *reg_svcr;
static struct qemu_plugin_register *reg_x[31], *reg_tpidr, *reg_ttbr0;
static gboolean regs_ready, mops_ready, thread_regs;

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
    s->c_hld = new_counter();
    s->c_hst = new_counter();
    s->c_hops = new_counter();
    s->c_hreexec = new_counter();
    s->c_hunsized = new_counter();
    s->c_undec = new_counter();
    s->c_fpunc = new_counter();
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

static GByteArray *read_pred(int p)
{
    if (p < 0 || p >= 16 || !reg_p[p]) {
        return NULL;
    }
    GByteArray *b = g_byte_array_new();
    if (!qemu_plugin_read_register(reg_p[p], b)) {
        g_byte_array_set_size(b, 0);  /* unreadable: no active lanes */
    }
    return b;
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
    GByteArray *b1 = read_pred(o->fi.pg1), *b2 = read_pred(o->fi.pg2);
    uint64_t f = rt_flops(&o->fi, vlbytes, b1 ? b1->data : NULL, b1 ? b1->len : 0,
                          b2 ? b2->data : NULL, b2 ? b2->len : 0);
    if (b1) {
        g_byte_array_free(b1, TRUE);
    }
    if (b2) {
        g_byte_array_free(b2, TRUE);
    }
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

/* Add delta (mod 2^64; may be a take-back) to a function's helper bytes. */
static void helper_bytes(unsigned int vcpu, Sym *s, gboolean load, uint64_t delta)
{
    uint64_t *c = vcpu_counters(vcpu);
    c[s->c_stb] += delta;
    c[s->c_hst] += delta;
    if (load) {
        c[s->c_ldb] += delta;
        c[s->c_hld] += delta;
    }
}

typedef struct {
    Sym *sym;
    uint64_t pc;
    int stage, rn;
    gboolean set, move;
} MopsOp;

typedef struct { uint64_t ttbr, tpidr; } ThreadKey;

typedef struct {
    ThreadKey key;
    gboolean valid, cpy;
    uint64_t pc, rem;
    int stage;
    Sym *sym;
} MopsState;

static GMutex mops_lock;
static GHashTable *mops_threads;    /* ThreadKey* -> MopsState* */

static guint tk_hash(gconstpointer k)
{
    const ThreadKey *t = k;
    return g_int64_hash(&t->ttbr) * 31 + g_int64_hash(&t->tpidr);
}

static gboolean tk_equal(gconstpointer a, gconstpointer b)
{
    const ThreadKey *x = a, *y = b;
    return x->ttbr == y->ttbr && x->tpidr == y->tpidr;
}

static void mops_cb(unsigned int vcpu, void *udata)
{
    MopsOp *o = udata;
    uint64_t xn = o->rn < 31 ? read_u64reg(reg_x[o->rn]) : 0;
    uint64_t r;
    if (o->stage == 0) {
        /* prologue: Xn is the requested size, clamped as do_setp/do_cpyp do */
        r = MIN(xn, o->move ? 0x007FFFFFFFFFFFFFULL : (uint64_t)INT64_MAX);
    } else {
        /* main/epilogue (option A): Xn = -remaining, or +remaining for a
         * backwards CPY */
        r = (int64_t)xn < 0 ? -xn : xn;
    }
    ThreadKey k = { .ttbr = vcpu, .tpidr = UINT64_MAX };
    if (thread_regs) {
        k.ttbr = read_u64reg(reg_ttbr0) & 0x0000fffffffffffeULL;  /* BADDR */
        k.tpidr = read_u64reg(reg_tpidr);
    }
    g_mutex_lock(&mops_lock);
    MopsState *st = g_hash_table_lookup(mops_threads, &k);
    if (!st) {
        st = g_new0(MopsState, 1);
        st->key = k;
        g_hash_table_insert(mops_threads, &st->key, st);
    }
    gboolean cont = st->valid &&
                    (o->stage == st->stage || o->stage == st->stage + 1) &&
                    o->pc == st->pc + 4 * (uint64_t)(o->stage - st->stage) &&
                    r <= st->rem;
    if (cont) {
        /* the previous step left r bytes for this one */
        helper_bytes(vcpu, st->sym, st->cpy, 0 - r);
        if (o->stage == st->stage) {
            vcpu_counters(vcpu)[o->sym->c_hreexec]++;
        }
    }
    helper_bytes(vcpu, o->sym, !o->set, r);
    vcpu_counters(vcpu)[o->sym->c_hops]++;
    st->valid = TRUE;
    st->cpy = !o->set;
    st->pc = o->pc;
    st->stage = o->stage;
    st->rem = r;
    st->sym = o->sym;
    g_mutex_unlock(&mops_lock);
}

typedef struct { Sym *sym; uint64_t pc; } ZvaOp;
typedef struct { uint64_t pc, valid; Sym *sym; } ZvaPending;
static struct qemu_plugin_scoreboard *zva_sb;

static void zva_cb(unsigned int vcpu, void *udata)
{
    ZvaOp *o = udata;
    ZvaPending *p = qemu_plugin_scoreboard_find(zva_sb, vcpu);
    helper_bytes(vcpu, o->sym, FALSE, zva_bytes);
    vcpu_counters(vcpu)[o->sym->c_hops]++;
    p->pc = o->pc;
    p->sym = o->sym;
    p->valid = 1;
}

/* An exception taken at a DC ZVA's pc means it did not complete; it runs
 * again after the handler (or the process dies). */
static void discon_cb(unsigned int vcpu, enum qemu_plugin_discon_type type,
                      uint64_t from_pc, uint64_t to_pc, void *udata)
{
    ZvaPending *p = qemu_plugin_scoreboard_find(zva_sb, vcpu);
    if (p->valid && from_pc == p->pc) {
        helper_bytes(vcpu, p->sym, FALSE, 0 - zva_bytes);
        vcpu_counters(vcpu)[p->sym->c_hreexec]++;
    }
    p->valid = 0;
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

static void inline_add(struct qemu_plugin_insn *insn, int idx, uint64_t n)
{
    qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
        insn, QEMU_PLUGIN_INLINE_ADD_U64, cu64(idx), n);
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
            inline_add(insn, s->c_calls, 1);
        }
        uint32_t op = 0;
        qemu_plugin_insn_data(insn, &op, sizeof(op));
        char *disas = qemu_plugin_insn_disas(insn);
        char *mnem = NULL;
        FpInfo fi = classify(op, disas, &mnem);
        g_free(disas);
        inline_add(insn, mix_counter(s, mnem), 1);
        inline_add(insn, s->c_insns, 1);
        if (fi.kind != K_NONE) {
            inline_add(insn, s->c_fpinsn, 1);
        }
        if (fi.vector) {
            inline_add(insn, s->c_vecinsn, 1);
        }
        if (fi.svesme) {
            inline_add(insn, s->c_svesme, 1);
        }
        if (fi.undecoded) {
            inline_add(insn, s->c_undec, 1);
        }
        if (fi.kind == K_FP_UNCOUNTED) {
            inline_add(insn, s->c_fpunc, 1);
        }
        if (do_flops && fi.kind == K_FP_STATIC && fi.flops) {
            inline_add(insn, s->c_flops[fi.prec], fi.flops);
        }
        if (do_flops && fi.kind == K_SVE_RT) {
            if (regs_ready) {
                RtOp *o = g_new0(RtOp, 1);   /* lives as long as the TB may */
                o->fi = fi;
                o->sym = s;
                qemu_plugin_register_vcpu_insn_exec_cb(
                    insn, rt_flops_cb, QEMU_PLUGIN_CB_R_REGS, o);
            } else {
                inline_add(insn, s->c_fpunc, 1);
            }
        }
        if (do_mem && fi.mem == M_NORMAL) {
            qemu_plugin_register_vcpu_mem_cb(insn, mem_cb, QEMU_PLUGIN_CB_NO_REGS,
                                             QEMU_PLUGIN_MEM_RW, s);
        } else if (do_mem && fi.mem == M_MOPS && mops_ready) {
            MopsOp *o = g_new0(MopsOp, 1);
            o->sym = s;
            o->pc = va;
            o->stage = fi.mops_stage;
            o->rn = fi.mops_rn;
            o->set = fi.mops_set;
            o->move = fi.mops_move;
            qemu_plugin_register_vcpu_insn_exec_cb(
                insn, mops_cb, QEMU_PLUGIN_CB_R_REGS, o);
        } else if (do_mem && fi.mem == M_ZVA && zva_bytes) {
            ZvaOp *o = g_new0(ZvaOp, 1);
            o->sym = s;
            o->pc = va;
            qemu_plugin_register_vcpu_insn_exec_cb(
                insn, zva_cb, QEMU_PLUGIN_CB_NO_REGS, o);
        } else if (do_mem) {
            inline_add(insn, s->c_hunsized, 1);  /* bytes unknown */
        }
        g_free(mnem);
    }
    g_mutex_unlock(&lock);
}

static void vcpu_init(unsigned int vcpu, void *ud)
{
    g_mutex_lock(&lock);
    if (!regs_ready && !mops_ready) {
        g_autoptr(GArray) regs = qemu_plugin_get_registers();
        for (guint i = 0; i < regs->len; i++) {
            qemu_plugin_reg_descriptor *rd =
                &g_array_index(regs, qemu_plugin_reg_descriptor, i);
            const char *nm = rd->name;
            if (nm[0] == 'p' && isdigit((unsigned char)nm[1])) {
                int n = atoi(nm + 1);
                if (n >= 0 && n < 16) {
                    reg_p[n] = rd->handle;
                }
            } else if (nm[0] == 'x' && isdigit((unsigned char)nm[1])) {
                int n = atoi(nm + 1);
                if (n >= 0 && n < 31) {
                    reg_x[n] = rd->handle;
                }
            } else if (!strcmp(nm, "svg")) {
                reg_svg = rd->handle;
            } else if (!strcmp(nm, "vg")) {
                reg_vg = rd->handle;
            } else if (!strcmp(nm, "svcr")) {
                reg_svcr = rd->handle;
            } else if (!strcmp(nm, "TPIDR_EL0")) {
                reg_tpidr = rd->handle;
            } else if (!strcmp(nm, "TTBR0_EL1")) {
                reg_ttbr0 = rd->handle;
            }
        }
        regs_ready = reg_p[0] && reg_svg && reg_svcr;
        mops_ready = TRUE;
        for (int n = 0; n < 31; n++) {
            mops_ready = mops_ready && reg_x[n];
        }
        thread_regs = reg_tpidr && reg_ttbr0;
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
                                  "svg %s, svcr %s, vg %s, x0-x30 %s, "
                                  "TPIDR_EL0+TTBR0_EL1 %s; zva_bytes=%" PRIu64 "\n",
                                  regs->len,
                                  reg_p[0] ? "yes" : "no", reg_svg ? "yes" : "no",
                                  reg_svcr ? "yes" : "no", reg_vg ? "yes" : "no",
                                  mops_ready ? "yes" : "no",
                                  thread_regs ? "yes" : "no", zva_bytes);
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
            " st_ops=%" PRIu64, csum(s->c_ldb), csum(s->c_stb),
            csum(s->c_ldn), csum(s->c_stn));
    fprintf(f, " helper_ld_bytes=%" PRIu64 " helper_st_bytes=%" PRIu64
            " helper_ops=%" PRIu64 " helper_reexec=%" PRIu64
            " helper_unsized=%" PRIu64 " undecoded_insns=%" PRIu64
            " fp_uncounted_insns=%" PRIu64 "\n",
            csum(s->c_hld), csum(s->c_hst), csum(s->c_hops),
            csum(s->c_hreexec), csum(s->c_hunsized), csum(s->c_undec),
            csum(s->c_fpunc));
}

static void plugin_exit(void *p)
{
    FILE *f = out_path ? fopen(out_path, "w") : NULL;
    if (!f) {
        f = stderr;
    }
    fprintf(f, "# dbtprof report; counters used=%d of %d; streaming VL seen=%"
            PRIu64 " bits; helper_mem=mops%s,zva zva_bytes=%" PRIu64
            " mops_key=%s\n", ncounters, MAXC, seen_svl_bits,
            mops_ready ? "" : "(unavailable)", zva_bytes,
            thread_regs ? "thread" : "vcpu");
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
    mops_threads = g_hash_table_new(tk_hash, tk_equal);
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
        } else if (!strcmp(kv[0], "zva_bytes") && kv[1]) {
            char *end;
            zva_bytes = g_ascii_strtoull(kv[1], &end, 10);
            if (*end || zva_bytes > 2048) {
                fprintf(stderr, "dbtprof: bad zva_bytes %s\n", kv[1]);
                return -1;
            }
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
    zva_sb = qemu_plugin_scoreboard_new(sizeof(ZvaPending));
    ncounters = 1;                  /* 0 = overflow slot */
    qemu_plugin_register_vcpu_init_cb(id, vcpu_init, NULL);
    qemu_plugin_register_vcpu_tb_trans_cb(id, vcpu_tb_trans, NULL);
    qemu_plugin_register_vcpu_discon_cb(id, QEMU_PLUGIN_DISCON_EXCEPTION,
                                        discon_cb, NULL);
    qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
    return 0;
}
