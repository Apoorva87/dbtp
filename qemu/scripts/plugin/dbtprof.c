// SPDX-License-Identifier: MIT
// Builds against QEMU's GPL-2.0-or-later plugin API. Binaries built from it fall under GPL-2.0-or-later.
/*
 * dbtprof: per-function profile for guest user code under qemu-system-aarch64.
 *
 * Built only on the public QEMU TCG plugin API (include/plugins/qemu-plugin.h).
 * For each address region (one static guest binary each, from an `nm` file):
 *   - calls per function      (arrivals at the function's first insn from
 *                              a BL/BLR or from another function; see
 *                              "calls" below)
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
 *   callpaths=<file> also write per-guest-thread call paths as JSON, schema
 *                   dbtp.callpaths/1 (framework/dbtp/callpaths-schema.md),
 *                   for the threads of every region; see "call paths" below
 *   call_events=<n> enter/exit events kept per guest thread (default
 *                   2000000); later events are counted in events_total only
 *
 * Calls (framework/dbtp/callpaths-schema.md, "Tail calls"): every vCPU keeps
 * in `last` the function of the instruction it ran last, by inline stores at
 * each TB's first instruction and wherever the function changes inside a TB;
 * BL/BLR store FN_CALL, RET stores FN_RET and a B or BL out of every region
 * FN_OUT. A function's first instruction (and start + 4 past a BTI, when a
 * TB begins there: glibc's _setjmp does B __sigsetjmp+4) has a conditional
 * callback that runs only when `last` is not that function, before `last`
 * is set to it. So a BL/BLR to the start, or a branch without link (B,
 * B.cond, CBZ/CBNZ, TBZ/TBNZ, BR, BRAA..) or fall-through from another
 * function, is one call; a branch back to the function's own entry is not,
 * and neither is a RET that lands on a start. A first instruction that faults
 * after its callback ran left `last` at its own function, so its
 * re-execution after the exception is not a second call. Without call paths
 * `last` is per vCPU: a guest thread switch between a branch and its target
 * can mis-decide that one arrival. With them, each guest thread saves `last`
 * and the discontinuity's from_pc at every discontinuity and gets `last` back
 * only when it resumes at that pc (a fault re-executes, an interrupt
 * resumes); a thread resumed anywhere else (a signal handler) arrives from
 * outside, FN_OUT.
 *
 * Call paths (only with callpaths=; nothing above changes without it):
 *   - Guest threads are keyed by (region, TTBR0_EL1 base, TPIDR_EL0), read
 *     with qemu_plugin_read_register, never by vCPU index: a guest thread
 *     moves between vCPUs. A vCPU can change guest thread only through an
 *     exception or interrupt, so the discontinuity callback forgets the
 *     vCPU's thread and the next TB of a region re-reads the key (a
 *     conditional TB callback). MSR TPIDR_EL0 (glibc sets the main thread's
 *     pointer at startup) re-keys the running thread; SVC exit/exit_group
 *     retire threads so a reused pointer starts a new one.
 *   - BL/BLR (and BLRAA..) push (callee, pc + 4); RET (RETAA/RETAB) pops back
 *     to the frame whose return address equals the target register, or
 *     counts an unmatched return. A call (above, "Calls") other than by
 *     that BL/BLR is a tail call: it replaces the top frame. The exception is
 *     an arrival from code outside every region (`last` FN_OUT, or FN_CALL
 *     for a BL/BLR whose target was not this start): when x30 is the return
 *     address kept by the last BL/BLR or B into such code (a PLT stub jumps
 *     here) or is itself outside every region (called from _init, or a signal
 *     handler entered from the kernel), it is a call (push). A node's calls
 *     are then the per-function calls counter plus BL/BLR targets that are
 *     not a symbol's start. A B out of every region (call_fini ends
 *     with B _fini) pops the top frame: its return is not seen. A B from a
 *     function into region code no sized symbol covers arrives at the
 *     region's [no symbol] function. A thread first seen inside a function
 *     (a clone child, after the syscall in __clone3) starts with a frame for
 *     that function that has no call.
 *   - Per-vCPU running totals of instructions, FLOPs and bytes are kept by
 *     the same inline adds and callbacks as the per-function counters. What
 *     accumulated since the last checkpoint is credited to the node on top of
 *     the vCPU's current guest thread at every stack change and every
 *     discontinuity. Node counts are exclusive; event icount is the thread's
 *     own instruction count.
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
#include "branch.h"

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
    int id;                         /* unique over all regions (call paths) */
    int bti;                        /* first insn is BTI: 0 unknown, 1 yes, 2 no */
    void *entry[2];                 /* FnEntry at start, at start + 4 */
    /* counter indexes */
    int c_calls, c_insns, c_tbexec, c_fpinsn, c_vecinsn, c_svesme;
    int c_flops[NPREC], c_rtflops[NPREC];
    int c_ldb, c_stb, c_ldn, c_stn;
    int c_hld, c_hst, c_hops, c_hreexec, c_hunsized, c_undec, c_fpunc;
    GHashTable *tbs;                /* vaddr -> GINT counter idx */
} Sym;

struct Region {
    char *file;
    char *module;                   /* file without ".syms": the guest binary */
    uint64_t lo, hi;
    GArray *syms;                   /* Sym*, sorted by start */
    Sym *unknown;
    int cp_threads;                 /* guest threads seen (call paths) */
};

static int nsyms;

static GPtrArray *regions;
static struct qemu_plugin_scoreboard *sb;

/* Per vCPU: the function of the instruction run last ("Calls" above). */
typedef struct { uint64_t last; } FnVcpu;
enum { FN_OUT = 0, FN_CALL = 1, FN_RET = 2, FN_BASE = 3 };   /* else sym id + FN_BASE */
static struct qemu_plugin_scoreboard *fn_sb;

static inline FnVcpu *fnv(unsigned int vcpu)
{
    return qemu_plugin_scoreboard_find(fn_sb, vcpu);
}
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
    r->module = g_str_has_suffix(r->file, ".syms")
                ? g_strndup(r->file, strlen(r->file) - 5) : g_strdup(r->file);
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
        s->id = nsyms++;
        g_array_append_val(r->syms, s);
        r->lo = MIN(r->lo, s->start);
        r->hi = MAX(r->hi, s->end);
    }
    fclose(f);
    g_array_sort(r->syms, sym_cmp);
    r->unknown = g_new0(Sym, 1);
    r->unknown->name = g_strdup("[no symbol]");
    r->unknown->region = r;
    r->unknown->id = nsyms++;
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

/* -------------------------------------------------------------- call paths */
typedef struct CpThread CpThread;

typedef struct {
    uint64_t known;                 /* 0: identify the guest thread at next TB */
    uint64_t insn, flops, ld, st;   /* running totals on this vCPU */
    uint64_t ck_insn, ck_flops, ck_ld, ck_st;   /* already credited */
    CpThread *thread;               /* guest thread running here, or NULL */
} CpVcpu;

typedef struct {
    Sym *sym;                       /* NULL for the thread root */
    int parent;
    uint64_t calls, insns, flops, ld, st;   /* exclusive */
} CpNode;

typedef struct { int node; uint64_t ret; } CpFrame;
typedef struct { int32_t kind, node; uint64_t icount; } CpEvent;
typedef struct { Region *region; uint64_t ttbr, tp; } CpKey;

struct CpThread {
    CpKey key;
    int id;                         /* 1.. in order of first sight per region */
    gboolean live;                  /* in cp_threads (not retired) */
    GArray *nodes;                  /* CpNode; 0 = root */
    GArray *stack;                  /* CpFrame */
    GArray *events;                 /* CpEvent, at most cp_limit */
    GHashTable *children;           /* parent << 32 | sym id -> node + 1 */
    uint64_t insns, events_total, unmatched;
    uint64_t expect_entry;          /* target of the BL/BLR just pushed */
    uint64_t pending_ret;           /* return address of a call out of every
                                     * region (a PLT stub, _init, the vDSO) */
    uint64_t saved_last, discon_pc; /* `last` and from_pc at the last
                                     * discontinuity on this thread */
    uint64_t outside_calls;         /* BL/BLR targets outside every region */
    uint64_t tail_calls, entries_from_outside;
    uint64_t identified, vcpu_moves;
    Sym *seed;                      /* first seen inside this function */
    int last_vcpu;
    gboolean capped;
};

enum { CP_ENTER = 0, CP_EXIT = 1 };
#define CP_NO_RETURN UINT64_MAX     /* no return address: a tail call at depth 0, a seed */
#define CP_TTBR_BADDR 0x0000fffffffffffeULL
#define CP_VA_MASK 0x0000ffffffffffffULL    /* strip a PAC: 48-bit user VAs */

static char *cp_path;
static uint64_t cp_limit = 2000000;
static struct qemu_plugin_scoreboard *cp_sb;    /* NULL: call paths off */
static gboolean cp_ready;                       /* x0-x30, TPIDR_EL0, TTBR0 */
static GMutex cp_lock;
static GHashTable *cp_threads;      /* CpKey* -> CpThread* (live threads) */
static GPtrArray *cp_all;           /* every CpThread, in creation order */
static uint64_t cp_orphan_insns;    /* counted with no guest thread (expect 0) */

static inline CpVcpu *cpv(unsigned int vcpu)
{
    return qemu_plugin_scoreboard_find(cp_sb, vcpu);
}

static guint cpkey_hash(gconstpointer p)
{
    const CpKey *k = p;
    uint64_t h = (uint64_t)(uintptr_t)k->region * 0x9E3779B97F4A7C15ULL;
    h ^= k->ttbr * 0xC2B2AE3D27D4EB4FULL;
    h ^= k->tp * 0x165667B19E3779F9ULL;
    return (guint)(h ^ (h >> 32));
}

static gboolean cpkey_equal(gconstpointer a, gconstpointer b)
{
    const CpKey *x = a, *y = b;
    return x->region == y->region && x->ttbr == y->ttbr && x->tp == y->tp;
}

static guint u64_hash(gconstpointer p)
{
    uint64_t v = (uint64_t)(uintptr_t)p * 0x9E3779B97F4A7C15ULL;
    return (guint)(v >> 32);
}

/* Register value through a per-host-thread buffer (callbacks run often). */
static uint64_t cp_reg(struct qemu_plugin_register *r)
{
    static __thread GByteArray *buf;
    uint64_t v = 0;
    if (!buf) {
        buf = g_byte_array_sized_new(16);
    }
    g_byte_array_set_size(buf, 0);
    if (r && qemu_plugin_read_register(r, buf) && buf->len) {
        memcpy(&v, buf->data, MIN(buf->len, sizeof(v)));
    }
    return v;
}

static uint64_t cp_xreg(int n)
{
    return n < 31 ? cp_reg(reg_x[n]) : 0;  /* 31 = XZR here */
}

static CpThread *cp_thread_new(CpKey k)
{
    CpThread *t = g_new0(CpThread, 1);
    t->key = k;
    t->live = TRUE;
    t->id = ++k.region->cp_threads;
    t->last_vcpu = -1;
    t->nodes = g_array_new(FALSE, FALSE, sizeof(CpNode));
    CpNode root = { .sym = NULL, .parent = -1 };
    g_array_append_val(t->nodes, root);
    t->stack = g_array_new(FALSE, FALSE, sizeof(CpFrame));
    t->events = g_array_new(FALSE, FALSE, sizeof(CpEvent));
    t->children = g_hash_table_new(u64_hash, g_direct_equal);
    g_hash_table_insert(cp_threads, &t->key, t);
    g_ptr_array_add(cp_all, t);
    return t;
}

static void cp_retire(CpThread *t)
{
    if (t->live) {
        g_hash_table_remove(cp_threads, &t->key);
        t->live = FALSE;
    }
}

static inline int cp_top(CpThread *t)
{
    return t->stack->len ? g_array_index(t->stack, CpFrame, t->stack->len - 1).node : 0;
}

/* Credit what this vCPU counted since its last checkpoint to its thread's
 * current call path. */
static void cp_flush(CpVcpu *v)
{
    uint64_t di = v->insn - v->ck_insn, df = v->flops - v->ck_flops;
    uint64_t dl = v->ld - v->ck_ld, ds = v->st - v->ck_st;
    if (!(di | df | dl | ds)) {
        return;
    }
    CpThread *t = v->thread;
    if (t) {
        CpNode *n = &g_array_index(t->nodes, CpNode, cp_top(t));
        n->insns += di;
        n->flops += df;
        n->ld += dl;
        n->st += ds;
        t->insns += di;
    } else {
        __atomic_add_fetch(&cp_orphan_insns, di, __ATOMIC_RELAXED);
    }
    v->ck_insn = v->insn;
    v->ck_flops = v->flops;
    v->ck_ld = v->ld;
    v->ck_st = v->st;
}

static void cp_event(CpThread *t, int kind, int node)
{
    t->events_total++;
    if (t->events->len < cp_limit) {
        CpEvent e = { kind, node, t->insns };
        g_array_append_val(t->events, e);
    } else {
        t->capped = TRUE;
    }
}

static void cp_push_frame(CpThread *t, Sym *s, uint64_t ret, gboolean call)
{
    int parent = cp_top(t);
    uintptr_t key = ((uintptr_t)(uint32_t)parent << 32) | (uint32_t)s->id;
    int node = GPOINTER_TO_INT(g_hash_table_lookup(t->children, (gpointer)key)) - 1;
    if (node < 0) {
        CpNode n = { .sym = s, .parent = parent };
        g_array_append_val(t->nodes, n);
        node = t->nodes->len - 1;
        g_hash_table_insert(t->children, (gpointer)key, GINT_TO_POINTER(node + 1));
    }
    if (call) {
        g_array_index(t->nodes, CpNode, node).calls++;
    }
    CpFrame f = { node, ret };
    g_array_append_val(t->stack, f);
    cp_event(t, CP_ENTER, node);
}

static void cp_push(CpThread *t, Sym *s, uint64_t ret)
{
    cp_push_frame(t, s, ret, TRUE);
}

static uint64_t cp_pop(CpThread *t)
{
    CpFrame f = g_array_index(t->stack, CpFrame, t->stack->len - 1);
    g_array_set_size(t->stack, t->stack->len - 1);
    cp_event(t, CP_EXIT, f.node);
    return f.ret;
}

/* Discontinuity (exception, interrupt): the guest may switch threads now.
 * The thread keeps `last` for a resumption at from_pc (cp_tb_cb). */
static void cp_discon(unsigned int vcpu, uint64_t from_pc)
{
    CpVcpu *v = cpv(vcpu);
    cp_flush(v);
    if (v->thread) {
        v->thread->saved_last = fnv(vcpu)->last;
        v->thread->discon_pc = from_pc;
    }
    v->thread = NULL;
    v->known = 0;
}

typedef struct {
    Sym *sym;                       /* function of the TB's first instruction */
    uint64_t va;                    /* the TB's first instruction */
    gboolean at_start;              /* the TB starts at sym->start */
} CpTb;

/* First TB of a region after a discontinuity: which guest thread runs? */
static void cp_tb_cb(unsigned int vcpu, void *udata)
{
    CpTb *tb = udata;
    CpVcpu *v = cpv(vcpu);
    CpKey k = { tb->sym->region, cp_reg(reg_ttbr0) & CP_TTBR_BADDR, cp_reg(reg_tpidr) };
    cp_flush(v);                    /* v->thread is NULL: anything is orphaned */
    g_mutex_lock(&cp_lock);
    CpThread *t = g_hash_table_lookup(cp_threads, &k);
    gboolean fresh = !t;
    if (fresh) {
        t = cp_thread_new(k);
    }
    g_mutex_unlock(&cp_lock);
    if (fresh && !tb->at_start) {
        /* a new thread inside a function (a clone child returns from the
         * syscall in __clone3): a frame for it, but no call */
        cp_push_frame(t, tb->sym, CP_NO_RETURN, FALSE);
        t->seed = tb->sym;
    }
    /* resumed where the discontinuity left (a fault re-executes, an
     * interrupt resumes): the instruction before is the thread's own; else
     * the thread arrives from outside (a signal handler, a new thread) */
    fnv(vcpu)->last = tb->va == t->discon_pc ? t->saved_last : FN_OUT;
    t->discon_pc = 0;
    t->identified++;
    if (t->last_vcpu >= 0 && t->last_vcpu != (int)vcpu) {
        t->vcpu_moves++;
    }
    t->last_vcpu = (int)vcpu;
    v->thread = t;
    v->known = 1;
}

typedef struct {
    Sym *sym;
    uint64_t addr;                  /* sym->start, or sym->start + 4 */
} FnEntry;

/* A call of s other than by the BL/BLR that pushed it: from another function
 * by a branch without link or a fall-through (a tail call: replace the top
 * frame), or from code outside every region. */
static void cp_arrive(CpVcpu *v, CpThread *t, Sym *s, uint64_t last)
{
    uint64_t pending = t->pending_ret;
    t->expect_entry = 0;
    t->pending_ret = 0;
    cp_flush(v);
    if (last == FN_OUT || last == FN_CALL) {
        uint64_t lr = cp_xreg(30) & CP_VA_MASK;
        if ((pending && lr == pending) || !find_region(lr)) {
            /* called through code outside every region (a PLT stub jumps
             * here with the BL's return address), or called from such code
             * (_init, the kernel entering a signal handler) */
            cp_push(t, s, lr);
            t->entries_from_outside++;
            return;
        }
    }
    uint64_t ret = t->stack->len ? cp_pop(t) : CP_NO_RETURN;
    cp_push(t, s, ret);
    t->tail_calls++;
}

/* Arrival at a function's entry, before its first instruction runs, when the
 * instruction run last on this vCPU is not in that function (a conditional
 * callback on `last`): one call, unless it came by RET. */
static void entry_cb(unsigned int vcpu, void *udata)
{
    FnEntry *e = udata;
    uint64_t last = fnv(vcpu)->last;
    if (last == FN_RET) {
        return;
    }
    vcpu_counters(vcpu)[e->sym->c_calls]++;
    if (!cp_sb) {
        return;
    }
    CpVcpu *v = cpv(vcpu);
    CpThread *t = v->thread;
    if (!t) {
        return;
    }
    if (t->expect_entry == e->addr) {   /* the BL/BLR just pushed it */
        t->expect_entry = 0;
        t->pending_ret = 0;
        return;
    }
    cp_arrive(v, t, e->sym, last);
}

typedef struct {
    Sym *callee;                    /* BL: static target's function */
    uint64_t target, ret;
    int reg;
    bool pac;
} CpSite;

/* BL, after its instruction count; target known at translation. */
static void cp_call_cb(unsigned int vcpu, void *udata)
{
    CpSite *c = udata;
    CpVcpu *v = cpv(vcpu);
    CpThread *t = v->thread;
    if (!t) {
        return;
    }
    cp_flush(v);
    cp_push(t, c->callee, c->ret);
    t->expect_entry = c->target;
    t->pending_ret = 0;
}

/* BL to code outside every region (a PLT stub, _init): its callee, if it is
 * ours, is pushed on arrival (entry_cb). */
static void cp_call_out_cb(unsigned int vcpu, void *udata)
{
    CpSite *c = udata;
    CpThread *t = cpv(vcpu)->thread;
    if (!t) {
        return;
    }
    t->outside_calls++;
    t->expect_entry = 0;
    t->pending_ret = c->ret;
}

/* B to code outside every region (call_fini ends with B _fini): the top
 * frame's code goes on where nothing is counted and returns to its caller,
 * unseen. Pop it now; keep its return address pending in case the outside
 * code jumps on into one of our functions (a PLT stub). */
static void cp_jump_out_cb(unsigned int vcpu, void *udata)
{
    CpVcpu *v = cpv(vcpu);
    CpThread *t = v->thread;
    if (!t) {
        return;
    }
    t->outside_calls++;
    t->expect_entry = 0;
    t->pending_ret = 0;
    if (t->stack->len) {
        cp_flush(v);
        t->pending_ret = cp_pop(t);
    }
}

/* B from a function into region code no sized symbol covers (_fini in a
 * C++ binary): an arrival at the region's [no symbol] function. */
static void cp_jump_unknown_cb(unsigned int vcpu, void *udata)
{
    CpVcpu *v = cpv(vcpu);
    CpThread *t = v->thread;
    if (t) {
        cp_arrive(v, t, udata, fnv(vcpu)->last);
    }
}

/* BLR and BLRAA..: target from the register. */
static void cp_callr_cb(unsigned int vcpu, void *udata)
{
    CpSite *c = udata;
    CpVcpu *v = cpv(vcpu);
    CpThread *t = v->thread;
    if (!t) {
        return;
    }
    uint64_t target = cp_xreg(c->reg);
    if (c->pac) {
        target &= CP_VA_MASK;
    }
    Region *r = find_region(target);
    if (!r) {                       /* e.g. the vDSO: nothing there is counted */
        t->outside_calls++;
        t->expect_entry = 0;
        t->pending_ret = c->ret;
        return;
    }
    cp_flush(v);
    cp_push(t, find_sym(r, target), c->ret);
    t->expect_entry = target;
    t->pending_ret = 0;
}

/* RET, RETAA, RETAB: pop back to the frame that returns to the target. */
static void cp_ret_cb(unsigned int vcpu, void *udata)
{
    CpSite *c = udata;
    CpVcpu *v = cpv(vcpu);
    CpThread *t = v->thread;
    if (!t) {
        return;
    }
    uint64_t target = cp_xreg(c->reg);
    if (c->pac) {
        target &= CP_VA_MASK;
    }
    t->expect_entry = 0;
    t->pending_ret = 0;
    for (int i = (int)t->stack->len - 1; i >= 0; i--) {
        if (g_array_index(t->stack, CpFrame, i).ret == target) {
            cp_flush(v);
            while ((int)t->stack->len > i) {
                cp_pop(t);
            }
            return;
        }
    }
    t->unmatched++;
}

/* MSR TPIDR_EL0, Xt: the running thread gets a new key. */
static void cp_settp_cb(unsigned int vcpu, void *udata)
{
    CpThread *t = cpv(vcpu)->thread;
    if (!t) {
        return;
    }
    uint64_t tp = cp_xreg(GPOINTER_TO_INT(udata));
    g_mutex_lock(&cp_lock);
    if (t->live && t->key.tp != tp) {
        g_hash_table_remove(cp_threads, &t->key);
        t->key.tp = tp;
        CpThread *old = g_hash_table_lookup(cp_threads, &t->key);
        if (old) {
            old->live = FALSE;      /* a dead thread's pointer, reused */
        }
        g_hash_table_replace(cp_threads, &t->key, t);
    }
    g_mutex_unlock(&cp_lock);
}

/* SVC: exit (93) retires the thread, exit_group (94) its whole process
 * (Linux asm-generic syscall numbers, x8). */
static void cp_svc_cb(unsigned int vcpu, void *udata)
{
    CpThread *t = cpv(vcpu)->thread;
    if (!t) {
        return;
    }
    uint64_t nr = cp_xreg(8);
    if (nr != 93 && nr != 94) {
        return;
    }
    g_mutex_lock(&cp_lock);
    if (nr == 93) {
        cp_retire(t);
    } else {
        for (guint i = 0; i < cp_all->len; i++) {
            CpThread *o = g_ptr_array_index(cp_all, i);
            if (o->key.region == t->key.region && o->key.ttbr == t->key.ttbr) {
                cp_retire(o);
            }
        }
    }
    g_mutex_unlock(&cp_lock);
}

/* Translation: TB-level identification callback. */
static void cp_trans_tb(struct qemu_plugin_tb *tb, Sym *s, uint64_t tbva)
{
    CpTb *c = g_new0(CpTb, 1);      /* lives as long as the TB may */
    c->sym = s;
    c->va = tbva;
    c->at_start = tbva == s->start;
    qemu_plugin_register_vcpu_tb_exec_cond_cb(
        tb, cp_tb_cb, QEMU_PLUGIN_CB_R_REGS, QEMU_PLUGIN_COND_EQ,
        qemu_plugin_scoreboard_u64_in_struct(cp_sb, CpVcpu, known), 0, c);
}

static void fn_store(struct qemu_plugin_insn *insn, uint64_t value)
{
    qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
        insn, QEMU_PLUGIN_INLINE_STORE_U64,
        qemu_plugin_scoreboard_u64_in_struct(fn_sb, FnVcpu, last), value);
}

/* Translation: the arrival callback, registered before the instruction's
 * counts and before `last` is set to s. start + 4 counts only as the first
 * instruction of a TB (a jump landed there) and only after a BTI at start. */
static void fn_trans_entry(struct qemu_plugin_insn *insn, Sym *s, uint64_t va,
                           uint32_t op, gboolean first, gboolean cp)
{
    int which;
    if (va == s->start) {
        s->bti = branch_is_bti(op) ? 1 : 2;
        which = 0;
    } else if (va == s->start + 4 && first) {
        if (!s->bti) {
            static __thread GByteArray *buf;
            uint32_t w;
            if (!buf) {
                buf = g_byte_array_sized_new(4);
            }
            if (qemu_plugin_read_memory_vaddr(s->start, buf, 4) && buf->len == 4) {
                memcpy(&w, buf->data, 4);
                s->bti = branch_is_bti(w) ? 1 : 2;
            }
        }
        if (s->bti != 1) {
            return;
        }
        which = 1;
    } else {
        return;
    }
    if (!s->entry[which]) {
        FnEntry *e = g_new0(FnEntry, 1);
        e->sym = s;
        e->addr = va;
        s->entry[which] = e;
    }
    qemu_plugin_register_vcpu_insn_exec_cond_cb(
        insn, entry_cb, cp ? QEMU_PLUGIN_CB_R_REGS : QEMU_PLUGIN_CB_NO_REGS,
        QEMU_PLUGIN_COND_NE, qemu_plugin_scoreboard_u64_in_struct(fn_sb, FnVcpu, last),
        (uint64_t)s->id + FN_BASE, s->entry[which]);
}

/* Translation: `last` after a BL/BLR, RET, or B/BL out of every region,
 * registered after the instruction's counts. */
static void fn_trans_branch(struct qemu_plugin_insn *insn, uint64_t va, uint32_t op)
{
    BranchInfo b = branch_decode(op);
    switch (b.kind) {
    case BK_CALL_IMM:
    case BK_JUMP_IMM:
        if (!find_region(va + (uint64_t)b.off)) {
            fn_store(insn, FN_OUT);
        } else if (b.kind == BK_CALL_IMM) {
            fn_store(insn, FN_CALL);
        }
        return;
    case BK_CALL_REG:
        fn_store(insn, FN_CALL);
        return;
    case BK_RET:
        fn_store(insn, FN_RET);
        return;
    default:
        return;
    }
}

/* Translation: branch callbacks, registered after the instruction's counts. */
static void cp_trans_branch(struct qemu_plugin_insn *insn, Sym *from, uint64_t va, uint32_t op)
{
    BranchInfo b = branch_decode(op);
    CpSite *c;
    switch (b.kind) {
    case BK_CALL_IMM: {
        uint64_t target = va + (uint64_t)b.off;
        Region *tr = find_region(target);
        c = g_new0(CpSite, 1);      /* lives as long as the TB may */
        c->callee = tr ? find_sym(tr, target) : NULL;
        c->target = target;
        c->ret = va + 4;
        qemu_plugin_register_vcpu_insn_exec_cb(insn, tr ? cp_call_cb : cp_call_out_cb,
                                               QEMU_PLUGIN_CB_NO_REGS, c);
        return;
    }
    case BK_JUMP_IMM: {
        uint64_t target = va + (uint64_t)b.off;
        Region *tr = find_region(target);
        if (!tr) {
            qemu_plugin_register_vcpu_insn_exec_cb(insn, cp_jump_out_cb,
                                                   QEMU_PLUGIN_CB_NO_REGS, NULL);
        } else if (from != from->region->unknown && find_sym(tr, target) == tr->unknown) {
            qemu_plugin_register_vcpu_insn_exec_cb(insn, cp_jump_unknown_cb,
                                                   QEMU_PLUGIN_CB_R_REGS, tr->unknown);
        }
        return;
    }
    case BK_CALL_REG:
    case BK_RET:
        c = g_new0(CpSite, 1);
        c->ret = va + 4;
        c->reg = b.reg;
        c->pac = b.pac;
        qemu_plugin_register_vcpu_insn_exec_cb(
            insn, b.kind == BK_RET ? cp_ret_cb : cp_callr_cb, QEMU_PLUGIN_CB_R_REGS, c);
        return;
    case BK_SET_TP:
        qemu_plugin_register_vcpu_insn_exec_cb(insn, cp_settp_cb, QEMU_PLUGIN_CB_R_REGS,
                                               GINT_TO_POINTER(b.reg));
        return;
    case BK_SVC:
        qemu_plugin_register_vcpu_insn_exec_cb(insn, cp_svc_cb, QEMU_PLUGIN_CB_R_REGS, NULL);
        return;
    default:
        return;
    }
}

static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') {
            fputc('\\', f);
            fputc(ch, f);
        } else if (ch < 0x20) {
            fprintf(f, "\\u%04x", ch);
        } else {
            fputc(ch, f);
        }
    }
    fputc('"', f);
}

/* Write dbtp.callpaths/1. Thread objects also carry "module", "tpidr_el0",
 * "outside_calls", "tail_calls", "entries_from_outside", "identified",
 * "vcpu_moves", "open_frames" and "first_frame" for the backend. */
static void cp_write(void)
{
    for (int i = 0; i < qemu_plugin_num_vcpus(); i++) {
        cp_flush(cpv(i));
    }
    FILE *f = fopen(cp_path, "w");
    if (!f) {
        fprintf(stderr, "dbtprof: cannot write %s\n", cp_path);
        return;
    }
    GHashTable *fid = g_hash_table_new(NULL, NULL);     /* Sym* -> frame + 1 */
    GPtrArray *frames = g_ptr_array_new();
    guint nnodes = 0;
    uint64_t nevents = 0;
    for (guint ti = 0; ti < cp_all->len; ti++) {
        CpThread *t = g_ptr_array_index(cp_all, ti);
        for (guint i = 0; i < t->nodes->len; i++) {
            Sym *s = g_array_index(t->nodes, CpNode, i).sym;
            if (s && !g_hash_table_lookup(fid, s)) {
                g_ptr_array_add(frames, s);
                g_hash_table_insert(fid, s, GINT_TO_POINTER(frames->len));
            }
        }
        nnodes += t->nodes->len;
        nevents += t->events->len;
    }
    fprintf(f, "{\"schema\":\"dbtp.callpaths/1\",\"tool\":\"qemu\",\"event_limit\":%" PRIu64
            ",\n\"frames\":[", cp_limit);
    for (guint i = 0; i < frames->len; i++) {
        Sym *s = g_ptr_array_index(frames, i);
        fputs(i ? ",\n{\"name\":" : "\n{\"name\":", f);
        json_str(f, s->name);
        fputs(",\"module\":", f);
        json_str(f, s->region->module);
        fputc('}', f);
    }
    fputs("],\n\"nodes\":{", f);
    static const char *cols[] = { "parent", "frame", "calls", "instructions", "flops",
                                  "bytes_read", "bytes_written" };
    for (int col = 0; col < 7; col++) {
        fprintf(f, "%s\"%s\":[", col ? ",\n" : "", cols[col]);
        guint base = 0;
        gboolean first = TRUE;
        for (guint ti = 0; ti < cp_all->len; ti++) {
            CpThread *t = g_ptr_array_index(cp_all, ti);
            for (guint i = 0; i < t->nodes->len; i++) {
                CpNode *n = &g_array_index(t->nodes, CpNode, i);
                if (!first) {
                    fputc(',', f);
                }
                first = FALSE;
                switch (col) {
                case 0:
                    fprintf(f, "%d", n->parent < 0 ? -1 : (int)(base + n->parent));
                    break;
                case 1:
                    fprintf(f, "%d", n->sym ? GPOINTER_TO_INT(g_hash_table_lookup(fid, n->sym)) - 1 : -1);
                    break;
                case 2: fprintf(f, "%" PRIu64, n->calls); break;
                case 3: fprintf(f, "%" PRIu64, n->insns); break;
                case 4: fprintf(f, "%" PRIu64, n->flops); break;
                case 5: fprintf(f, "%" PRIu64, n->ld); break;
                default: fprintf(f, "%" PRIu64, n->st); break;
                }
            }
            base += t->nodes->len;
        }
        fputc(']', f);
    }
    fputs("},\n\"threads\":[", f);
    guint base = 0;
    for (guint ti = 0; ti < cp_all->len; ti++) {
        CpThread *t = g_ptr_array_index(cp_all, ti);
        fprintf(f, "%s{\"id\":%d,\"label\":\"guest thread %d\",\"root\":%u,"
                "\"instructions\":%" PRIu64 ",\"events\":{\"kind\":[",
                ti ? ",\n" : "\n", t->id, t->id, base, t->insns);
        for (guint i = 0; i < t->events->len; i++) {
            fprintf(f, i ? ",%d" : "%d", g_array_index(t->events, CpEvent, i).kind);
        }
        fputs("],\"node\":[", f);
        for (guint i = 0; i < t->events->len; i++) {
            fprintf(f, i ? ",%u" : "%u", base + g_array_index(t->events, CpEvent, i).node);
        }
        fputs("],\"icount\":[", f);
        for (guint i = 0; i < t->events->len; i++) {
            fprintf(f, i ? ",%" PRIu64 : "%" PRIu64, g_array_index(t->events, CpEvent, i).icount);
        }
        fprintf(f, "]},\"events_total\":%" PRIu64 ",\"capped\":%s,\"unmatched_returns\":%" PRIu64
                ",\"module\":", t->events_total, t->capped ? "true" : "false", t->unmatched);
        json_str(f, t->key.region->module);
        fprintf(f, ",\"tpidr_el0\":\"0x%" PRIx64 "\",\"outside_calls\":%" PRIu64
                ",\"tail_calls\":%" PRIu64 ",\"entries_from_outside\":%" PRIu64
                ",\"identified\":%" PRIu64 ",\"vcpu_moves\":%" PRIu64 ",\"open_frames\":%u"
                ",\"first_frame\":", t->key.tp, t->outside_calls, t->tail_calls,
                t->entries_from_outside, t->identified, t->vcpu_moves, t->stack->len);
        if (t->seed) {
            json_str(f, t->seed->name);
        } else {
            fputs("null", f);
        }
        fputc('}', f);
        base += t->nodes->len;
    }
    fputs("]}\n", f);
    fclose(f);
    char *m = g_strdup_printf("dbtprof: callpaths threads=%u nodes=%u frames=%u events=%" PRIu64
                              " orphan_insns=%" PRIu64 " event_limit=%" PRIu64 " written to %s\n",
                              cp_all->len, nnodes, frames->len, nevents, cp_orphan_insns,
                              cp_limit, cp_path);
    qemu_plugin_outs(m);
    g_free(m);
    g_ptr_array_free(frames, TRUE);
    g_hash_table_destroy(fid);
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
    if (cp_sb) {
        cpv(vcpu)->flops += f;
    }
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
        if (cp_sb) {
            cpv(vcpu)->st += sz;
        }
    } else {
        c[s->c_ldb] += sz;
        c[s->c_ldn]++;
        if (cp_sb) {
            cpv(vcpu)->ld += sz;
        }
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
    if (cp_sb) {
        CpVcpu *v = cpv(vcpu);
        v->st += delta;
        if (load) {
            v->ld += delta;
        }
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
    /* Registered for exceptions only, unless call paths are on (all types) */
    if (type == QEMU_PLUGIN_DISCON_EXCEPTION) {
        ZvaPending *p = qemu_plugin_scoreboard_find(zva_sb, vcpu);
        if (p->valid && from_pc == p->pc) {
            helper_bytes(vcpu, p->sym, FALSE, 0 - zva_bytes);
            vcpu_counters(vcpu)[p->sym->c_hreexec]++;
        }
        p->valid = 0;
    }
    if (cp_sb) {
        cp_discon(vcpu, from_pc);   /* after the take-back: same call path */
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
    gboolean cp = cp_sb && cp_ready;
    if (cp) {
        cp_trans_tb(tb, ts, tbva);  /* before every instruction callback */
    }

    size_t n = qemu_plugin_tb_n_insns(tb);
    Sym *prev = NULL;
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        uint64_t va = qemu_plugin_insn_vaddr(insn);
        Sym *s = find_sym(r, va);
        sym_alloc(s);
        uint32_t op = 0;
        qemu_plugin_insn_data(insn, &op, sizeof(op));
        if (s != r->unknown) {          /* before this instruction is counted */
            fn_trans_entry(insn, s, va, op, i == 0, cp);
        }
        if (s != prev) {                /* after the arrival callback */
            fn_store(insn, (uint64_t)s->id + FN_BASE);
            prev = s;
        }
        char *disas = qemu_plugin_insn_disas(insn);
        char *mnem = NULL;
        FpInfo fi = classify(op, disas, &mnem);
        g_free(disas);
        inline_add(insn, mix_counter(s, mnem), 1);
        inline_add(insn, s->c_insns, 1);
        if (cp) {
            qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                insn, QEMU_PLUGIN_INLINE_ADD_U64,
                qemu_plugin_scoreboard_u64_in_struct(cp_sb, CpVcpu, insn), 1);
            if (do_flops && fi.kind == K_FP_STATIC && fi.flops) {
                qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                    insn, QEMU_PLUGIN_INLINE_ADD_U64,
                    qemu_plugin_scoreboard_u64_in_struct(cp_sb, CpVcpu, flops), fi.flops);
            }
        }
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
        fn_trans_branch(insn, va, op);      /* after this instruction's counts */
        if (cp) {
            cp_trans_branch(insn, s, va, op);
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
        if (cp_sb) {
            cp_ready = mops_ready && thread_regs;
            qemu_plugin_outs(cp_ready ? "dbtprof: callpaths on, threads keyed by "
                                        "TTBR0_EL1 base + TPIDR_EL0\n"
                                      : "dbtprof: callpaths off: x0-x30, TPIDR_EL0 or "
                                        "TTBR0_EL1 not readable\n");
        }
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
    if (cp_sb && cp_ready) {
        cp_write();
    }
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
        } else if (!strcmp(kv[0], "callpaths") && kv[1] && *kv[1]) {
            cp_path = g_strdup(kv[1]);
        } else if (!strcmp(kv[0], "call_events") && kv[1]) {
            char *end;
            cp_limit = g_ascii_strtoull(kv[1], &end, 10);
            if (*end || !*kv[1] || cp_limit > INT32_MAX) {
                fprintf(stderr, "dbtprof: bad call_events %s\n", kv[1]);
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
    fn_sb = qemu_plugin_scoreboard_new(sizeof(FnVcpu));
    ncounters = 1;                  /* 0 = overflow slot */
    if (cp_path) {
        cp_sb = qemu_plugin_scoreboard_new(sizeof(CpVcpu));
        cp_threads = g_hash_table_new(cpkey_hash, cpkey_equal);
        cp_all = g_ptr_array_new();
    }
    qemu_plugin_register_vcpu_init_cb(id, vcpu_init, NULL);
    qemu_plugin_register_vcpu_tb_trans_cb(id, vcpu_tb_trans, NULL);
    qemu_plugin_register_vcpu_discon_cb(id, cp_sb ? QEMU_PLUGIN_DISCON_ALL
                                                  : QEMU_PLUGIN_DISCON_EXCEPTION,
                                        discon_cb, NULL);
    qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
    return 0;
}
