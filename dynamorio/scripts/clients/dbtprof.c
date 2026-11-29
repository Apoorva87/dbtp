// SPDX-License-Identifier: MIT
/* dbtprof: evaluation client for DynamoRIO on macOS arm64 (dbtp project).
 *
 * Uses only stock DynamoRIO APIs (drmgr, drreg, drx, drwrap, drsyms):
 *  - one inline 64-bit execution counter per basic block, updated with an atomic STADD
 *    so that threads sharing a block do not lose increments
 *  - static per-block analysis: opcode histogram, FP FLOPs and bytes loaded / stored
 *    (dbtprof_analysis.h, rules from framework/docs/flop-policy.md), SME / undecoded
 *    encodings
 *  - function-entry counting with drwrap at module offsets or dlsym() names
 *  - optional Objective-C dispatch capture: drwrap pre-hook on objc_msgSend,
 *    recording Metal compute dispatch selectors and their MTLSize arguments
 *  - thread and module events, to see what DR controls
 * Results are written at exit as CSV-like lines; scripts/aggregate.py turns them
 * into per-function tables.
 *
 * Options (after -c libdbtprof.dylib):
 *   -out <path>                 output file (required)
 *   -wrap <modbase>+0x<off>=<label>   wrap a function inside a module DR knows
 *   -wrapsym <name>             wrap dlsym(RTLD_DEFAULT, name) (retried on module loads)
 *   -objc                       wrap objc_msgSend and record Metal dispatches
 *   -sme_native                 return DR_EMIT_GO_NATIVE for blocks that enter
 *                               SME streaming mode (experimental DR feature)
 *   -metal <prefix>             aggregate Metal launches and timings
 *   -count <path>               instruction profile JSON (dbtp.blocks/1)
 *   -nocount                    no per-block counters (wrap/objc only)
 */
#include "dr_api.h"
#include "drmgr.h"
#include "drreg.h"
#include "drx.h"
#include "drwrap.h"
#include "drsyms.h"
#include "metal_capture.h"
#include "dbtprof_analysis.h"
#include <dlfcn.h>
#include <mach-o/loader.h>
#include <signal.h>
#include <sys/sysctl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_WRAPS 64
#define MAX_OPS 48
#define HASH_BITS 16

typedef struct {
    uint64 offset;
    uint encoding;
} count_instr_t;

typedef struct count_module {
    app_pc base;
    char *path;
    uint id;
    char uuid[37];
    bool shared_cache;
    bool included;
    uint64 skipped_instructions;
    struct count_module *next;
} count_module_t;

typedef struct count_thread {
    thread_id_t id;
    struct count_thread *next;
} count_thread_t;

typedef struct _bbrec_t {
    app_pc start;
    uint64 count; /* updated inline by instrumentation */
    uint ninstr;
    uint nops;
    ushort op[MAX_OPS];
    ushort opn[MAX_OPS];
    uint other_ops; /* instructions whose opcode did not fit in op[] */
    uint flops64, flops32, flops16;
    uint fp_arith_instrs;
    uint ld_bytes, st_bytes;
    uint loads, stores;
    uint sme_instrs, xx_instrs;
    bool enters_streaming;
    count_module_t *module;
    count_instr_t *instructions;
    struct _bbrec_t *next;
} bbrec_t;

typedef struct {
    char mod[256];
    uint64 offs;
    char sym[256];
    char label[128];
    app_pc addr;
    bool done;
    uint64 calls;
} wrap_t;

static file_t outf = INVALID_FILE;
static file_t count_file = INVALID_FILE;
static const char *count_path;
static count_module_t *count_modules;
static count_thread_t *count_threads;
static uint count_module_id;
static bool signal_registered;
static const char *client_path;
static uint64 unmapped_instructions;
static volatile int64 count_signals, count_faults;
static char out_path[512];
static const char *metal_prefix;
static bool metal_started;
static void *lock;
static bbrec_t *table[1 << HASH_BITS];
static uint64 num_recs;
static wrap_t wraps[MAX_WRAPS];
static int num_wraps;
static bool opt_objc, opt_sme_native, opt_nocount;
static int threads_seen, threads_live_max, threads_live;
static uint64 go_native_blocks;

/* Objective-C capture. */
#define MAX_SELS 4096
typedef struct {
    app_pc sel;
    int kind; /* 0 = other, 1 = dispatchThreadgroups, 2 = dispatchThreads, 3 = setPSO,
               * 4 = commit, 5 = computeCommandEncoder, 6 = endEncoding */
    uint64 calls;
} selrec_t;
static selrec_t sels[MAX_SELS];
static int num_sels;
static uint64 objc_calls;
static app_pc objc_msgSend_addr;
#define MAX_DISPATCH 4096
typedef struct {
    int kind;
    uint64 grid[3], tg[3];
    app_pc encoder, pso, retaddr;
    uint tid;
} dispatch_t;
static dispatch_t dispatches[MAX_DISPATCH];
static uint64 num_dispatch;

static void
out(const char *fmt, ...)
{
    char buf[2048];
    va_list ap, again;
    va_start(ap, fmt);
    va_copy(again, ap);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n >= (int)sizeof(buf)) {
        /* Long symbol names: never cut a row. */
        char *big = dr_global_alloc(n + 1);
        vsnprintf(big, n + 1, fmt, again);
        dr_write_file(outf, big, n);
        dr_global_free(big, n + 1);
    } else if (n > 0)
        dr_write_file(outf, buf, n);
    va_end(again);
}

/* ---------- static analysis of one application instruction ---------- */

static uint
raw_word(instr_t *in)
{
    uint w = 0;
    dr_safe_read(instr_get_app_pc(in), 4, &w, NULL);
    return w;
}

static void
analyze_instr(bbrec_t *r, instr_t *in)
{
    int opc = instr_get_opcode(in);
    r->ninstr++;
    int i;
    for (i = 0; i < (int)r->nops; i++) {
        if (r->op[i] == opc) {
            r->opn[i]++;
            break;
        }
    }
    if (i == (int)r->nops) {
        if (r->nops < MAX_OPS) {
            r->op[r->nops] = (ushort)opc;
            r->opn[r->nops] = 1;
            r->nops++;
        } else
            r->other_ops++;
    }
    if (opc == OP_xx) {
        uint w = raw_word(in);
        r->xx_instrs++;
        /* A64 top-level: bit31=1 and op1 (bits 28:25)=0000 is the SME space. */
        if ((w >> 31) == 1 && ((w >> 25) & 0xf) == 0)
            r->sme_instrs++;
        /* SMSTART / SMSTART SM, or MSR SVCR, Xt */
        if (w == 0xd503477f || w == 0xd503437f || (w & 0xffffffe0) == 0xd51b4240) {
            r->enters_streaming = true;
            r->sme_instrs++;
        }
        if (w == 0xd503467f || w == 0xd503427f || w == 0xd503457f || w == 0xd503447f)
            r->sme_instrs++; /* smstop / smstart za / smstop za */
    }
    dbtp_cost_t cost;
    dbtp_analyze(in, opc == OP_xx ? raw_word(in) : 0, &cost);
    r->flops64 += cost.flops64;
    r->flops32 += cost.flops32;
    r->flops16 += cost.flops16;
    r->fp_arith_instrs += cost.fp_arith;
    r->ld_bytes += cost.ld_bytes;
    r->st_bytes += cost.st_bytes;
    r->loads += cost.loads;
    r->stores += cost.stores;
}

/* Stable header prefix and text record from Apple's dyld_cache_format.h.
 * https://github.com/apple-oss-distributions/dyld/blob/main/include/mach-o/dyld_cache_format.h
 */
typedef struct {
    char magic[16];
    uint mapping_offset, mapping_count, images_offset_old, images_count_old;
    uint64 dyld_base, signature_offset, signature_size, slide_offset, slide_size;
    uint64 local_symbols_offset, local_symbols_size;
    byte uuid[16];
    uint64 cache_type;
    uint branch_pools_offset, branch_pools_count;
    uint64 accelerator_address, accelerator_size, image_text_offset, image_text_count;
} cache_header_t;

typedef struct {
    byte uuid[16];
    uint64 address;
    uint size, path_offset;
} cache_text_t;

static app_pc cache_base;
static uint64 cache_preferred_base, cache_first_mapping_size;
static cache_text_t *cache_text;
static size_t cache_text_count;
static char cache_uuid[37], os_build[64];

static void
format_uuid(char result[37], const byte uuid[16])
{
    static const char digits[] = "0123456789abcdef";
    unsigned pos = 0;
    for (unsigned i = 0; i < 16; i++) {
        if (i == 4 || i == 6 || i == 8 || i == 10)
            result[pos++] = '-';
        result[pos++] = digits[uuid[i] >> 4];
        result[pos++] = digits[uuid[i] & 15];
    }
    result[pos] = 0;
}

extern int __shared_region_check_np(uint64 *base);

static void
init_cache_index(void)
{
    uint64 address = 0;
    size_t os_build_size = sizeof(os_build);
    cache_header_t header;
    struct {
        uint64 address, size, offset;
    } mapping;
    /* The runtime cache may be slid. Ask the kernel for this process's mapping. */
    if (__shared_region_check_np(&address) != 0 || address == 0)
        return;
    app_pc base = (app_pc)(ptr_uint_t)address;
    if (!dr_safe_read(base, sizeof(header), &header, NULL) ||
        memcmp(header.magic, "dyld_v1  arm64", 14) != 0 ||
        header.mapping_offset < sizeof(header) || header.mapping_offset > 4096 ||
        header.mapping_count == 0 ||
        !dr_safe_read(base + header.mapping_offset, sizeof(mapping), &mapping, NULL) ||
        mapping.offset != 0 || header.image_text_offset > mapping.size ||
        header.image_text_count == 0 || header.image_text_count > 65536 ||
        header.image_text_count > (mapping.size - header.image_text_offset) / sizeof(cache_text_t) ||
        sysctlbyname("kern.osversion", os_build, &os_build_size, NULL, 0) != 0)
        return;

    size_t bytes = header.image_text_count * sizeof(cache_text_t);
    cache_text_t *text = dr_global_alloc(bytes);
    if (!dr_safe_read(base + header.image_text_offset, bytes, text, NULL)) {
        dr_global_free(text, bytes);
        return;
    }
    for (size_t i = 0; i < header.image_text_count; i++) {
        if (text[i].address < mapping.address || text[i].size == 0 ||
            text[i].address + text[i].size < text[i].address ||
            (i > 0 && text[i - 1].address + text[i - 1].size > text[i].address)) {
            dr_global_free(text, bytes);
            return;
        }
    }
    cache_base = base;
    cache_preferred_base = mapping.address;
    cache_first_mapping_size = mapping.size;
    cache_text = text;
    cache_text_count = header.image_text_count;
    format_uuid(cache_uuid, header.uuid);
}

static const cache_text_t *
cache_image(app_pc pc)
{
    if (cache_text_count == 0 || (ptr_uint_t)pc < (ptr_uint_t)cache_base)
        return NULL;
    uint64 address = (ptr_uint_t)pc - (ptr_uint_t)cache_base + cache_preferred_base;
    size_t lo = 0, hi = cache_text_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const cache_text_t *image = &cache_text[mid];
        if (address < image->address)
            hi = mid;
        else if (address - image->address >= image->size)
            lo = mid + 1;
        else
            return image;
    }
    return NULL;
}

/* The caller holds lock. */
static count_module_t *
intern_count_module(app_pc base, const char *path, const char *uuid, bool shared)
{
    for (count_module_t *entry = count_modules; entry != NULL; entry = entry->next) {
        if (entry->base == base && strcmp(entry->path, path) == 0 &&
            strcmp(entry->uuid, uuid) == 0)
            return entry;
    }
    count_module_t *entry = dr_global_alloc(sizeof(*entry));
    memset(entry, 0, sizeof(*entry));
    entry->base = base;
    entry->path = dr_global_alloc(strlen(path) + 1);
    memcpy(entry->path, path, strlen(path) + 1);
    memcpy(entry->uuid, uuid, strlen(uuid) + 1);
    entry->shared_cache = shared;
    entry->id = count_module_id++;
    entry->next = count_modules;
    count_modules = entry;
    return entry;
}

static count_module_t *
count_cache_module(const cache_text_t *image)
{
    char path[4096], uuid[37];
    if (image->path_offset >= cache_first_mapping_size)
        return NULL;
    size_t limit = cache_first_mapping_size - image->path_offset;
    if (limit > sizeof(path))
        limit = sizeof(path);
    if (!dr_safe_read(cache_base + image->path_offset, limit, path, NULL) ||
        path[0] != '/' || memchr(path, 0, limit) == NULL)
        return NULL;
    format_uuid(uuid, image->uuid);
    return intern_count_module(cache_base + (image->address - cache_preferred_base),
                               path, uuid, true);
}

/* The caller holds lock. Identify the image while it is still mapped. */
static count_module_t *
count_module(app_pc base, const char *path)
{
    struct mach_header_64 header;
    char uuid[37] = "";
    bool shared = false;
    if (dr_safe_read(base, sizeof(header), &header, NULL) &&
        header.magic == MH_MAGIC_64) {
        shared = (header.flags & MH_DYLIB_IN_CACHE) != 0;
        app_pc command = base + sizeof(header);
        uint remaining = header.sizeofcmds;
        for (uint i = 0; i < header.ncmds && remaining >= sizeof(struct load_command);
             i++) {
            struct load_command lc;
            if (!dr_safe_read(command, sizeof(lc), &lc, NULL) ||
                lc.cmdsize < sizeof(lc) || lc.cmdsize > remaining)
                break;
            if (lc.cmd == LC_UUID && lc.cmdsize >= sizeof(struct uuid_command)) {
                struct uuid_command uc;
                if (dr_safe_read(command, sizeof(uc), &uc, NULL)) {
                    format_uuid(uuid, uc.uuid);
                }
                break;
            }
            command += lc.cmdsize;
            remaining -= lc.cmdsize;
        }
    }
    return intern_count_module(base, path, uuid, shared);
}

static void
capture_instructions(bbrec_t *record, instr_t *first, const module_data_t *m,
                     const cache_text_t *image)
{
    size_t bytes = record->ninstr * sizeof(count_instr_t);
    record->instructions = dr_global_alloc(bytes);
    memset(record->instructions, 0, bytes);
    uint i = 0;
    for (instr_t *in = first; in != NULL; in = instr_get_next_app(in)) {
        app_pc pc = instr_get_app_pc(in);
        count_instr_t *instruction = &record->instructions[i++];
        bool in_image = pc != NULL &&
            (image != NULL ? cache_image(pc) == image : dr_module_contains_addr(m, pc));
        if (!in_image ||
            !dr_safe_read(pc, sizeof(instruction->encoding), &instruction->encoding, NULL)) {
            dr_global_free(record->instructions, bytes);
            record->instructions = NULL;
            return;
        }
        instruction->offset = pc - record->module->base;
    }
}

static void
insert_atomic_count(void *dc, instrlist_t *bb, instr_t *inst, uint64 *count)
{
    reg_id_t address, increment;
    if (drreg_reserve_register(dc, bb, inst, NULL, &address) != DRREG_SUCCESS ||
        drreg_reserve_register(dc, bb, inst, NULL, &increment) != DRREG_SUCCESS)
        dr_abort();
    instrlist_insert_mov_immed_ptrsz(dc, (ptr_int_t)count, opnd_create_reg(address),
                                    bb, inst, NULL, NULL);
    instrlist_insert_mov_immed_ptrsz(dc, 1, opnd_create_reg(increment), bb, inst,
                                    NULL, NULL);
    /* LDADD and the move instructions preserve NZCV. */
    /* Darwin DynamoRIO does not populate FEATURE_LSE for its encoder.
     * The startup check verifies host LSE support before we emit STADD Xs,[Xn]
     * (LDADD with XZR as the destination). */
    uint word = 0xf820001f | ((increment - DR_REG_X0) << 16) |
        ((address - DR_REG_X0) << 5);
    instr_t *atomic = instr_create(dc);
    instr_set_opcode(atomic, OP_xx);
    instr_allocate_raw_bits(dc, atomic, sizeof(word));
    memcpy(instr_get_raw_bits(atomic), &word, sizeof(word));
    instr_set_raw_bits_valid(atomic, true);
    instrlist_meta_preinsert(bb, inst, atomic);
    if (drreg_unreserve_register(dc, bb, inst, increment) != DRREG_SUCCESS ||
        drreg_unreserve_register(dc, bb, inst, address) != DRREG_SUCCESS)
        dr_abort();
}

static dr_signal_action_t
event_count_signal(void *dc, dr_siginfo_t *info)
{
    if (!info->blocked) {
        dr_atomic_add64_return_sum(&count_signals, 1);
        if (info->raw_mcontext_valid && (info->sig == SIGBUS || info->sig == SIGSEGV ||
                                        info->sig == SIGILL || info->sig == SIGFPE))
            dr_atomic_add64_return_sum(&count_faults, 1);
    }
    return DR_SIGNAL_DELIVER;
}

/* ---------- block events ---------- */

static dr_emit_flags_t
event_analysis(void *drcontext, void *tag, instrlist_t *bb, bool for_trace,
               bool translating, void **user_data)
{
    bbrec_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    instr_t *first = instrlist_first_app(bb);
    /* On a translating call DR re-creates the block to map a code-cache pc back to the
     * application: "All modifications to bb that were performed on the creation callback
     * must be repeated on the translating callback" (dr_events.h). So instrument it again
     * (the record lookup below finds the existing counter) and skip only global side
     * effects. */
    if (first == NULL || (count_path != NULL && for_trace)) {
        *user_data = NULL;
        return DR_EMIT_DEFAULT;
    }
    tmp.start = instr_get_app_pc(first);
    for (instr_t *in = first; in != NULL; in = instr_get_next_app(in))
        analyze_instr(&tmp, in);
    const cache_text_t *image = count_path == NULL ? NULL : cache_image(tmp.start);
    module_data_t *module = count_path == NULL || image != NULL || tmp.start == NULL ?
        NULL : dr_lookup_module(tmp.start);
    dr_mutex_lock(lock);
    if (count_path != NULL) {
        if (image != NULL)
            tmp.module = count_cache_module(image);
        else if (module != NULL && module->full_path != NULL)
            tmp.module = count_module(module->start, module->full_path);
        if (tmp.module != NULL)
            capture_instructions(&tmp, first, module, image);
        if (module != NULL)
            dr_free_module_data(module);
    }
    uint h = (uint)(((ptr_uint_t)tmp.start >> 2) & ((1 << HASH_BITS) - 1));
    bbrec_t *r;
    for (r = table[h]; r != NULL; r = r->next) {
        if (r->start == tmp.start && r->ninstr == tmp.ninstr &&
            (count_path == NULL ||
             (r->module == tmp.module &&
              ((r->instructions == NULL && tmp.instructions == NULL) ||
               (r->instructions != NULL && tmp.instructions != NULL &&
                memcmp(r->instructions, tmp.instructions,
                       tmp.ninstr * sizeof(count_instr_t)) == 0)))))
            break;
    }
    if (r == NULL) {
        r = dr_global_alloc(sizeof(*r));
        *r = tmp;
        r->next = table[h];
        table[h] = r;
        num_recs++;
    } else if (tmp.instructions != NULL) {
        dr_global_free(tmp.instructions, tmp.ninstr * sizeof(count_instr_t));
    }
    dr_mutex_unlock(lock);
    *user_data = r;
    if (opt_sme_native && tmp.enters_streaming) {
        if (!translating) {
            go_native_blocks++;
            out("gonative,%p,tid=%d\n", tmp.start, (int)dr_get_thread_id(drcontext));
        }
        return DR_EMIT_GO_NATIVE;
    }
    return DR_EMIT_DEFAULT;
}

static dr_emit_flags_t
event_insert(void *drcontext, void *tag, instrlist_t *bb, instr_t *inst, bool for_trace,
             bool translating, void *user_data)
{
    bbrec_t *r = (bbrec_t *)user_data;
    if (r == NULL || opt_nocount || !drmgr_is_first_instr(drcontext, inst))
        return DR_EMIT_DEFAULT;
    /* Always atomic. drx_insert_counter_update is a plain load/add/store on AArch64
     * (DRX_COUNTER_LOCK is not implemented there), which lost 87% of the increments of a
     * block shared by 8 threads (logs/2026-11-29-d1-mt-before.log). */
    insert_atomic_count(drcontext, bb, inst, &r->count);
    return DR_EMIT_DEFAULT;
}

/* ---------- function wrapping ---------- */

static void
wrap_pre(void *wrapcxt, void **user_data)
{
    wrap_t *w = (wrap_t *)*user_data; /* initial value is drwrap_wrap_ex user_data */
    dr_atomic_add64_return_sum((volatile int64 *)&w->calls, 1);
}

static void
try_wrap(wrap_t *w, app_pc addr)
{
    if (w->done || addr == NULL)
        return;
    w->addr = addr;
    w->done = drwrap_wrap_ex(addr, wrap_pre, NULL, w, 0);
    out("wrapinstall,%s,%s,%p,%d\n", w->label, w->sym[0] ? w->sym : w->mod, addr,
        w->done);
}

static int
classify_sel(const char *s)
{
    if (strcmp(s, "dispatchThreadgroups:threadsPerThreadgroup:") == 0)
        return 1;
    if (strcmp(s, "dispatchThreads:threadsPerThreadgroup:") == 0)
        return 2;
    if (strcmp(s, "setComputePipelineState:") == 0)
        return 3;
    if (strcmp(s, "commit") == 0)
        return 4;
    if (strncmp(s, "computeCommandEncoder", 21) == 0)
        return 5;
    if (strcmp(s, "endEncoding") == 0)
        return 6;
    return 0;
}

static app_pc last_pso_by_thread[64];

static void
objc_pre(void *wrapcxt, void **user_data)
{
    app_pc sel = (app_pc)drwrap_get_arg(wrapcxt, 1);
    dr_atomic_add64_return_sum((volatile int64 *)&objc_calls, 1);
    int kind = -1, idx = -1;
    /* Lock-free lookup first; insertion under the lock. */
    for (int i = 0; i < num_sels; i++) {
        if (sels[i].sel == sel) {
            kind = sels[i].kind;
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        char name[128];
        size_t got = 0;
        memset(name, 0, sizeof(name));
        /* A SEL is a pointer to its uniqued C-string name on Apple platforms. */
        if (!dr_safe_read(sel, sizeof(name) - 1, name, &got) && got == 0)
            return;
        name[sizeof(name) - 1] = 0;
        kind = classify_sel(name);
        dr_mutex_lock(lock);
        if (num_sels < MAX_SELS) {
            sels[num_sels].sel = sel;
            sels[num_sels].kind = kind;
            idx = num_sels;
            num_sels++;
            if (kind > 0)
                out("selector,%p,%d,%s\n", sel, kind, name);
        }
        dr_mutex_unlock(lock);
    }
    if (idx >= 0)
        dr_atomic_add64_return_sum((volatile int64 *)&sels[idx].calls, 1);
    if (kind <= 0)
        return;
    uint tid = (uint)dr_get_thread_id(drwrap_get_drcontext(wrapcxt));
    if (kind == 3) {
        last_pso_by_thread[tid % 64] = (app_pc)drwrap_get_arg(wrapcxt, 2);
        return;
    }
    if (kind == 1 || kind == 2) {
        uint64 n = dr_atomic_add64_return_sum((volatile int64 *)&num_dispatch, 1) - 1;
        if (n < MAX_DISPATCH) {
            dispatch_t *d = &dispatches[n];
            d->kind = kind;
            d->encoder = (app_pc)drwrap_get_arg(wrapcxt, 0);
            /* MTLSize (3 x NSUInteger, 24 bytes) is passed by reference on arm64. */
            dr_safe_read(drwrap_get_arg(wrapcxt, 2), sizeof(d->grid), d->grid, NULL);
            dr_safe_read(drwrap_get_arg(wrapcxt, 3), sizeof(d->tg), d->tg, NULL);
            d->pso = last_pso_by_thread[tid % 64];
            d->retaddr = drwrap_get_retaddr(wrapcxt);
            d->tid = tid;
        }
    }
}

static void
resolve_dlsym_wraps(void)
{
    for (int i = 0; i < num_wraps; i++) {
        wrap_t *w = &wraps[i];
        if (w->done || w->sym[0] == 0)
            continue;
        void *p = dlsym(RTLD_DEFAULT, w->sym);
        if (p != NULL)
            try_wrap(w, (app_pc)p);
    }
    if (metal_prefix != NULL && !metal_started) {
        metal_started = metal_capture_start(metal_prefix);
        if (metal_started)
            out("wrapinstall,objc_msgSend,metal-capture,1\n");
    }
    if (opt_objc && metal_prefix == NULL && objc_msgSend_addr == NULL) {
        void *p = dlsym(RTLD_DEFAULT, "objc_msgSend");
        if (p != NULL) {
            objc_msgSend_addr = (app_pc)p;
            bool ok = drwrap_wrap(objc_msgSend_addr, objc_pre, NULL);
            out("wrapinstall,objc_msgSend,dlsym,%p,%d\n", p, ok);
        }
    }
}

/* ---------- module and thread events ---------- */

#define MAX_MODS 1024
static struct {
    app_pc start, end;
    char path[400];
} mods[MAX_MODS];
static int num_mods;
static volatile bool exit_done;

static int
mod_index(app_pc pc)
{
    for (int i = 0; i < num_mods; i++) {
        if (pc >= mods[i].start && pc < mods[i].end)
            return i;
    }
    return -1;
}

static void
event_module_load(void *drcontext, const module_data_t *info, bool loaded)
{
    const char *name = dr_module_preferred_name(info);
    dr_mutex_lock(lock);
    if (num_mods < MAX_MODS) {
        mods[num_mods].start = info->start;
        mods[num_mods].end = info->end;
        snprintf(mods[num_mods].path, sizeof(mods[num_mods].path), "%s",
                 info->full_path ? info->full_path : "?");
        num_mods++;
    }
    dr_mutex_unlock(lock);
    out("module,load,%p,%p,%s,%s\n", info->start, info->end, name ? name : "?",
        info->full_path ? info->full_path : "?");
    for (int i = 0; i < num_wraps; i++) {
        wrap_t *w = &wraps[i];
        if (!w->done && w->mod[0] && name != NULL && strcmp(name, w->mod) == 0)
            try_wrap(w, info->start + w->offs);
    }
    resolve_dlsym_wraps();
}

static void
event_thread_init(void *drcontext)
{
    dr_mutex_lock(lock);
    if (count_path != NULL) {
        count_thread_t *thread = dr_global_alloc(sizeof(*thread));
        thread->id = dr_get_thread_id(drcontext);
        thread->next = count_threads;
        count_threads = thread;
    }
    threads_seen++;
    threads_live++;
    if (threads_live > threads_live_max)
        threads_live_max = threads_live;
    dr_mutex_unlock(lock);
}

static void
event_thread_exit(void *drcontext)
{
    dr_mutex_lock(lock);
    threads_live--;
    dr_mutex_unlock(lock);
}

static void
json_string(const char *value)
{
    dr_fprintf(count_file, "\"");
    for (const unsigned char *c = (const unsigned char *)value; *c; c++) {
        if (*c == '"' || *c == '\\')
            dr_fprintf(count_file, "\\%c", *c);
        else if (*c < 0x20)
            dr_fprintf(count_file, "\\u%04x", *c);
        else
            dr_fprintf(count_file, "%c", *c);
    }
    dr_fprintf(count_file, "\"");
}

static void
dump_count(void)
{
    for (int h = 0; h < (1 << HASH_BITS); h++) {
        for (bbrec_t *r = table[h]; r != NULL; r = r->next) {
            if (r->instructions != NULL && r->count != 0)
                r->module->included = true;
            else if (r->module != NULL)
                r->module->skipped_instructions += r->count * r->ninstr;
            else
                unmapped_instructions += r->count * r->ninstr;
        }
    }
    dr_fprintf(count_file, "{\"schema\":\"dbtp.blocks/1\",\"modules\":[");
    const char *sep = "";
    for (count_module_t *m = count_modules; m != NULL; m = m->next) {
        if (!m->included)
            continue;
        dr_fprintf(count_file, "%s{\"id\":\"m%u\",\"path\":", sep, m->id);
        json_string(m->path);
        if (m->uuid[0] != '\0')
            dr_fprintf(count_file, ",\"uuid\":\"%s\"", m->uuid);
        else
            dr_fprintf(count_file, ",\"uuid\":null");
        if (m->shared_cache && cache_uuid[0] != '\0') {
            dr_fprintf(count_file, ",\"cache_uuid\":\"%s\",\"os_build\":", cache_uuid);
            json_string(os_build);
        }
        const char *name = strrchr(m->path, '/');
        name = name == NULL ? m->path : name + 1;
        if (strcmp(m->path, client_path) == 0 || strcmp(name, "libdrpreload.dylib") == 0)
            dr_fprintf(count_file, ",\"role\":\"tool\"");
        dr_fprintf(count_file, "}");
        sep = ",";
    }
    dr_fprintf(count_file, "],\"coverage\":{\"threads\":[");
    sep = "";
    for (count_thread_t *t = count_threads; t != NULL; t = t->next) {
        dr_fprintf(count_file, "%s%llu", sep, (unsigned long long)t->id);
        sep = ",";
    }
    dr_fprintf(count_file, "],\"excluded_modules\":[");
    sep = "";
    if (unmapped_instructions != 0) {
        json_string("<unmapped application code>");
        sep = ",";
    }
    for (count_module_t *m = count_modules; m != NULL; m = m->next) {
        if (m->skipped_instructions != 0) {
            dr_fprintf(count_file, "%s", sep);
            json_string(m->path);
            sep = ",";
        }
    }
    dr_fprintf(count_file, "],\"skipped_instruction_executions\":{");
    sep = "";
    if (unmapped_instructions != 0) {
        json_string("<unmapped application code>");
        dr_fprintf(count_file, ":%llu", (unsigned long long)unmapped_instructions);
        sep = ",";
    }
    for (count_module_t *m = count_modules; m != NULL; m = m->next) {
        if (m->skipped_instructions != 0) {
            dr_fprintf(count_file, "%s", sep);
            json_string(m->path);
            dr_fprintf(count_file, ":%llu", (unsigned long long)m->skipped_instructions);
            sep = ",";
        }
    }
    dr_fprintf(count_file, "},\"start\":\"process_start\"");
    if (signal_registered)
        dr_fprintf(count_file, ",\"signals\":%lld,\"faults\":%lld",
                   (long long)count_signals, (long long)count_faults);
    else
        dr_fprintf(count_file, ",\"signals\":null,\"faults\":null");
    dr_fprintf(count_file, "},\"blocks\":[\n");
    sep = "";
    for (int h = 0; h < (1 << HASH_BITS); h++) {
        for (bbrec_t *r = table[h]; r != NULL; r = r->next) {
            if (r->count == 0 || r->instructions == NULL)
                continue;
            dr_fprintf(count_file,
                       "%s{\"module\":\"m%u\",\"offset\":%llu,\"size\":%u,"
                       "\"executions\":%llu,\"metrics\":{\"bytes_read\":%u,"
                       "\"bytes_written\":%u,\"flops\":%u},\"instructions\":[",
                       sep, r->module->id, (unsigned long long)r->instructions[0].offset,
                       r->ninstr * 4, (unsigned long long)r->count, r->ld_bytes,
                       r->st_bytes, r->flops64 + r->flops32 + r->flops16);
            for (uint i = 0; i < r->ninstr; i++)
                dr_fprintf(count_file, "%s{\"offset\":%llu,\"encoding\":\"%08x\"}",
                           i == 0 ? "" : ",", (unsigned long long)r->instructions[i].offset,
                           r->instructions[i].encoding);
            dr_fprintf(count_file, "]}");
            sep = ",\n";
        }
    }
    dr_fprintf(count_file, "\n]}\n");
    dr_close_file(count_file);
}

/* ---------- exit: dump everything ---------- */

/* Percent-encode the characters that would break a CSV field. */
static const char *
csv_field(const char *name, char **buf, size_t *size)
{
    size_t need = 3 * strlen(name) + 1;
    if (need > *size) {
        if (*buf != NULL)
            dr_global_free(*buf, *size);
        *size = need;
        *buf = dr_global_alloc(need);
    }
    char *out = *buf;
    for (const char *c = name; *c; c++) {
        if (*c == ',' || *c == '%' || *c == '\n' || *c == '\r')
            out += dr_snprintf(out, 4, "%%%02X", (unsigned char)*c);
        else
            *out++ = *c;
    }
    *out = 0;
    return *buf;
}

static void
dump(bool native)
{
    if (exit_done)
        return;
    exit_done = true;
    out("summary,native_dump=%d,", native);
    out("threads_seen=%d,threads_live_max=%d,bb_records=%llu,"
        "go_native_blocks=%llu,objc_calls=%llu,dispatches=%llu\n",
        threads_seen, threads_live_max, (unsigned long long)num_recs,
        (unsigned long long)go_native_blocks, (unsigned long long)objc_calls,
        (unsigned long long)num_dispatch);
    for (int i = 0; i < num_wraps; i++) {
        out("wrap,%s,%p,%d,%llu\n", wraps[i].label, wraps[i].addr, wraps[i].done,
            (unsigned long long)wraps[i].calls);
    }
    for (int i = 0; i < num_sels; i++) {
        if (sels[i].kind > 0)
            out("selcount,%p,%d,%llu\n", sels[i].sel, sels[i].kind,
                (unsigned long long)sels[i].calls);
    }
    for (uint64 i = 0; i < num_dispatch && i < MAX_DISPATCH; i++) {
        dispatch_t *d = &dispatches[i];
        out("dispatch,%llu,%d,%llu,%llu,%llu,%llu,%llu,%llu,%p,%p,%p,%u\n",
            (unsigned long long)i, d->kind, d->grid[0], d->grid[1], d->grid[2], d->tg[0],
            d->tg[1], d->tg[2], d->encoder, d->pso, d->retaddr, d->tid);
    }
    /* Blocks: start,module,offset,symbol,symoff,count,ninstr,flops64,flops32,flops16,
     * fp_instrs,ld_bytes,st_bytes,loads,stores,sme,xx,streaming,opcodes.
     * The function entry is offset - symoff; symbol is the whole drsyms name with '%', ','
     * and line breaks percent-encoded. */
    size_t name_buf_size = 0, sym_buf_size = 0;
    char *name_buf = NULL, *sym_buf = NULL; /* allocated on first use, never when native */
    for (int h = 0; h < (1 << HASH_BITS); h++) {
        for (bbrec_t *r = table[h]; r != NULL; r = r->next) {
            const char *modpath = "?";
            uint64 offs = 0;
            const char *sym = "?";
            uint64 symoff = 0;
            module_data_t *m = native ? NULL : dr_lookup_module(r->start);
            if (m == NULL) {
                int mi = mod_index(r->start);
                if (mi >= 0) {
                    modpath = mods[mi].path;
                    offs = r->start - mods[mi].start;
                }
            }
            if (m != NULL) {
                modpath = m->full_path ? m->full_path : "?";
                offs = r->start - m->start;
                drsym_info_t si;
                if (name_buf == NULL) {
                    name_buf_size = 1024;
                    name_buf = dr_global_alloc(name_buf_size);
                }
                memset(&si, 0, sizeof(si));
                si.struct_size = sizeof(si);
                si.name = name_buf;
                si.name_size = name_buf_size;
                drsym_error_t se =
                    drsym_lookup_address(modpath, offs, &si, DRSYM_DEFAULT_FLAGS);
                if ((se == DRSYM_SUCCESS || se == DRSYM_ERROR_LINE_NOT_AVAILABLE) &&
                    si.name_available_size >= name_buf_size) {
                    /* The name was cut: look it up again with room for all of it. */
                    dr_global_free(name_buf, name_buf_size);
                    name_buf_size = si.name_available_size + 1;
                    name_buf = dr_global_alloc(name_buf_size);
                    si.name = name_buf;
                    si.name_size = name_buf_size;
                    se = drsym_lookup_address(modpath, offs, &si, DRSYM_DEFAULT_FLAGS);
                }
                if (se == DRSYM_SUCCESS || se == DRSYM_ERROR_LINE_NOT_AVAILABLE) {
                    sym = csv_field(name_buf, &sym_buf, &sym_buf_size);
                    symoff = offs - si.start_offs;
                } else {
                    static char last_fail[512];
                    if (strcmp(last_fail, modpath) != 0) {
                        snprintf(last_fail, sizeof(last_fail), "%s", modpath);
                        out("drsym,fail,%s,0x%llx,err=%d\n", modpath,
                            (unsigned long long)offs, (int)se);
                    }
                }
            }
            char ops[2048];
            int pos = 0;
            ops[0] = 0;
            for (uint k = 0; k < r->nops && pos < (int)sizeof(ops) - 40; k++) {
                pos += snprintf(ops + pos, sizeof(ops) - pos, "%s%s:%u", k ? ";" : "",
                                decode_opcode_name(r->op[k]), r->opn[k]);
            }
            out("bb,%p,%s,0x%llx,%s,0x%llx,%llu,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%d,%u,%s\n",
                r->start, modpath, (unsigned long long)offs, sym,
                (unsigned long long)symoff, (unsigned long long)r->count, r->ninstr,
                r->flops64, r->flops32, r->flops16, r->fp_arith_instrs, r->ld_bytes,
                r->st_bytes, r->loads, r->stores, r->sme_instrs, r->xx_instrs,
                r->enters_streaming, r->other_ops, ops);
            if (m != NULL)
                dr_free_module_data(m);
        }
    }
    if (name_buf != NULL)
        dr_global_free(name_buf, name_buf_size);
    if (sym_buf != NULL)
        dr_global_free(sym_buf, sym_buf_size);
    dr_close_file(outf);
}

/* If a thread went native (DR_EMIT_GO_NATIVE), DR never sees the process exit and
 * the exit event does not run.  On macOS the client is loaded by dyld, so its
 * terminator still runs at native exit(): dump what was collected until then.
 */
__attribute__((destructor)) static void
native_fini(void)
{
    if (!exit_done && go_native_blocks > 0 && outf != INVALID_FILE)
        dump(true);
}

static void
event_exit(void)
{
    metal_capture_finish();
    if (count_path != NULL)
        dump_count();
    dump(false);
    drwrap_exit();
    drsym_exit();
    drx_exit();
    drreg_exit();
    drmgr_exit();
    dr_mutex_destroy(lock);
}

static void
parse_wrap(const char *spec)
{
    if (num_wraps >= MAX_WRAPS)
        return;
    wrap_t *w = &wraps[num_wraps];
    memset(w, 0, sizeof(*w));
    const char *eq = strchr(spec, '=');
    const char *plus = strstr(spec, "+0x");
    if (eq == NULL || plus == NULL || plus > eq)
        return;
    snprintf(w->mod, sizeof(w->mod), "%.*s", (int)(plus - spec), spec);
    w->offs = strtoull(plus + 1, NULL, 16);
    snprintf(w->label, sizeof(w->label), "%s", eq + 1);
    num_wraps++;
}

DR_EXPORT void
dr_client_main(client_id_t id, int argc, const char *argv[])
{
    dr_set_client_name("dbtprof (dbtp evaluation)", "");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-out") == 0 && i + 1 < argc)
            snprintf(out_path, sizeof(out_path), "%s", argv[++i]);
        else if (strcmp(argv[i], "-count") == 0 && i + 1 < argc)
            count_path = argv[++i];
        else if (strcmp(argv[i], "-wrap") == 0 && i + 1 < argc)
            parse_wrap(argv[++i]);
        else if (strcmp(argv[i], "-wrapsym") == 0 && i + 1 < argc) {
            if (num_wraps < MAX_WRAPS) {
                wrap_t *w = &wraps[num_wraps++];
                memset(w, 0, sizeof(*w));
                snprintf(w->sym, sizeof(w->sym), "%s", argv[++i]);
                snprintf(w->label, sizeof(w->label), "%s", w->sym);
            }
        } else if (strcmp(argv[i], "-objc") == 0)
            opt_objc = true;
        else if (strcmp(argv[i], "-sme_native") == 0)
            opt_sme_native = true;
        else if (strcmp(argv[i], "-metal") == 0 && i + 1 < argc)
            metal_prefix = argv[++i];
        else if (strcmp(argv[i], "-nocount") == 0)
            opt_nocount = true;
    }
    if (out_path[0] == 0)
        snprintf(out_path, sizeof(out_path), "dbtprof.%d.csv", (int)dr_get_process_id());
    outf = dr_open_file(out_path, DR_FILE_WRITE_OVERWRITE);
    DR_ASSERT(outf != INVALID_FILE);
    lock = dr_mutex_create();
    drreg_options_t ops = { sizeof(ops), 3, false };
    if (!drmgr_init() || drreg_init(&ops) != DRREG_SUCCESS || !drx_init() ||
        !drwrap_init() || drsym_init(0) != DRSYM_SUCCESS)
        DR_ASSERT(false);
    dbtp_analysis_init();
    if (!opt_nocount) {
        /* insert_atomic_count emits STADD. */
        int lse = 0;
        size_t lse_size = sizeof(lse);
        if (sysctlbyname("hw.optional.arm.FEAT_LSE", &lse, &lse_size, NULL, 0) != 0 ||
            lse != 1) {
            dr_fprintf(STDERR, "dbtprof: block counters require AArch64 LSE\n");
            dr_abort();
        }
    }
    if (count_path != NULL) {
        if (opt_nocount || opt_sme_native || opt_objc || metal_prefix != NULL ||
            strcmp(out_path, count_path) == 0) {
            dr_fprintf(STDERR, "dbtprof: -count requires CPU profiling and a separate output path\n");
            dr_abort();
        }
        uint64 elide_jmp, elide_call, traces;
        if (!dr_get_integer_option("max_elide_jmp", &elide_jmp) || elide_jmp != 0 ||
            !dr_get_integer_option("max_elide_call", &elide_call) || elide_call != 0 ||
            !dr_get_integer_option("enable_traces", &traces) || traces != 0) {
            dr_fprintf(STDERR, "dbtprof: -count requires -disable_traces "
                               "-max_elide_jmp 0 -max_elide_call 0\n");
            dr_abort();
        }
        count_file = dr_open_file(count_path, DR_FILE_WRITE_OVERWRITE);
        if (count_file == INVALID_FILE)
            dr_abort();
        client_path = dr_get_client_path(id);
        init_cache_index();
        signal_registered = drmgr_register_signal_event(event_count_signal);
    }
    drmgr_register_exit_event(event_exit);
    if (metal_prefix == NULL || !opt_nocount || opt_sme_native)
        drmgr_register_bb_instrumentation_event(event_analysis, event_insert, NULL);
    drmgr_register_module_load_event(event_module_load);
    drmgr_register_thread_init_event(event_thread_init);
    drmgr_register_thread_exit_event(event_thread_exit);
    out("start,pid=%d,objc=%d,sme_native=%d,nocount=%d,wraps=%d,counter=atomic,"
        "zva_bytes=%u\n",
        (int)dr_get_process_id(), opt_objc, opt_sme_native, opt_nocount, num_wraps,
        dbtp_zva_bytes);
    resolve_dlsym_wraps();
}
