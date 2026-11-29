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
 *   -callpaths <path>           per-thread call trees and call events (dbtp.callpaths/1,
 *                               framework/dbtp/callpaths-schema.md)
 *   -call_events <n>            events kept per thread with -callpaths (default 2,000,000)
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
static const char *callpaths_path;
static uint64 call_events_limit = 2000000;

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

/* Function starts of the dyld shared cache images, read on first use. The cache has no
 * symbol table here, but each image keeps the linker's LC_FUNCTION_STARTS list (ULEB128
 * deltas from the __TEXT start, mach-o/loader.h) in the cache's __LINKEDIT, at
 * __LINKEDIT.vmaddr - __LINKEDIT.fileoff + dataoff (plus the cache slide). */
typedef struct {
    uint *offsets; /* from the image's __TEXT start, ascending */
    uint count, cap;
    bool loaded;
} cache_starts_t;
static cache_starts_t *cache_starts; /* parallel to cache_text; with -callpaths */
static void *cache_starts_lock;

static void
cache_load_starts(cache_starts_t *s, const cache_text_t *image)
{
    s->loaded = true;
    app_pc base = cache_base + (image->address - cache_preferred_base);
    struct mach_header_64 header;
    if (!dr_safe_read(base, sizeof(header), &header, NULL) || header.magic != MH_MAGIC_64)
        return;
    uint64 text_vm = 0, linkedit_vm = 0, linkedit_off = 0;
    uint data_off = 0, data_size = 0;
    bool text = false, linkedit = false;
    app_pc command = base + sizeof(header);
    uint remaining = header.sizeofcmds;
    for (uint i = 0; i < header.ncmds && remaining >= sizeof(struct load_command); i++) {
        struct load_command lc;
        if (!dr_safe_read(command, sizeof(lc), &lc, NULL) || lc.cmdsize < sizeof(lc) ||
            lc.cmdsize > remaining)
            return;
        if (lc.cmd == LC_SEGMENT_64 && lc.cmdsize >= sizeof(struct segment_command_64)) {
            struct segment_command_64 seg;
            if (!dr_safe_read(command, sizeof(seg), &seg, NULL))
                return;
            if (strncmp(seg.segname, "__TEXT", sizeof(seg.segname)) == 0) {
                text = true;
                text_vm = seg.vmaddr;
            } else if (strncmp(seg.segname, "__LINKEDIT", sizeof(seg.segname)) == 0) {
                linkedit = true;
                linkedit_vm = seg.vmaddr;
                linkedit_off = seg.fileoff;
            }
        } else if (lc.cmd == LC_FUNCTION_STARTS &&
                   lc.cmdsize >= sizeof(struct linkedit_data_command)) {
            struct linkedit_data_command data;
            if (!dr_safe_read(command, sizeof(data), &data, NULL))
                return;
            data_off = data.dataoff;
            data_size = data.datasize;
        }
        command += lc.cmdsize;
        remaining -= lc.cmdsize;
    }
    if (!text || !linkedit || data_size == 0 || text_vm != image->address ||
        data_off < linkedit_off)
        return;
    byte *data = dr_global_alloc(data_size);
    app_pc at = (app_pc)(ptr_uint_t)(linkedit_vm + (data_off - linkedit_off) +
                                     ((uint64)(ptr_uint_t)cache_base - cache_preferred_base));
    if (!dr_safe_read(at, data_size, data, NULL)) {
        dr_global_free(data, data_size);
        return;
    }
    s->cap = data_size; /* each start takes at least one byte */
    s->offsets = dr_global_alloc(s->cap * sizeof(uint));
    uint64 offset = 0;
    for (uint i = 0; i < data_size;) {
        uint64 delta = 0;
        uint shift = 0;
        byte b;
        do {
            b = data[i++];
            if (shift < 64)
                delta |= (uint64)(b & 0x7f) << shift;
            shift += 7;
        } while ((b & 0x80) != 0 && i < data_size);
        if (delta == 0)
            break;
        offset += delta;
        if (offset >= image->size)
            break;
        s->offsets[s->count++] = (uint)offset;
    }
    dr_global_free(data, data_size);
}

/* The start of the function holding pc in a shared cache image; NULL when unknown. */
static app_pc
cache_function_start(const cache_text_t *image, app_pc pc)
{
    if (cache_starts == NULL)
        return NULL;
    cache_starts_t *s = &cache_starts[image - cache_text];
    dr_mutex_lock(cache_starts_lock);
    if (!s->loaded)
        cache_load_starts(s, image);
    dr_mutex_unlock(cache_starts_lock);
    app_pc base = cache_base + (image->address - cache_preferred_base);
    uint64 offset = (uint64)(pc - base);
    uint lo = 0, hi = s->count; /* the first start above offset */
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2;
        if (s->offsets[mid] <= offset)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo == 0 ? NULL : base + s->offsets[lo - 1];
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

/* ---------- call paths (-callpaths, schema dbtp.callpaths/1) ----------
 *
 * One call stack per thread in a drmgr TLS field.
 *  - Block counts: each block adds its instructions, FLOPs and bytes to four running
 *    per-thread totals, inline (load, add, store; no atomics: the totals are private to
 *    the thread). A call-path event first moves the totals gathered since the previous
 *    event to the node on top of the stack, so node counts are exclusive and the nodes of
 *    a thread add up to its running instruction total.
 *  - Calls (BL, BLR, BLRAA...) push (callee, return address); RET pops entries until one
 *    whose return address equals the return target; no match leaves the stack alone and
 *    counts an unmatched return. A branch without link (B, B.cond, CBZ/CBNZ, TBZ/TBNZ,
 *    BR and its PAC forms) to the first instruction of a function other than the one
 *    holding the branch is a tail call and replaces the top frame (callpaths-schema.md,
 *    "Tail calls"); a branch to its own function's start is not a call. These run in clean
 *    calls at the branch; a conditional one checks at run time that it is taken.
 *  - Functions: in a module DynamoRIO reports and drsyms can read, the symbols (the
 *    per-function counts use the same drsyms names); in the dyld shared cache, which has
 *    no symbols here, each image's LC_FUNCTION_STARTS. Where neither covers the target,
 *    a branch into a different image counts as a tail call.
 *  Call trees are never capped; each thread's event list keeps call_events_limit entries.
 */
#define CP_ROOT_PARENT 0xffffffffu

typedef struct {
    uint parent; /* CP_ROOT_PARENT for the thread root */
    app_pc target;
    uint64 calls, instructions, flops, bytes_read, bytes_written;
} cp_node_t;

typedef struct {
    app_pc retaddr;
    uint node;
} cp_frame_t;

typedef struct {
    app_pc target, home, image;
    bool used, tail;
} cp_jump_t;

typedef struct cp_thread {
    /* Running totals, updated inline at the start of every block. */
    uint64 icount, flops, bytes_read, bytes_written;
    /* The totals when they were last moved to a node. */
    uint64 seen_icount, seen_flops, seen_read, seen_written;
    cp_node_t *nodes;
    uint num_nodes, cap_nodes;
    uint *child; /* open addressing over (parent, target): node index + 1, 0 = empty */
    uint cap_child;
    cp_frame_t *stack;
    uint depth, cap_stack;
    byte *ev_kind;
    uint *ev_node;
    uint64 *ev_icount;
    uint64 num_events, cap_events, events_total;
    bool capped;
    uint64 unmatched_returns, jumps_checked, cond_checked, tail_calls;
    cp_jump_t *jumps;
    uint num_jumps, cap_jumps;
    bool start_pending; /* the thread's start function has no frame yet */
    app_pc start_retaddr;
    thread_id_t id;
    uint index;
    struct cp_thread *next;
} cp_thread_t;

static int cp_tls = -1;
static cp_thread_t *cp_threads, **cp_threads_tail = &cp_threads;
static uint cp_thread_count;
/* instrumented calls, returns, direct B tail calls, BR, conditional tail calls */
static volatile int cp_sites[5];

static size_t
cp_pages(size_t bytes)
{
    size_t page = dr_page_size();
    return (bytes + page - 1) / page * page;
}

static void *
cp_resize(void *old, size_t old_bytes, size_t new_bytes)
{
    void *p = dr_raw_mem_alloc(cp_pages(new_bytes),
                               DR_MEMPROT_READ | DR_MEMPROT_WRITE, NULL);
    if (p == NULL) {
        dr_fprintf(STDERR, "dbtprof: out of memory for call paths\n");
        dr_abort();
    }
    if (old != NULL) {
        memcpy(p, old, old_bytes);
        dr_raw_mem_free(old, cp_pages(old_bytes));
    }
    return p;
}

static uint
cp_hash(uint64 a, uint64 b)
{
    uint64 h = (a * 0x9e3779b97f4a7c15ULL) ^ (b + 0x632be59bd9b4e019ULL + (a << 6));
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ULL;
    return (uint)(h ^ (h >> 32));
}

static void
cp_rehash(cp_thread_t *t, uint cap)
{
    uint *old = t->child;
    uint old_cap = t->cap_child;
    t->child = cp_resize(NULL, 0, cap * sizeof(uint)); /* raw memory is zeroed */
    t->cap_child = cap;
    for (uint i = 1; i < t->num_nodes; i++) {
        uint h = cp_hash(t->nodes[i].parent, (ptr_uint_t)t->nodes[i].target) & (cap - 1);
        while (t->child[h] != 0)
            h = (h + 1) & (cap - 1);
        t->child[h] = i + 1;
    }
    if (old != NULL)
        dr_raw_mem_free(old, cp_pages(old_cap * sizeof(uint)));
}

/* The node for target called from parent, created on first use. */
static uint
cp_child(cp_thread_t *t, uint parent, app_pc target)
{
    if ((t->num_nodes + 1) * 2 > t->cap_child)
        cp_rehash(t, t->cap_child * 2);
    uint h = cp_hash(parent, (ptr_uint_t)target) & (t->cap_child - 1);
    for (uint slot; (slot = t->child[h]) != 0; h = (h + 1) & (t->cap_child - 1)) {
        cp_node_t *n = &t->nodes[slot - 1];
        if (n->parent == parent && n->target == target)
            return slot - 1;
    }
    if (t->num_nodes == t->cap_nodes) {
        t->nodes = cp_resize(t->nodes, t->cap_nodes * sizeof(cp_node_t),
                             2 * t->cap_nodes * sizeof(cp_node_t));
        t->cap_nodes *= 2;
    }
    uint id = t->num_nodes++;
    memset(&t->nodes[id], 0, sizeof(cp_node_t));
    t->nodes[id].parent = parent;
    t->nodes[id].target = target;
    t->child[h] = id + 1;
    return id;
}

static uint
cp_top(cp_thread_t *t)
{
    return t->depth == 0 ? 0 : t->stack[t->depth - 1].node;
}

/* Move the totals gathered since the last event to the node on top of the stack. */
static void
cp_flush(cp_thread_t *t)
{
    cp_node_t *n = &t->nodes[cp_top(t)];
    n->instructions += t->icount - t->seen_icount;
    n->flops += t->flops - t->seen_flops;
    n->bytes_read += t->bytes_read - t->seen_read;
    n->bytes_written += t->bytes_written - t->seen_written;
    t->seen_icount = t->icount;
    t->seen_flops = t->flops;
    t->seen_read = t->bytes_read;
    t->seen_written = t->bytes_written;
}

static void
cp_event_at(cp_thread_t *t, byte kind, uint node, uint64 icount)
{
    t->events_total++;
    if (t->num_events >= call_events_limit) {
        t->capped = true;
        return;
    }
    if (t->num_events == t->cap_events) {
        uint64 cap = t->cap_events == 0 ? 4096 : 2 * t->cap_events;
        if (cap > call_events_limit)
            cap = call_events_limit;
        t->ev_kind = cp_resize(t->ev_kind, t->cap_events, cap);
        t->ev_node = cp_resize(t->ev_node, t->cap_events * sizeof(uint), cap * sizeof(uint));
        t->ev_icount = cp_resize(t->ev_icount, t->cap_events * sizeof(uint64),
                                 cap * sizeof(uint64));
        t->cap_events = cap;
    }
    t->ev_kind[t->num_events] = kind;
    t->ev_node[t->num_events] = node;
    t->ev_icount[t->num_events] = icount;
    t->num_events++;
}

static void
cp_event(cp_thread_t *t, byte kind, uint node)
{
    cp_event_at(t, kind, node, t->icount);
}

static cp_thread_t *
cp_self(void)
{
    return (cp_thread_t *)drmgr_get_tls_field(dr_get_current_drcontext(), cp_tls);
}

/* Remove a pointer-authentication code from a code address (XPACI, as metal_capture.c). */
static app_pc
cp_strip(app_pc address)
{
    register reg_t x0 __asm__("x0") = (reg_t)address;
    __asm__(".inst 0xdac143e0" : "+r"(x0)); /* xpaci x0 */
    return (app_pc)x0;
}

/* A key for the image holding pc: the dyld shared cache image or the module start. */
static app_pc
cp_image(app_pc pc)
{
    const cache_text_t *image = cache_image(pc);
    if (image != NULL)
        return cache_base + (image->address - cache_preferred_base);
    module_data_t *m = dr_lookup_module(pc);
    if (m == NULL)
        return NULL;
    app_pc start = m->start;
    dr_free_module_data(m);
    return start;
}

/* The start of the drsyms symbol holding pc, in a module DR reports; else NULL. */
static app_pc
cp_function_entry(app_pc pc)
{
    app_pc entry = NULL;
    if (cache_image(pc) != NULL)
        return NULL;
    module_data_t *m = dr_lookup_module(pc);
    if (m == NULL)
        return NULL;
    if (m->full_path != NULL) {
        char name[16];
        drsym_info_t si;
        memset(&si, 0, sizeof(si));
        si.struct_size = sizeof(si);
        si.name = name;
        si.name_size = sizeof(name);
        drsym_error_t se =
            drsym_lookup_address(m->full_path, pc - m->start, &si, DRSYM_DEFAULT_FLAGS);
        if (se == DRSYM_SUCCESS || se == DRSYM_ERROR_LINE_NOT_AVAILABLE)
            entry = m->start + si.start_offs;
    }
    dr_free_module_data(m);
    return entry;
}

/* The start of the function holding pc: drsyms in a module DR reports, the image's
 * LC_FUNCTION_STARTS in the dyld shared cache; NULL when neither knows. */
static app_pc
cp_function_start(app_pc pc)
{
    const cache_text_t *image = cache_image(pc);
    return image != NULL ? cache_function_start(image, pc) : cp_function_entry(pc);
}

/* The tail-call rule (callpaths-schema.md, "Tail calls"): a branch without link is a tail
 * call when its target is the first instruction of a function other than home, the
 * function holding the branch (NULL when unknown). Where no function list covers the
 * target, a branch into a different image counts as one. */
static bool
cp_is_tail(app_pc target, app_pc home, app_pc branch_image)
{
    app_pc start = cp_function_start(target);
    if (start != NULL)
        return start == target && target != home;
    return cp_image(target) != branch_image;
}

/* cp_is_tail for a direct branch at pc, looking up its function only when needed. */
static bool
cp_direct_is_tail(app_pc target, app_pc pc)
{
    app_pc start = cp_function_start(target);
    if (start != NULL)
        return start == target && cp_function_start(pc) != target;
    return cp_image(target) != cp_image(pc);
}

/* cp_is_tail for a BR target, remembered per thread. */
static bool
cp_jump_is_tail(cp_thread_t *t, app_pc target, app_pc home, app_pc image)
{
#define CP_JUMP_HASH(j) cp_hash((ptr_uint_t)(j).target, (ptr_uint_t)(j).home ^ (ptr_uint_t)(j).image)
    if ((t->num_jumps + 1) * 2 > t->cap_jumps) {
        cp_jump_t *old = t->jumps;
        uint old_cap = t->cap_jumps;
        t->cap_jumps = old_cap == 0 ? 256 : 2 * old_cap;
        t->jumps = cp_resize(NULL, 0, t->cap_jumps * sizeof(cp_jump_t));
        for (uint i = 0; i < old_cap; i++) {
            if (!old[i].used)
                continue;
            uint h = CP_JUMP_HASH(old[i]) & (t->cap_jumps - 1);
            while (t->jumps[h].used)
                h = (h + 1) & (t->cap_jumps - 1);
            t->jumps[h] = old[i];
        }
        if (old != NULL)
            dr_raw_mem_free(old, cp_pages(old_cap * sizeof(cp_jump_t)));
    }
    cp_jump_t key = { target, home, image, true, false };
    uint h = CP_JUMP_HASH(key) & (t->cap_jumps - 1);
#undef CP_JUMP_HASH
    for (; t->jumps[h].used; h = (h + 1) & (t->cap_jumps - 1)) {
        cp_jump_t *j = &t->jumps[h];
        if (j->target == target && j->home == home && j->image == image)
            return j->tail;
    }
    key.tail = cp_is_tail(target, home, image);
    t->jumps[h] = key;
    t->num_jumps++;
    return key.tail;
}

/* First event of a thread that DR started inside its start function (cp_thread_init):
 * until now no call or return ran, so the code so far belongs to the function holding
 * this branch. Open its frame from the thread's first instruction. */
static void
cp_begin(cp_thread_t *t, app_pc branch)
{
    if (!t->start_pending)
        return;
    t->start_pending = false;
    app_pc entry = cp_function_entry(branch);
    if (entry == NULL)
        return; /* no symbols (dyld shared cache): the thread root keeps the counts */
    uint node = cp_child(t, 0, entry);
    t->nodes[node].calls++;
    t->stack[0].retaddr = t->start_retaddr;
    t->stack[0].node = node;
    t->depth = 1;
    cp_event_at(t, 0, node, 0);
}

/* Clean call before BL/BLR: push (callee, return address). */
static void
cp_on_call(app_pc target, app_pc retaddr)
{
    cp_thread_t *t = cp_self();
    cp_begin(t, retaddr - 4);
    cp_flush(t);
    uint node = cp_child(t, cp_top(t), cp_strip(target));
    t->nodes[node].calls++;
    if (t->depth == t->cap_stack) {
        t->stack = cp_resize(t->stack, t->cap_stack * sizeof(cp_frame_t),
                             2 * t->cap_stack * sizeof(cp_frame_t));
        t->cap_stack *= 2;
    }
    t->stack[t->depth].retaddr = retaddr;
    t->stack[t->depth].node = node;
    t->depth++;
    cp_event(t, 0, node);
}

/* Clean call before RET: pop back to the frame that returns to target. */
static void
cp_on_return(app_pc target, app_pc branch)
{
    cp_thread_t *t = cp_self();
    cp_begin(t, branch);
    cp_flush(t);
    target = cp_strip(target);
    uint match = t->depth;
    while (match > 0 && t->stack[match - 1].retaddr != target)
        match--;
    if (match == 0) {
        t->unmatched_returns++;
        return;
    }
    while (t->depth >= match) {
        t->depth--;
        cp_event(t, 1, t->stack[t->depth].node);
    }
}

/* A tail call: the callee replaces the top frame and keeps its return address. */
static void
cp_replace(cp_thread_t *t, app_pc target)
{
    if (t->depth == 0)
        return; /* nothing to replace: the thread root keeps the counts */
    cp_frame_t *top = &t->stack[t->depth - 1];
    cp_event(t, 1, top->node);
    uint node = cp_child(t, t->nodes[top->node].parent, target);
    t->nodes[node].calls++;
    top->node = node;
    t->tail_calls++;
    cp_event(t, 0, node);
}

/* Clean call before a direct B that is a tail call (cp_direct_is_tail). */
static void
cp_on_tail(app_pc target, app_pc branch)
{
    cp_thread_t *t = cp_self();
    cp_begin(t, branch);
    cp_flush(t);
    cp_replace(t, target);
}

/* ConditionHolds() of the Arm ARM for a 4-bit condition and NZCV in bits 31..28. */
static bool
cp_condition_holds(uint cond, uint nzcv)
{
    bool n = (nzcv >> 31) & 1, z = (nzcv >> 30) & 1, c = (nzcv >> 29) & 1,
         v = (nzcv >> 28) & 1, holds;
    switch (cond >> 1) {
    case 0: holds = z; break;            /* EQ */
    case 1: holds = c; break;            /* CS */
    case 2: holds = n; break;            /* MI */
    case 3: holds = v; break;            /* VS */
    case 4: holds = c && !z; break;      /* HI */
    case 5: holds = n == v; break;       /* GE */
    case 6: holds = n == v && !z; break; /* GT */
    default: holds = true; break;        /* AL, NV */
    }
    return (cond & 1) != 0 && cond != 15 ? !holds : holds;
}

/* Clean call before a conditional branch (B.cond, CBZ/CBNZ, TBZ/TBNZ) that is a tail call
 * when taken (cp_direct_is_tail). value is the application value of the X register that
 * CBZ/CBNZ/TBZ/TBNZ test (0 for XZR and B.cond). B.cond reads NZCV from the machine
 * context: the client's inline block code (moves, LDR/ADD/STR, STADD) keeps the flags. */
static void
cp_on_cond(reg_t value, app_pc target, app_pc branch, ptr_uint_t encoding)
{
    bool taken;
    if ((encoding & 0xff000000) == 0x54000000) { /* B.cond, BC.cond */
        dr_mcontext_t mc;
        memset(&mc, 0, sizeof(mc));
        mc.size = sizeof(mc);
        mc.flags = DR_MC_CONTROL;
        if (!dr_get_mcontext(dr_get_current_drcontext(), &mc))
            dr_abort();
        taken = cp_condition_holds(encoding & 0xf, mc.xflags);
    } else if ((encoding & 0x7e000000) == 0x34000000) { /* CBZ (op 0), CBNZ (op 1) */
        if ((encoding >> 31) == 0)
            value = (uint)value; /* W register */
        taken = (value == 0) != (((encoding >> 24) & 1) != 0);
    } else { /* TBZ (op 0), TBNZ (op 1): bit b5:b40 */
        uint bit = (uint)(((encoding >> 31) << 5) | ((encoding >> 19) & 31));
        taken = ((value >> bit) & 1) == ((encoding >> 24) & 1);
    }
    cp_thread_t *t = cp_self();
    t->cond_checked++;
    if (taken)
        cp_on_tail(target, branch);
}

/* Clean call before an indirect BR: a tail call by cp_is_tail for the function home and
 * image that hold the branch. */
static void
cp_on_jump(app_pc target, app_pc home, app_pc image, app_pc branch)
{
    cp_thread_t *t = cp_self();
    cp_begin(t, branch);
    t->jumps_checked++;
    target = cp_strip(target);
    if (!cp_jump_is_tail(t, target, home, image))
        return;
    cp_flush(t);
    cp_replace(t, target);
}

/* Add amount to the 64-bit field at base+offset: ldr, add (12-bit immediates), str. */
static void
cp_insert_add(void *dc, instrlist_t *bb, instr_t *where, reg_id_t base, reg_id_t value,
              int offset, uint64 amount)
{
    if (amount == 0)
        return;
    if (amount >= (1u << 24)) {
        dr_fprintf(STDERR, "dbtprof: block total %llu does not fit two add immediates\n",
                   (unsigned long long)amount);
        dr_abort();
    }
    opnd_t field = OPND_CREATE_MEMPTR(base, offset);
    instrlist_meta_preinsert(bb, where,
                             XINST_CREATE_load(dc, opnd_create_reg(value), field));
    if ((amount & 0xfff) != 0)
        instrlist_meta_preinsert(bb, where,
                                 XINST_CREATE_add(dc, opnd_create_reg(value),
                                                  OPND_CREATE_INT((int)(amount & 0xfff))));
    if ((amount >> 12) != 0)
        instrlist_meta_preinsert(
            bb, where,
            INSTR_CREATE_add_shift(dc, opnd_create_reg(value), opnd_create_reg(value),
                                   OPND_CREATE_INT((int)(amount >> 12)), OPND_CREATE_LSL(),
                                   OPND_CREATE_INT(12)));
    instrlist_meta_preinsert(bb, where,
                             XINST_CREATE_store(dc, field, opnd_create_reg(value)));
}

/* A clean call to callee(value, extra[, extra2[, extra3]]) (nargs 2 to 4), where value is
 * the application value of the pointer-sized register operand reg. */
static void
cp_insert_reg_call(void *dc, instrlist_t *bb, instr_t *inst, void *callee, opnd_t reg,
                   uint nargs, opnd_t extra, opnd_t extra2, opnd_t extra3)
{
    if (!opnd_is_reg(reg) || reg_get_size(opnd_get_reg(reg)) != OPSZ_PTR) {
        dr_fprintf(STDERR, "dbtprof: unexpected branch register operand at %p\n",
                   instr_get_app_pc(inst));
        dr_abort();
    }
    reg_id_t swap = DR_REG_NULL;
    drreg_status_t res = drreg_restore_app_values(dc, bb, inst, reg, &swap);
    if (res != DRREG_SUCCESS && res != DRREG_ERROR_NO_APP_VALUE)
        dr_abort();
    if (swap != DR_REG_NULL)
        opnd_replace_reg(&reg, dr_get_stolen_reg(), swap);
    if (nargs == 2)
        dr_insert_clean_call_ex(dc, bb, inst, callee, 0, 2, reg, extra);
    else if (nargs == 3)
        dr_insert_clean_call_ex(dc, bb, inst, callee, 0, 3, reg, extra, extra2);
    else
        dr_insert_clean_call_ex(dc, bb, inst, callee, 0, 4, reg, extra, extra2, extra3);
    if (swap != DR_REG_NULL && drreg_unreserve_register(dc, bb, inst, swap) != DRREG_SUCCESS)
        dr_abort();
}

/* cp_insert_reg_call with the branch target register. */
static void
cp_insert_target_call(void *dc, instrlist_t *bb, instr_t *inst, void *callee,
                      uint nargs, opnd_t extra, opnd_t extra2, opnd_t extra3)
{
    cp_insert_reg_call(dc, bb, inst, callee, instr_get_target(inst), nargs, extra, extra2,
                       extra3);
}

/* At the block's last instruction: the call-path event for its branch, if any. */
static void
cp_insert_branch(void *dc, instrlist_t *bb, instr_t *inst, bool translating)
{
    /* Site counts for the summary line; a translation re-creates a block already counted. */
    int site = translating ? 0 : 1;
    app_pc pc = instr_get_app_pc(inst);
    if (pc == NULL)
        return;
    if (instr_is_call(inst)) {
        opnd_t retaddr = OPND_CREATE_INTPTR(pc + 4);
        dr_atomic_add32_return_sum(&cp_sites[0], site);
        if (instr_is_call_direct(inst) && opnd_is_pc(instr_get_target(inst)))
            dr_insert_clean_call_ex(dc, bb, inst, (void *)cp_on_call, 0, 2,
                                    OPND_CREATE_INTPTR(opnd_get_pc(instr_get_target(inst))),
                                    retaddr);
        else
            cp_insert_target_call(dc, bb, inst, (void *)cp_on_call, 2, retaddr,
                                  opnd_create_null(), opnd_create_null());
    } else if (instr_is_return(inst)) {
        dr_atomic_add32_return_sum(&cp_sites[1], site);
        cp_insert_target_call(dc, bb, inst, (void *)cp_on_return, 2,
                              OPND_CREATE_INTPTR(pc), opnd_create_null(), opnd_create_null());
    } else if (instr_is_ubr(inst) && opnd_is_pc(instr_get_target(inst))) {
        app_pc target = opnd_get_pc(instr_get_target(inst));
        if (cp_direct_is_tail(target, pc)) {
            dr_atomic_add32_return_sum(&cp_sites[2], site);
            dr_insert_clean_call_ex(dc, bb, inst, (void *)cp_on_tail, 0, 2,
                                    OPND_CREATE_INTPTR(target), OPND_CREATE_INTPTR(pc));
        }
    } else if (instr_is_cbr(inst) && opnd_is_pc(instr_get_target(inst))) {
        app_pc target = opnd_get_pc(instr_get_target(inst));
        uint encoding;
        if (!cp_direct_is_tail(target, pc))
            return;
        if (!dr_safe_read(pc, sizeof(encoding), &encoding, NULL) ||
            ((encoding & 0xff000000) != 0x54000000 && (encoding & 0x7c000000) != 0x34000000)) {
            dr_fprintf(STDERR, "dbtprof: unexpected conditional branch at %p\n", pc);
            dr_abort();
        }
        dr_atomic_add32_return_sum(&cp_sites[4], site);
        uint rt = encoding & 31;
        opnd_t args[3] = { OPND_CREATE_INTPTR(target), OPND_CREATE_INTPTR(pc),
                           OPND_CREATE_INTPTR((ptr_uint_t)encoding) };
        if ((encoding & 0xff000000) == 0x54000000 || rt == 31)
            dr_insert_clean_call_ex(dc, bb, inst, (void *)cp_on_cond, 0, 4,
                                    OPND_CREATE_INTPTR(0), args[0], args[1], args[2]);
        else
            cp_insert_reg_call(dc, bb, inst, (void *)cp_on_cond,
                               opnd_create_reg(DR_REG_X0 + rt), 4, args[0], args[1], args[2]);
    } else if (instr_is_mbr(inst)) {
        dr_atomic_add32_return_sum(&cp_sites[3], site);
        cp_insert_target_call(dc, bb, inst, (void *)cp_on_jump, 4,
                              OPND_CREATE_INTPTR(cp_function_start(pc)),
                              OPND_CREATE_INTPTR(cp_image(pc)), OPND_CREATE_INTPTR(pc));
    }
}

static void
cp_thread_init(void *drcontext)
{
    cp_thread_t *t = dr_global_alloc(sizeof(*t));
    memset(t, 0, sizeof(*t));
    t->id = dr_get_thread_id(drcontext);
    t->cap_nodes = 1024;
    t->nodes = cp_resize(NULL, 0, t->cap_nodes * sizeof(cp_node_t));
    t->num_nodes = 1; /* node 0 is the thread root */
    t->nodes[0].parent = CP_ROOT_PARENT;
    cp_rehash(t, 2048);
    t->cap_stack = 256;
    t->stack = cp_resize(NULL, 0, t->cap_stack * sizeof(cp_frame_t));
    /* DynamoRIO starts a thread made by bsdthread_create at the user thread function
     * (os.c, SYS_bsdthread_create: "we settle for intercepting bsd threads at the user
     * thread func"), after _pthread_start's native call into it, so no call event opens
     * that function's frame. The initial LR here is its return address; cp_begin opens
     * the frame at the thread's first event. The initial thread has no initial context
     * (instrument.c: "no support for init or initial thread init") and starts at its
     * root. */
    dr_mcontext_t mc;
    memset(&mc, 0, sizeof(mc));
    mc.size = sizeof(mc);
    mc.flags = DR_MC_CONTROL | DR_MC_INTEGER;
    if (dr_get_mcontext(drcontext, &mc)) {
        t->start_pending = true;
        t->start_retaddr = cp_strip((app_pc)mc.lr);
    }
    drmgr_set_tls_field(drcontext, cp_tls, t);
    dr_mutex_lock(lock);
    t->index = cp_thread_count++;
    *cp_threads_tail = t;
    cp_threads_tail = &t->next;
    dr_mutex_unlock(lock);
}

/* JSON output, buffered: the event lists can hold millions of numbers. */
static file_t cp_file = INVALID_FILE;
static char cp_buf[1 << 16];
static size_t cp_len;

static void
cp_put(const char *s, size_t n)
{
    if (cp_len + n > sizeof(cp_buf)) {
        dr_write_file(cp_file, cp_buf, cp_len);
        cp_len = 0;
    }
    if (n > sizeof(cp_buf)) {
        dr_write_file(cp_file, s, n);
        return;
    }
    memcpy(cp_buf + cp_len, s, n);
    cp_len += n;
}

static void
cp_str(const char *s)
{
    cp_put(s, strlen(s));
}

static void
cp_int(int64 value)
{
    char digits[24];
    int pos = sizeof(digits);
    bool negative = value < 0;
    uint64 v = negative ? (uint64)(-(value + 1)) + 1 : (uint64)value;
    do {
        digits[--pos] = (char)('0' + v % 10);
        v /= 10;
    } while (v != 0);
    if (negative)
        digits[--pos] = '-';
    cp_put(digits + pos, sizeof(digits) - pos);
}

static void
cp_json_string(const char *value)
{
    cp_put("\"", 1);
    for (const unsigned char *c = (const unsigned char *)value; *c; c++) {
        char esc[8];
        if (*c == '"' || *c == '\\') {
            esc[0] = '\\';
            esc[1] = (char)*c;
            cp_put(esc, 2);
        } else if (*c < 0x20) {
            dr_snprintf(esc, sizeof(esc), "\\u%04x", *c);
            cp_put(esc, 6);
        } else
            cp_put((const char *)c, 1);
    }
    cp_put("\"", 1);
}

/* name and module for a frame: drsyms in modules DR reports, else the image path. */
static void
cp_frame_label(app_pc pc, char *name, size_t name_size, char *module, size_t module_size)
{
    dr_snprintf(name, name_size, "%p", pc);
    name[name_size - 1] = 0;
    dr_snprintf(module, module_size, "?");
    const cache_text_t *image = cache_image(pc);
    if (image != NULL) {
        char path[1024];
        if (image->path_offset < cache_first_mapping_size) {
            size_t limit = cache_first_mapping_size - image->path_offset;
            if (limit > sizeof(path))
                limit = sizeof(path);
            if (dr_safe_read(cache_base + image->path_offset, limit, path, NULL) &&
                memchr(path, 0, limit) != NULL) {
                const char *base = strrchr(path, '/');
                dr_snprintf(module, module_size, "%s", base == NULL ? path : base + 1);
            }
        }
        module[module_size - 1] = 0;
        return;
    }
    module_data_t *m = dr_lookup_module(pc);
    if (m == NULL)
        return;
    if (m->full_path != NULL) {
        const char *base = strrchr(m->full_path, '/');
        dr_snprintf(module, module_size, "%s", base == NULL ? m->full_path : base + 1);
        module[module_size - 1] = 0;
        drsym_info_t si;
        memset(&si, 0, sizeof(si));
        si.struct_size = sizeof(si);
        si.name = name;
        si.name_size = name_size;
        drsym_error_t se = drsym_lookup_address(m->full_path, pc - m->start, &si,
                                                DRSYM_DEFAULT_FLAGS);
        if (se != DRSYM_SUCCESS && se != DRSYM_ERROR_LINE_NOT_AVAILABLE)
            dr_snprintf(name, name_size, "%p", pc);
        name[name_size - 1] = 0;
    }
    dr_free_module_data(m);
}

static void
cp_dump(void)
{
    /* Settle every thread: a thread still running at exit has its last totals pending. */
    uint64 total_nodes = 0, events = 0, unmatched = 0, jumps = 0, conds = 0, tails = 0;
    for (cp_thread_t *t = cp_threads; t != NULL; t = t->next) {
        cp_flush(t);
        total_nodes += t->num_nodes;
        events += t->events_total;
        unmatched += t->unmatched_returns;
        jumps += t->jumps_checked;
        conds += t->cond_checked;
        tails += t->tail_calls;
    }
    /* Intern call targets as frames. */
    uint cap = 16;
    while (cap < 2 * total_nodes)
        cap *= 2;
    app_pc *keys = cp_resize(NULL, 0, cap * sizeof(app_pc));
    uint *ids = cp_resize(NULL, 0, cap * sizeof(uint));
    app_pc *frames = cp_resize(NULL, 0, (total_nodes + 1) * sizeof(app_pc));
    uint num_frames = 0;
    for (cp_thread_t *t = cp_threads; t != NULL; t = t->next) {
        for (uint i = 1; i < t->num_nodes; i++) {
            app_pc pc = t->nodes[i].target;
            uint h = cp_hash((ptr_uint_t)pc, 0) & (cap - 1);
            while (keys[h] != NULL && keys[h] != pc)
                h = (h + 1) & (cap - 1);
            if (keys[h] == NULL) {
                keys[h] = pc;
                ids[h] = num_frames;
                frames[num_frames++] = pc;
            }
        }
    }
#define CP_FRAME_OF(pc, out_id)                                    \
    do {                                                           \
        uint h_ = cp_hash((ptr_uint_t)(pc), 0) & (cap - 1);        \
        while (keys[h_] != (pc))                                   \
            h_ = (h_ + 1) & (cap - 1);                             \
        out_id = ids[h_];                                          \
    } while (0)

    cp_str("{\"schema\":\"dbtp.callpaths/1\",\"tool\":\"dynamorio\",\"event_limit\":");
    cp_int((int64)call_events_limit);
    cp_str(",\"frames\":[");
    for (uint f = 0; f < num_frames; f++) {
        char name[1024], module[512];
        cp_frame_label(frames[f], name, sizeof(name), module, sizeof(module));
        cp_str(f == 0 ? "{\"name\":" : ",{\"name\":");
        cp_json_string(name);
        cp_str(",\"module\":");
        cp_json_string(module);
        cp_str("}");
    }
    /* Call target of each frame: the backend names frames from the block at this
     * address, exactly as it names the per-function counts. */
    cp_str("],\"frame_pcs\":[");
    for (uint f = 0; f < num_frames; f++) {
        if (f > 0)
            cp_put(",", 1);
        cp_int((int64)(ptr_uint_t)frames[f]);
    }
    cp_str("],\"nodes\":{");
    static const char *const columns[] = { "parent",       "frame", "calls",
                                           "instructions", "flops", "bytes_read",
                                           "bytes_written" };
    for (int c = 0; c < 7; c++) {
        cp_str(c == 0 ? "\"" : "],\"");
        cp_str(columns[c]);
        cp_str("\":[");
        uint base = 0;
        bool first = true;
        for (cp_thread_t *t = cp_threads; t != NULL; t = t->next) {
            for (uint i = 0; i < t->num_nodes; i++) {
                cp_node_t *n = &t->nodes[i];
                int64 v = 0;
                switch (c) {
                case 0: v = i == 0 ? -1 : (int64)(base + n->parent); break;
                case 1:
                    if (i == 0)
                        v = -1;
                    else {
                        uint id;
                        CP_FRAME_OF(n->target, id);
                        v = id;
                    }
                    break;
                case 2: v = (int64)n->calls; break;
                case 3: v = (int64)n->instructions; break;
                case 4: v = (int64)n->flops; break;
                case 5: v = (int64)n->bytes_read; break;
                default: v = (int64)n->bytes_written; break;
                }
                if (!first)
                    cp_put(",", 1);
                first = false;
                cp_int(v);
            }
            base += t->num_nodes;
        }
    }
    cp_str("]},\"threads\":[");
    uint base = 0;
    for (cp_thread_t *t = cp_threads; t != NULL; t = t->next) {
        char label[64];
        if (t->index == 0)
            dr_snprintf(label, sizeof(label), "main");
        else
            dr_snprintf(label, sizeof(label), "thread %u", t->index);
        label[sizeof(label) - 1] = 0;
        cp_str(t->index == 0 ? "{\"id\":" : ",{\"id\":");
        cp_int((int64)t->id);
        cp_str(",\"label\":");
        cp_json_string(label);
        cp_str(",\"root\":");
        cp_int(base);
        cp_str(",\"instructions\":");
        cp_int((int64)t->icount);
        cp_str(",\"events\":{\"kind\":[");
        for (uint64 e = 0; e < t->num_events; e++) {
            if (e > 0)
                cp_put(",", 1);
            cp_put(t->ev_kind[e] ? "1" : "0", 1);
        }
        cp_str("],\"node\":[");
        for (uint64 e = 0; e < t->num_events; e++) {
            if (e > 0)
                cp_put(",", 1);
            cp_int(base + t->ev_node[e]);
        }
        cp_str("],\"icount\":[");
        for (uint64 e = 0; e < t->num_events; e++) {
            if (e > 0)
                cp_put(",", 1);
            cp_int((int64)t->ev_icount[e]);
        }
        cp_str("]},\"events_total\":");
        cp_int((int64)t->events_total);
        cp_str(t->capped ? ",\"capped\":true" : ",\"capped\":false");
        cp_str(",\"unmatched_returns\":");
        cp_int((int64)t->unmatched_returns);
        cp_str("}");
        base += t->num_nodes;
    }
    cp_str("]}\n");
    dr_write_file(cp_file, cp_buf, cp_len);
    cp_len = 0;
    dr_close_file(cp_file);
#undef CP_FRAME_OF
    out("callpaths,threads=%u,nodes=%llu,frames=%u,events=%llu,unmatched_returns=%llu,"
        "jumps_checked=%llu,conditionals_checked=%llu,tail_calls=%llu,sites_call=%d,"
        "sites_return=%d,sites_tail=%d,sites_jump=%d,sites_conditional_tail=%d\n",
        cp_thread_count, (unsigned long long)total_nodes, num_frames,
        (unsigned long long)events, (unsigned long long)unmatched,
        (unsigned long long)jumps, (unsigned long long)conds, (unsigned long long)tails,
        cp_sites[0], cp_sites[1], cp_sites[2], cp_sites[3], cp_sites[4]);
}

static void
insert_atomic_count(void *dc, instrlist_t *bb, instr_t *inst, bbrec_t *r)
{
    uint64 *count = &r->count;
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
    if (callpaths_path != NULL) {
        /* The thread's running totals (cp_thread_t), with the same two registers. */
        drmgr_insert_read_tls_field(dc, cp_tls, bb, inst, address);
        cp_insert_add(dc, bb, inst, address, increment, offsetof(cp_thread_t, icount),
                      r->ninstr);
        cp_insert_add(dc, bb, inst, address, increment, offsetof(cp_thread_t, flops),
                      (uint64)r->flops64 + r->flops32 + r->flops16);
        cp_insert_add(dc, bb, inst, address, increment, offsetof(cp_thread_t, bytes_read),
                      r->ld_bytes);
        cp_insert_add(dc, bb, inst, address, increment,
                      offsetof(cp_thread_t, bytes_written), r->st_bytes);
    }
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
    if (r == NULL || opt_nocount)
        return DR_EMIT_DEFAULT;
    /* Always atomic. drx_insert_counter_update is a plain load/add/store on AArch64
     * (DRX_COUNTER_LOCK is not implemented there), which lost 87% of the increments of a
     * block shared by 8 threads (logs/2026-11-29-d1-mt-before.log). */
    if (drmgr_is_first_instr(drcontext, inst))
        insert_atomic_count(drcontext, bb, inst, r);
    /* After the counts, so that a block ending in a call or return is counted before
     * its event (a one-instruction block gets both before the same instruction). */
    if (callpaths_path != NULL && drmgr_is_last_instr(drcontext, inst))
        cp_insert_branch(drcontext, bb, inst, translating);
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
    if (callpaths_path != NULL)
        cp_thread_init(drcontext);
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
    if (callpaths_path != NULL) {
        /* Keep the thread's call tree for the exit dump; move its last totals now. */
        cp_thread_t *t = (cp_thread_t *)drmgr_get_tls_field(drcontext, cp_tls);
        if (t != NULL)
            cp_flush(t);
    }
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
    if (callpaths_path != NULL)
        cp_dump(); /* before dump(), which closes outf */
    dump(false);
    drwrap_exit();
    drsym_exit();
    drx_exit();
    drreg_exit();
    drmgr_exit();
    dr_mutex_destroy(lock);
    if (cache_starts_lock != NULL)
        dr_mutex_destroy(cache_starts_lock);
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
        else if (strcmp(argv[i], "-callpaths") == 0 && i + 1 < argc)
            callpaths_path = argv[++i];
        else if (strcmp(argv[i], "-call_events") == 0 && i + 1 < argc) {
            char *end = NULL;
            call_events_limit = strtoull(argv[++i], &end, 10);
            if (end == NULL || *end != 0 || call_events_limit == 0 ||
                call_events_limit > 0xffffffffu) {
                dr_fprintf(STDERR, "dbtprof: -call_events needs a count from 1 to 2^32-1\n");
                dr_abort();
            }
        }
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
    if (callpaths_path != NULL) {
        /* Calls and returns are seen at the branch that ends each block: a block must
         * not run on into a callee (elision) or be merged into a trace. */
        uint64 elide_jmp, elide_call, traces;
        if (opt_nocount || opt_sme_native || metal_prefix != NULL ||
            !dr_get_integer_option("max_elide_jmp", &elide_jmp) || elide_jmp != 0 ||
            !dr_get_integer_option("max_elide_call", &elide_call) || elide_call != 0 ||
            !dr_get_integer_option("enable_traces", &traces) || traces != 0) {
            dr_fprintf(STDERR, "dbtprof: -callpaths requires CPU profiling with block "
                               "counters, no traces and no elision\n");
            dr_abort();
        }
        cp_file = dr_open_file(callpaths_path, DR_FILE_WRITE_OVERWRITE);
        cp_tls = drmgr_register_tls_field();
        if (cp_file == INVALID_FILE || cp_tls < 0)
            dr_abort();
        if (cache_text_count == 0)
            init_cache_index();
        if (cache_text_count > 0) {
            cache_starts = dr_global_alloc(cache_text_count * sizeof(cache_starts_t));
            memset(cache_starts, 0, cache_text_count * sizeof(cache_starts_t));
            cache_starts_lock = dr_mutex_create();
        }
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
