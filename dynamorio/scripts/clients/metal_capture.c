// SPDX-License-Identifier: MIT
/* DynamoRIO Metal capture. Read application objects on the calling thread.
 * Keep one in-process record per pipeline/shape/call stack and write a compact
 * intermediate file that metal_capture.py converts to the shared JSON.
 * The call stack of a dispatch is the return address of objc_msgSend plus up to
 * MAX_FRAMES - 1 return addresses from the application's frame-pointer chain (x29), which
 * the arm64 Darwin ABI keeps: "The frame pointer register (x29) must always address a valid
 * frame record" (https://developer.apple.com/documentation/xcode/writing-arm64-code-for-apple-platforms).
 */
#include "dr_api.h"
#include "drwrap.h"
#include "metal_capture.h"
#include <dlfcn.h>
#include <string.h>

enum operation {
    DISPATCH_GROUPS, DISPATCH_THREADS, DISPATCH_INDIRECT, SET_PIPELINE,
    SET_BUFFER, SET_OFFSET, SET_BYTES, SET_BUFFERS, END_ENCODER, COMMIT,
    MAKE_ENCODER, MAKE_ENCODER_FLAGS, SOURCE_LIBRARY, DEFAULT_LIBRARY,
    BUNDLE_LIBRARY, FILE_LIBRARY, URL_LIBRARY, DATA_LIBRARY, MAKE_FUNCTION,
    MAKE_SPECIALIZED_FUNCTION, MAKE_PIPELINE, MAKE_PIPELINE_OPTIONS,
    MAKE_PIPELINE_DESCRIPTOR, OP_COUNT
};

static const char *selector_names[] = {
    "dispatchThreadgroups:threadsPerThreadgroup:",
    "dispatchThreads:threadsPerThreadgroup:",
    "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
    "setComputePipelineState:", "setBuffer:offset:atIndex:",
    "setBufferOffset:atIndex:", "setBytes:length:atIndex:",
    "setBuffers:offsets:withRange:", "endEncoding", "commit",
    "computeCommandEncoder", "computeCommandEncoderWithDispatchType:",
    "newLibraryWithSource:options:error:", "newDefaultLibrary",
    "newDefaultLibraryWithBundle:error:", "newLibraryWithFile:error:",
    "newLibraryWithURL:error:", "newLibraryWithData:error:", "newFunctionWithName:",
    "newFunctionWithName:constantValues:error:",
    "newComputePipelineStateWithFunction:error:",
    "newComputePipelineStateWithFunction:options:reflection:error:",
    "newComputePipelineStateWithDescriptor:options:reflection:error:"
};

enum { SLOT_COUNT = 31, SAMPLE_BYTES = 96, MAX_FRAMES = 16 };

struct binding {
    void *buffer;
    size_t offset, length, sample_length;
    bool constant;
    byte sample[SAMPLE_BYTES];
};

struct buffer_range {
    size_t min, max, offset;
    bool observed;
};

struct encoder {
    void *object, *command_buffer, *pipeline;
    struct binding bindings[SLOT_COUNT];
    struct encoder *next;
};

struct stack {
    uint64 id; /* FNV-1a of the frames, as Frida's cs_hash2 */
    uint depth;
    app_pc frames[MAX_FRAMES]; /* innermost first */
    struct stack *next;
};

struct launch {
    struct stack *stack;
    int kind;
    uint64 grid[3], group[3], count;
    struct launch *next;
};

struct pipeline {
    void *object;
    char name[512];
    uint source, id;
    struct launch *launches;
    struct buffer_range buffers[SLOT_COUNT];
    struct binding constants[SLOT_COUNT];
    struct pipeline *next;
};

struct origin {
    void *object;
    uint source;
    struct origin *next;
};

struct pending {
    int operation;
    void *object;
    uint source;
    char name[512];
};

static void *(*register_selector)(const char *);
static void (*send_message)(void);
static void *selectors[OP_COUNT];
static void *sel_length, *sel_utf8, *sel_name, *sel_compute_function;
static void *sel_completion, *sel_gpu_start, *sel_gpu_end;
static void *mutex;
static file_t output = INVALID_FILE;
static char source_prefix[1024];
static uint source_count, pipeline_count, command_count, completed_count;
static struct encoder *encoders;
static struct pipeline *pipelines;
static struct origin *libraries, *functions;
static struct stack *stacks;

struct command {
    void *object;
    uint64 launches;
    struct command *next;
};
static struct command *commands;

static void *
allocate(size_t size)
{
    void *ptr = dr_global_alloc(size);
    memset(ptr, 0, size);
    return ptr;
}

static void *
object_property(void *object, void *sel)
{
    return ((void *(*)(void *, void *))send_message)(object, sel);
}

static void
copy_name(char dest[512], void *string)
{
    const char *utf8 = object_property(string, sel_utf8);
    if (utf8 != NULL) {
        dr_snprintf(dest, 512, "%s", utf8);
        dest[511] = '\0';
    }
}

static uint
source_for(struct origin *head, void *object)
{
    for (; head != NULL; head = head->next) {
        if (head->object == object)
            return head->source;
    }
    return 0;
}

static void
set_origin(struct origin **head, void *object, uint source)
{
    for (struct origin *row = *head; row != NULL; row = row->next) {
        if (row->object == object) {
            row->source = source;
            return;
        }
    }
    if (source != 0) {
        struct origin *row = allocate(sizeof(*row));
        row->object = object;
        row->source = source;
        row->next = *head;
        *head = row;
    }
}

static uint
save_source(void *string)
{
    const char *utf8 = object_property(string, sel_utf8);
    if (utf8 == NULL)
        return 0;
    uint index = ++source_count;
    char filename[1100];
    dr_snprintf(filename, sizeof(filename), "%s.source-%u.metal", source_prefix, index);
    file_t file = dr_open_file(filename, DR_FILE_WRITE_OVERWRITE);
    if (file == INVALID_FILE)
        return 0;
    size_t length = strlen(utf8);
    ssize_t written = dr_write_file(file, utf8, length);
    dr_close_file(file);
    return written >= 0 && (size_t)written == length ? index : 0;
}

static struct encoder *
encoder_for(void *object)
{
    for (struct encoder *row = encoders; row != NULL; row = row->next) {
        if (row->object == object)
            return row;
    }
    struct encoder *row = allocate(sizeof(*row));
    row->object = object;
    row->next = encoders;
    encoders = row;
    return row;
}

static struct pipeline *
pipeline_for(void *object, bool create)
{
    if (!create) {
        for (struct pipeline *row = pipelines; row != NULL; row = row->next) {
            if (row->object == object)
                return row;
        }
    }
    struct pipeline *row = allocate(sizeof(*row));
    row->object = object;
    row->id = ++pipeline_count;
    row->next = pipelines;
    pipelines = row;
    return row;
}

static struct command *
command_for(void *object)
{
    for (struct command *row = commands; row != NULL; row = row->next) {
        if (row->object == object)
            return row;
    }
    struct command *row = allocate(sizeof(*row));
    row->object = object;
    row->next = commands;
    commands = row;
    return row;
}

static void
set_buffer(struct encoder *enc, size_t index, void *buffer, size_t offset)
{
    if (index < SLOT_COUNT) {
        enc->bindings[index] = (struct binding){ .buffer = buffer, .offset = offset };
        if (buffer != NULL)
            enc->bindings[index].length =
                ((size_t (*)(void *, void *))send_message)(buffer, sel_length);
    }
}

/* Remove a pointer-authentication code from a return address (XPACI; FEAT_PAuth is
 * present on this machine: sysctl hw.optional.arm.FEAT_PAuth = 1). Code compiled for
 * arm64e, such as the system frameworks, signs the return addresses it saves. */
static app_pc
strip_code(reg_t address)
{
    register reg_t x0 __asm__("x0") = address;
    __asm__(".inst 0xdac143e0" : "+r"(x0)); /* xpaci x0 */
    return (app_pc)x0;
}

/* Return addresses at entry to objc_msgSend: LR, then the frame records from x29 up. */
static uint
walk_stack(void *ctx, app_pc frames[MAX_FRAMES])
{
    dr_mcontext_t *mc = drwrap_get_mcontext_ex(ctx, DR_MC_INTEGER);
    uint depth = 0;
    frames[depth++] = strip_code((reg_t)drwrap_get_retaddr(ctx));
    reg_t fp = mc == NULL ? 0 : mc->r29;
    while (depth < MAX_FRAMES && fp != 0 && (fp & 7) == 0) {
        reg_t record[2]; /* saved x29, saved x30 */
        if (!dr_safe_read((void *)fp, sizeof(record), record, NULL))
            break;
        app_pc ret = strip_code(record[1]);
        if (ret == NULL)
            break;
        frames[depth++] = ret;
        if (record[0] <= fp) /* callers' frames are higher on the stack */
            break;
        fp = record[0];
    }
    return depth;
}

/* The caller holds mutex. */
static struct stack *
stack_for(app_pc frames[MAX_FRAMES], uint depth)
{
    uint64 id = 14695981039346656037ULL;
    for (uint i = 0; i < depth; i++) {
        const byte *p = (const byte *)&frames[i];
        for (uint j = 0; j < sizeof(frames[i]); j++) {
            id ^= p[j];
            id *= 1099511628211ULL;
        }
    }
    for (struct stack *row = stacks; row != NULL; row = row->next) {
        if (row->depth == depth && memcmp(row->frames, frames, depth * sizeof(app_pc)) == 0)
            return row;
    }
    /* Keep ids unique even if two stacks collide. */
    for (bool again = true; again;) {
        again = false;
        for (struct stack *row = stacks; row != NULL; row = row->next) {
            if (row->id == id) {
                id++;
                again = true;
            }
        }
    }
    struct stack *row = allocate(sizeof(*row));
    row->id = id;
    row->depth = depth;
    memcpy(row->frames, frames, depth * sizeof(app_pc));
    row->next = stacks;
    stacks = row;
    return row;
}

static void
count_launch(void *ctx, struct encoder *enc, int op)
{
    struct pipeline *pipeline = pipeline_for(enc->pipeline, false);
    uint64 grid[3] = {0}, group[3] = {0};
    app_pc frames[MAX_FRAMES];
    struct stack *stack = stack_for(frames, walk_stack(ctx, frames));
    if (op != DISPATCH_INDIRECT)
        dr_safe_read(drwrap_get_arg(ctx, 2), sizeof(grid), grid, NULL);
    dr_safe_read(drwrap_get_arg(ctx, op == DISPATCH_INDIRECT ? 4 : 3),
                 sizeof(group), group, NULL);

    struct launch *row;
    for (row = pipeline->launches; row != NULL; row = row->next) {
        if (row->stack == stack && row->kind == op &&
            memcmp(grid, row->grid, sizeof(grid)) == 0 &&
            memcmp(group, row->group, sizeof(group)) == 0)
            break;
    }
    if (row == NULL) {
        row = allocate(sizeof(*row));
        row->stack = stack;
        row->kind = op;
        memcpy(row->grid, grid, sizeof(grid));
        memcpy(row->group, group, sizeof(group));
        row->next = pipeline->launches;
        pipeline->launches = row;
    }
    row->count++;
    if (enc->command_buffer != NULL)
        command_for(enc->command_buffer)->launches++;
    for (size_t i = 0; i < SLOT_COUNT; i++) {
        struct binding *binding = &enc->bindings[i];
        if (binding->constant && !pipeline->constants[i].constant)
            pipeline->constants[i] = *binding;
        if (binding->buffer == NULL)
            continue;
        struct buffer_range *range = &pipeline->buffers[i];
        if (!range->observed || binding->length < range->min)
            range->min = binding->length;
        if (binding->length > range->max)
            range->max = binding->length;
        if (binding->offset > range->offset)
            range->offset = binding->offset;
        range->observed = true;
    }
}

static void
observe_commit(void *object)
{
    struct command **entry = &commands;
    while (*entry != NULL && (*entry)->object != object)
        entry = &(*entry)->next;
    uint64 launches = 0;
    if (*entry != NULL) {
        struct command *row = *entry;
        launches = row->launches;
        *entry = row->next;
        dr_global_free(row, sizeof(*row));
    } else {
        /* Shared objc_msgSend also sees commit on non-Metal classes. */
        return;
    }

    unsigned int seq = ++command_count;
    void (^complete)(void *) = ^(void *command) {
        double start = ((double (*)(void *, void *))send_message)(command, sel_gpu_start);
        double end = ((double (*)(void *, void *))send_message)(command, sel_gpu_end);
        dr_mutex_lock(mutex);
        if (output != INVALID_FILE) {
            dr_fprintf(output, "command\t%u\t%.9f\t%.9f\t%llu\n", seq, start, end,
                       (unsigned long long)launches);
            completed_count++;
        }
        dr_mutex_unlock(mutex);
    };
    ((void (*)(void *, void *, void (^)(void *)))send_message)(object, sel_completion,
                                                             complete);
}

static void
remove_encoder(void *object)
{
    struct encoder **entry = &encoders;
    while (*entry != NULL && (*entry)->object != object)
        entry = &(*entry)->next;
    if (*entry != NULL) {
        struct encoder *row = *entry;
        *entry = row->next;
        dr_global_free(row, sizeof(*row));
    }
}

static void
metal_pre(void *ctx, void **data)
{
    *data = NULL;
    void *sel = drwrap_get_arg(ctx, 1);
    int op = 0;
    while (op < OP_COUNT && selectors[op] != sel)
        op++;
    if (op == OP_COUNT)
        return;

    void *object = drwrap_get_arg(ctx, 0);
    void *arg = drwrap_get_arg(ctx, 2);
    if (object == NULL)
        return;
    dr_mutex_lock(mutex);
    if (op >= MAKE_ENCODER) {
        struct pending *call = allocate(sizeof(*call));
        call->operation = op;
        call->object = object;
        *data = call;
        if (op == SOURCE_LIBRARY)
            call->source = save_source(arg);
        if (op == MAKE_FUNCTION || op == MAKE_SPECIALIZED_FUNCTION)
            call->source = source_for(libraries, object);
        if (op >= MAKE_PIPELINE) {
            void *function = op == MAKE_PIPELINE_DESCRIPTOR ?
                object_property(arg, sel_compute_function) : arg;
            copy_name(call->name, object_property(function, sel_name));
            call->source = source_for(functions, function);
        }
    } else if (op == COMMIT) {
        observe_commit(object);
    } else if (op == END_ENCODER) {
        remove_encoder(object);
    } else {
        struct encoder *enc = encoder_for(object);
        if (op <= DISPATCH_INDIRECT)
            count_launch(ctx, enc, op);
        else if (op == SET_PIPELINE)
            enc->pipeline = arg;
        else if (op == SET_BUFFER)
            set_buffer(enc, (size_t)drwrap_get_arg(ctx, 4), arg,
                       (size_t)drwrap_get_arg(ctx, 3));
        else if (op == SET_OFFSET) {
            size_t index = (size_t)drwrap_get_arg(ctx, 3);
            if (index < SLOT_COUNT)
                enc->bindings[index].offset = (size_t)arg;
        } else if (op == SET_BYTES) {
            size_t index = (size_t)drwrap_get_arg(ctx, 4);
            if (index < SLOT_COUNT) {
                struct binding *row = &enc->bindings[index];
                *row = (struct binding){ .length = (size_t)drwrap_get_arg(ctx, 3),
                                         .constant = true };
                size_t sample = row->length < SAMPLE_BYTES ? row->length : SAMPLE_BYTES;
                if (sample != 0)
                    dr_safe_read(arg, sample, row->sample, &row->sample_length);
            }
        } else if (op == SET_BUFFERS) {
            const size_t *offsets = drwrap_get_arg(ctx, 3);
            size_t first = (size_t)drwrap_get_arg(ctx, 4);
            size_t length = (size_t)drwrap_get_arg(ctx, 5);
            void *const *buffers = arg;
            for (size_t i = 0; first < SLOT_COUNT && i < length && i < SLOT_COUNT - first; i++) {
                void *buffer;
                size_t offset;
                if (dr_safe_read(buffers + i, sizeof(buffer), &buffer, NULL) &&
                    dr_safe_read(offsets + i, sizeof(offset), &offset, NULL))
                    set_buffer(enc, first + i, buffer, offset);
            }
        }
    }
    dr_mutex_unlock(mutex);
}

static void
metal_post(void *ctx, void *data)
{
    struct pending *call = data;
    if (call == NULL)
        return;
    void *result = ctx == NULL ? NULL : drwrap_get_retval(ctx);
    if (result != NULL) {
        dr_mutex_lock(mutex);
        if (call->operation >= SOURCE_LIBRARY && call->operation < MAKE_FUNCTION)
            set_origin(&libraries, result, call->source);
        else if (call->operation == MAKE_FUNCTION || call->operation == MAKE_SPECIALIZED_FUNCTION)
            set_origin(&functions, result, call->source);
        else if (call->operation >= MAKE_PIPELINE) {
            struct pipeline *row = pipeline_for(result, true);
            memcpy(row->name, call->name, sizeof(row->name));
            row->source = call->source;
        } else {
            encoder_for(result)->command_buffer = call->object;
        }
        dr_mutex_unlock(mutex);
    }
    dr_global_free(call, sizeof(*call));
}

bool
metal_capture_start(const char *prefix)
{
    if (strlen(prefix) >= sizeof(source_prefix))
        return false;
    register_selector = dlsym(RTLD_DEFAULT, "sel_registerName");
    send_message = dlsym(RTLD_DEFAULT, "objc_msgSend");
    if (register_selector == NULL || send_message == NULL)
        return false;
    dr_snprintf(source_prefix, sizeof(source_prefix), "%s", prefix);
    char filename[1100];
    dr_snprintf(filename, sizeof(filename), "%s.raw.tsv", prefix);
    file_t file = dr_open_file(filename, DR_FILE_WRITE_OVERWRITE);
    if (file == INVALID_FILE)
        return false;
    mutex = dr_mutex_create();
    for (int i = 0; i < OP_COUNT; i++)
        selectors[i] = register_selector(selector_names[i]);
    sel_length = register_selector("length");
    sel_utf8 = register_selector("UTF8String");
    sel_name = register_selector("name");
    sel_compute_function = register_selector("computeFunction");
    sel_completion = register_selector("addCompletedHandler:");
    sel_gpu_start = register_selector("GPUStartTime");
    sel_gpu_end = register_selector("GPUEndTime");
    if (!drwrap_wrap_ex((app_pc)send_message, metal_pre, metal_post, NULL,
                        DRWRAP_UNWIND_ON_EXCEPTION)) {
        dr_close_file(file);
        dr_mutex_destroy(mutex);
        return false;
    }
    output = file;
    return true;
}

void
metal_capture_finish(void)
{
    if (output == INVALID_FILE)
        return;
    dr_mutex_lock(mutex);
    /* stack <id> <index> <pc> <symbol> <symbol address> <image> <image base> */
    for (struct stack *row = stacks; row != NULL; row = row->next) {
        for (uint i = 0; i < row->depth; i++) {
            Dl_info info = {0};
            dladdr(row->frames[i], &info);
            dr_fprintf(output, "stack\t%016llx\t%u\t%p\t%s\t%p\t%s\t%p\n",
                       (unsigned long long)row->id, i, row->frames[i],
                       info.dli_sname == NULL ? "?" : info.dli_sname, info.dli_saddr,
                       info.dli_fname == NULL ? "" : info.dli_fname, info.dli_fbase);
        }
    }
    for (struct pipeline *p = pipelines; p != NULL; p = p->next) {
        if (p->launches == NULL)
            continue;
        dr_fprintf(output, "pipeline\t%u\t%u\t%s\n", p->id, p->source,
                   p->name[0] ? p->name : "<unknown>");
        for (struct launch *row = p->launches; row != NULL; row = row->next) {
            /* The innermost frame is repeated here for older readers. */
            app_pc caller = row->stack->frames[0];
            Dl_info info = {0};
            dladdr(caller, &info);
            const char *name = info.dli_sname == NULL ? "?" : info.dli_sname;
            dr_fprintf(output,
                       "launch\t%u\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%p\t%s\t%p\t%s\t%p\t%016llx\n",
                       p->id, row->kind, row->grid[0], row->grid[1], row->grid[2],
                       row->group[0], row->group[1], row->group[2], row->count,
                       caller, name, info.dli_saddr,
                       info.dli_fname == NULL ? "" : info.dli_fname, info.dli_fbase,
                       (unsigned long long)row->stack->id);
        }
        for (size_t i = 0; i < SLOT_COUNT; i++) {
            struct buffer_range *range = &p->buffers[i];
            if (range->observed)
                dr_fprintf(output, "buffer\t%u\t%zu\t%zu\t%zu\t%zu\n",
                           p->id, i, range->min, range->max, range->offset);
            struct binding *row = &p->constants[i];
            if (row->constant) {
                char hex[2 * SAMPLE_BYTES + 1] = {0};
                for (size_t j = 0; j < row->sample_length; j++)
                    dr_snprintf(hex + 2 * j, 3, "%02x", row->sample[j]);
                dr_fprintf(output, "constant\t%u\t%zu\t%zu\t%s\n",
                           p->id, i, row->length, hex);
            }
        }
    }
    dr_fprintf(output, "finished\t%u\t%u\n", command_count, completed_count);
    dr_close_file(output);
    output = INVALID_FILE;
    dr_mutex_unlock(mutex);
}
