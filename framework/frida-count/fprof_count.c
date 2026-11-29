/* SPDX-License-Identifier: MIT */
#include "count_core.h"
#include "count_image.h"

#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <uuid/uuid.h>

typedef struct {
    CountBlock *block;
} Translation;

static GumStalker *stalker;
static GumMemoryRange app;
static CountTable *table;
static const char *app_path;
static char app_uuid[37];
static char *output_path;
static uint64_t initial_tid;
static const char *failure;

static bool in_app(GumAddress address) {
    return address >= app.base_address && address - app.base_address < app.size;
}

static CountImage dyld_image_at(size_t index, void *context) {
    (void)context;
    uint32_t i = (uint32_t)index;
    return (CountImage){_dyld_get_image_header(i), _dyld_get_image_name(i)};
}

static void report_image_failure(const char *reason, const char *path, size_t count,
                                 const CountImageCheck *check) {
    char uuid[37];
    uuid_unparse_lower(check->uuid, uuid);
    fprintf(stderr, "dbtp-frida-count: main_image:%s gum_path=%s gum_base=0x%" PRIx64
                    " gum_span=%zu dyld_image_count=%zu\n",
            reason, path, (uint64_t)app.base_address, app.size, count);
    if (check->image_index != SIZE_MAX)
        fprintf(stderr, "dbtp-frida-count: dyld_index=%zu dyld_path=%s header=%p\n",
                check->image_index, check->image.path ? check->image.path : "(missing)", check->image.header);
    fprintf(stderr, "dbtp-frida-count: magic=0x%" PRIx32 " cpu_type=0x%" PRIx32
                    " file_type=%" PRIu32 " ncmds=%" PRIu32 " sizeofcmds=%" PRIu32
                    " uuid=%s entryoff=%" PRIu64 " text_fileoff=%" PRIu64
                    " text_filesize=%" PRIu64 " text_vmsize=%" PRIu64 "\n",
            check->magic, check->cpu_type, check->file_type, check->command_count, check->command_bytes,
            uuid, check->entry_offset, check->text_file_offset, check->text_file_size, check->text_vm_size);
    if (check->command_index != SIZE_MAX)
        fprintf(stderr, "dbtp-frida-count: command_index=%zu cmd=0x%" PRIx32 " cmdsize=%" PRIu32 "\n",
                check->command_index, check->command, check->command_size);
}

static void on_block(GumCpuContext *context, gpointer data) {
    (void)context;
    Translation *translation = data;
    count_table_execute(table, translation->block);
}

static void transform(GumStalkerIterator *iterator, GumStalkerOutput *output, gpointer data) {
    (void)output;
    (void)data;
    const cs_insn *instruction;
    if (!gum_stalker_iterator_next(iterator, &instruction)) return;

    bool application = in_app(instruction->address);
    GArray *words = NULL;
    Translation *translation = NULL;
    if (application && !failure) {
        if (gum_stalker_iterator_get_memory_access(iterator) != GUM_MEMORY_ACCESS_OPEN) {
            failure = "application block entered with exclusive memory access";
        } else {
            words = g_array_new(FALSE, FALSE, sizeof(CountInstruction));
            translation = g_new0(Translation, 1);
            gum_stalker_iterator_put_callout(iterator, on_block, translation, g_free);
        }
    }

    do {
        bool inside = in_app(instruction->address);
        if (inside != application)
            failure = "translation crosses the application image boundary";
        if (words && !failure) {
            uint64_t offset = instruction->address - app.base_address;
            if (instruction->size != 4 || offset % 4 != 0 || app.size - offset < 4) {
                failure = "invalid application instruction extent";
            } else {
                const uint8_t *b = instruction->bytes;
                uint32_t encoding = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
                                    ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
                CountInstruction word = {offset, encoding};
                g_array_append_val(words, word);
            }
        }
        gum_stalker_iterator_keep(iterator);
    } while (gum_stalker_iterator_next(iterator, &instruction));

    if (words) {
        if (!failure)
            translation->block = count_table_intern(table, (const CountInstruction *)words->data, words->len);
        g_array_unref(words);
    }
}

static gboolean note_excluded(GumModule *module, gpointer data) {
    GPtrArray *paths = data;
    const char *path = gum_module_get_path(module);
    if (path && strcmp(path, app_path) != 0 && !g_ptr_array_find_with_equal_func(paths, path, g_str_equal, NULL))
        g_ptr_array_add(paths, g_strdup(path));
    return TRUE;
}

static void publish_counts(void) {
    gboolean followed = gum_stalker_is_following_me(stalker);
    bool complete = count_table_seal(table);
    if (followed) gum_stalker_unfollow_me(stalker);
    gum_stalker_flush(stalker);
    /* Callouts increment synchronously. Flush cannot add a second count.
     * Stalker may still retain translation holders until process teardown. */
    if (!pthread_main_np() || !followed || !complete || failure) {
        fprintf(stderr, "dbtp-frida-count: %s\n", failure ? failure : "incomplete main-thread coverage");
        return;
    }

    GPtrArray *excluded = g_ptr_array_new_with_free_func(g_free);
    gum_process_enumerate_modules(note_excluded, excluded);
    char *temporary = g_strdup_printf("%s.XXXXXX", output_path);
    int fd = mkstemp(temporary);
    FILE *file = fd >= 0 ? fdopen(fd, "w") : NULL;
    bool ok = file && count_table_write(table, file, app_path, app_uuid, initial_tid, excluded);
    if (file) {
        if (fclose(file) != 0) ok = false;
    } else if (fd >= 0) {
        close(fd);
    }
    if (!ok || rename(temporary, output_path) != 0) {
        if (fd >= 0) unlink(temporary);
        fputs("dbtp-frida-count: could not publish raw count output\n", stderr);
    }
    g_free(temporary);
    g_ptr_array_unref(excluded);
}

__attribute__((constructor))
static void start_counts(void) {
    const char *mode = getenv("FPROF_MODE");
    const char *destination = getenv("FPROF_COUNTS_JSON");
    if (!mode || strcmp(mode, "count") != 0 || !destination || !*destination) return;
    gum_init_embedded();
    GumModule *module = gum_process_get_main_module();
    if (!module) {
        fputs("dbtp-frida-count: main_image:missing_gum_main_module\n", stderr);
        return;
    }
    const char *name = gum_module_get_name(module);
    if (!pthread_main_np() || !gum_stalker_is_supported() ||
        (strcmp(name, "w1_scalar") != 0 && strcmp(name, "w2_neon") != 0)) {
        fputs("dbtp-frida-count: requires the w1/w2 main ARM64 thread\n", stderr);
        return;
    }

    const GumMemoryRange *range = gum_module_get_range(module);
    const char *path = gum_module_get_path(module);
    if (!range || !path || !*path) {
        fputs("dbtp-frida-count: main_image:missing_gum_main_range_or_path\n", stderr);
        return;
    }
    app = *range;
    CountImageCheck check;
    size_t image_count = _dyld_image_count();
    const char *reason = count_image_check((uintptr_t)app.base_address, app.size, path,
                                           image_count, dyld_image_at, NULL, &check);
    if (reason) {
        report_image_failure(reason, path, image_count, &check);
        return;
    }
    uuid_unparse_lower(check.uuid, app_uuid);
    app_path = g_strdup(path);
    output_path = g_strdup(destination);
    initial_tid = gum_process_get_current_thread_id();
    table = count_table_new(check.entry_offset);
    stalker = gum_stalker_new();
    GumStalkerTransformer *transformer = gum_stalker_transformer_make_from_callback(transform, NULL, NULL);
    if (atexit(publish_counts) != 0) {
        fputs("dbtp-frida-count: could not register exit hook\n", stderr);
        return;
    }
    unsetenv("DYLD_INSERT_LIBRARIES");
    /* Leave the application entry and its bytes intact. Counters start when
     * the LC_MAIN block executes. Foreign code can return into the application
     * through ordinary translated branches, but has no count callouts. */
    gum_stalker_follow_me(stalker, transformer, NULL);
    g_object_unref(transformer);
}
