/* SPDX-License-Identifier: MIT */
#include "count_core.h"

struct CountBlock {
    GBytes *instructions;
    uint64_t executions;
};

struct CountTable {
    GHashTable *by_instructions;
    GPtrArray *blocks;
    uint64_t entry;
    bool started;
    bool sealed;
    bool failed;
};

CountTable *count_table_new(uint64_t entry_offset) {
    CountTable *table = g_new0(CountTable, 1);
    table->by_instructions = g_hash_table_new_full(g_bytes_hash, g_bytes_equal,
                                                  (GDestroyNotify)g_bytes_unref, g_free);
    table->blocks = g_ptr_array_new();
    table->entry = entry_offset;
    return table;
}

void count_table_free(CountTable *table) {
    g_ptr_array_unref(table->blocks);
    g_hash_table_unref(table->by_instructions);
    g_free(table);
}

CountBlock *count_table_intern(CountTable *table, const CountInstruction *instructions, size_t length) {
    if (length == 0 || table->sealed) return NULL;
    GBytes *key = g_bytes_new(instructions, length * sizeof(*instructions));
    CountBlock *block = g_hash_table_lookup(table->by_instructions, key);
    if (block != NULL) {
        g_bytes_unref(key);
        return block;
    }
    block = g_new0(CountBlock, 1);
    block->instructions = key;
    g_hash_table_insert(table->by_instructions, key, block);
    g_ptr_array_add(table->blocks, block);
    return block;
}

void count_table_execute(CountTable *table, CountBlock *block) {
    if (table->sealed || table->failed || block == NULL) return;
    const CountInstruction *first = g_bytes_get_data(block->instructions, NULL);
    if (!table->started) {
        if (first->offset != table->entry) return;
        table->started = true;
    }
    if (block->executions == UINT64_MAX) {
        table->failed = true;
        return;
    }
    ++block->executions;
}

bool count_table_seal(CountTable *table) {
    if (table->sealed) return false;
    table->sealed = true;
    return table->started && !table->failed;
}

static void json_string(FILE *output, const char *text) {
    fputc('"', output);
    for (const unsigned char *c = (const unsigned char *)text; *c; ++c) {
        if (*c == '"' || *c == '\\') fputc('\\', output);
        if (*c < 0x20)
            fprintf(output, "\\u%04x", (unsigned)*c);
        else
            fputc(*c, output);
    }
    fputc('"', output);
}

bool count_table_write(const CountTable *table, FILE *output, const char *path, const char *uuid,
                       uint64_t thread_id, const GPtrArray *excluded) {
    if (!table->sealed || !table->started || table->failed || !g_utf8_validate(path, -1, NULL))
        return false;

    fputs("{\"schema\":\"dbtp.blocks/1\",\"modules\":[{\"id\":\"app\",\"path\":", output);
    json_string(output, path);
    fputs(",\"uuid\":", output);
    json_string(output, uuid);
    fprintf(output, ",\"role\":\"application\"}],\"coverage\":{\"start\":\"main_entry\","
                    "\"end\":\"atexit\",\"block_count_point\":\"entry\","
                    "\"thread_scope\":\"initial_thread_only\","
                    "\"module_scope\":\"main_executable_only\","
                    "\"signals\":null,\"faults\":null,\"threads\":[%" PRIu64 "],"
                    "\"excluded_modules\":[", thread_id);
    for (guint i = 0; i < excluded->len; ++i) {
        const char *name = g_ptr_array_index(excluded, i);
        if (!g_utf8_validate(name, -1, NULL)) return false;
        if (i) fputc(',', output);
        json_string(output, name);
    }
    fputs("],\"excluded_instruction_executions\":null},\"blocks\":[", output);

    bool emitted = false;
    for (guint i = 0; i < table->blocks->len; ++i) {
        const CountBlock *block = g_ptr_array_index(table->blocks, i);
        if (!block->executions) continue;
        gsize size;
        const CountInstruction *words = g_bytes_get_data(block->instructions, &size);
        size_t length = size / sizeof(*words);
        if (emitted) fputc(',', output);
        emitted = true;
        fprintf(output, "{\"module\":\"app\",\"offset\":%" PRIu64 ",\"size\":%zu,"
                        "\"executions\":%" PRIu64 ",\"instructions\":[",
                words[0].offset, length * 4, block->executions);
        for (size_t j = 0; j < length; ++j) {
            if (j) fputc(',', output);
            fprintf(output, "{\"offset\":%" PRIu64 ",\"encoding\":\"%08" PRIx64 "\"}",
                    words[j].offset, words[j].encoding);
        }
        fputs("]}", output);
    }
    fputs("]}\n", output);
    return emitted && !ferror(output);
}
