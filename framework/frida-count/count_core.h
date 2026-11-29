/* SPDX-License-Identifier: MIT */
#ifndef DBTP_FRIDA_COUNT_CORE_H
#define DBTP_FRIDA_COUNT_CORE_H

#include "frida-gum.h"
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>

typedef struct {
    uint64_t offset;
    uint64_t encoding;
} CountInstruction;

typedef struct CountTable CountTable;
typedef struct CountBlock CountBlock;

CountTable *count_table_new(uint64_t entry_offset);
void count_table_free(CountTable *table);
CountBlock *count_table_intern(CountTable *table, const CountInstruction *instructions, size_t length);
void count_table_execute(CountTable *table, CountBlock *block);
bool count_table_seal(CountTable *table);
bool count_table_write(const CountTable *table, FILE *output, const char *path, const char *uuid,
                       uint64_t thread_id, const GPtrArray *excluded);

#endif
