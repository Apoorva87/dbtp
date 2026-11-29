/* SPDX-License-Identifier: MIT */
#include "count_core.h"

#include <assert.h>

int main(void) {
    const CountInstruction pre[] = {{0x80, 0xd503201f}};
    const CountInstruction entry[] = {{0x100, 0xd503201f}, {0x104, 0xd65f03c0}};
    const CountInstruction overlap[] = {{0x104, 0xd65f03c0}};
    const CountInstruction alternate[] = {{0x100, 0xaa0003e0}, {0x104, 0xd65f03c0}};
    const CountInstruction unused[] = {{0x108, 0xd503201f}};

    CountTable *table = count_table_new(0x100);
    CountBlock *early = count_table_intern(table, pre, 1);
    CountBlock *first = count_table_intern(table, entry, 2);
    CountBlock *retranslation = count_table_intern(table, entry, 2);
    assert(first == retranslation);
    count_table_execute(table, early);
    count_table_execute(table, first);
    count_table_execute(table, retranslation);
    count_table_execute(table, count_table_intern(table, overlap, 1));
    count_table_execute(table, count_table_intern(table, alternate, 2));
    assert(count_table_intern(table, unused, 1));
    assert(count_table_seal(table));
    assert(!count_table_seal(table));
    assert(count_table_intern(table, entry, 2) == NULL);
    count_table_execute(table, first);

    GPtrArray *excluded = g_ptr_array_new();
    g_ptr_array_add(excluded, "/usr/lib/example.dylib");
    g_ptr_array_add(excluded, "/tmp/tab\tquote\".dylib");
    CountTable *missed = count_table_new(0x100);
    count_table_execute(missed, count_table_intern(missed, pre, 1));
    assert(!count_table_seal(missed));
    assert(!count_table_write(missed, stdout, "/tmp/synthetic", "12345678-abcd-4000-8000-000000000000", 1, excluded));
    count_table_free(missed);

    assert(count_table_write(table, stdout, "/tmp/synthetic", "12345678-abcd-4000-8000-000000000000", 123, excluded));
    g_ptr_array_unref(excluded);
    count_table_free(table);
    return 0;
}
