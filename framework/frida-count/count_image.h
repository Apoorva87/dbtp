/* SPDX-License-Identifier: MIT */
#ifndef DBTP_FRIDA_COUNT_IMAGE_H
#define DBTP_FRIDA_COUNT_IMAGE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const void *header;
    const char *path;
} CountImage;

typedef CountImage (*CountImageAt)(size_t index, void *context);

typedef struct {
    CountImage image;
    size_t image_index;
    size_t command_index;
    uint32_t magic, cpu_type, file_type, command_count, command_bytes;
    uint32_t command, command_size;
    uint64_t entry_offset, text_file_offset, text_file_size, text_vm_size;
    uint8_t uuid[16];
} CountImageCheck;

/* Validate only the dyld record whose header matches the Gum module base.
 * The caller supplies the readable span from that header and keeps the images
 * loaded throughout this call. The result contains context on failure. */
const char *count_image_check(uintptr_t main_base, size_t main_span, const char *main_path,
                              size_t image_count, CountImageAt image_at, void *context,
                              CountImageCheck *result);

#endif
