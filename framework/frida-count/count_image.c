/* SPDX-License-Identifier: MIT */
#include "count_image.h"

#include <stdbool.h>
#include <string.h>
#include <mach-o/loader.h>
#include <mach/vm_prot.h>

static const char *select_image(uintptr_t main_base, const char *main_path, size_t image_count,
                                CountImageAt image_at, void *context, CountImageCheck *result) {
    if (main_base == 0) return "missing_gum_main_base";
    bool matched = false;
    for (size_t index = 0; index < image_count; ++index) {
        CountImage image = image_at(index, context);
        if ((uintptr_t)image.header == main_base) {
            if (matched) return "duplicate_dyld_header_at_gum_base";
            matched = true;
            result->image = image;
            result->image_index = index;
        } else if (!matched && image.header &&
                   (result->image_index == SIZE_MAX ||
                    (main_path && image.path && strcmp(image.path, main_path) == 0))) {
            /* Retain one candidate for a diagnostic, preferring the same path. */
            result->image = image;
            result->image_index = index;
        }
    }
    return matched ? NULL : "dyld_header_at_gum_base_not_found";
}

const char *count_image_check(uintptr_t main_base, size_t main_span, const char *main_path,
                              size_t image_count, CountImageAt image_at, void *context,
                              CountImageCheck *result) {
    *result = (CountImageCheck){.image_index = SIZE_MAX, .command_index = SIZE_MAX};
    const char *selection = select_image(main_base, main_path, image_count, image_at, context, result);
    if (selection) return selection;

    struct mach_header_64 header;
    if (main_span < sizeof(header)) return "truncated_mach_header";
    memcpy(&header, result->image.header, sizeof(header));
    result->magic = header.magic;
    result->cpu_type = (uint32_t)header.cputype;
    result->file_type = header.filetype;
    result->command_count = header.ncmds;
    result->command_bytes = header.sizeofcmds;
    if (header.magic != MH_MAGIC_64) return "wrong_mach_magic";
    if (header.cputype != CPU_TYPE_ARM64) return "wrong_mach_cpu_type";
    if (header.filetype != MH_EXECUTE) return "wrong_mach_file_type";
    if (header.sizeofcmds > main_span - sizeof(header)) return "load_commands_outside_image_span";

    const uint8_t *cursor = (const uint8_t *)result->image.header + sizeof(header);
    size_t remaining = header.sizeofcmds;
    bool have_uuid = false, have_main = false, have_text = false;
    for (uint32_t i = 0; i < header.ncmds; ++i) {
        struct load_command command;
        result->command_index = i;
        result->command = result->command_size = 0;
        if (remaining < sizeof(command)) return "truncated_load_command_header";
        memcpy(&command, cursor, sizeof(command));
        result->command = command.cmd;
        result->command_size = command.cmdsize;
        if (command.cmdsize < sizeof(command)) return "load_command_size_too_small";
        if (command.cmdsize % 8 != 0) return "unaligned_load_command_size";
        if (command.cmdsize > remaining) return "load_command_exceeds_command_region";

        switch (command.cmd) {
            case LC_UUID: {
                struct uuid_command uuid;
                if (command.cmdsize != sizeof(uuid)) return "invalid_uuid_command_size";
                if (have_uuid) return "duplicate_uuid";
                memcpy(&uuid, cursor, sizeof(uuid));
                memcpy(result->uuid, uuid.uuid, sizeof(result->uuid));
                have_uuid = true;
                break;
            }
            case LC_MAIN: {
                struct entry_point_command entry;
                if (command.cmdsize != sizeof(entry)) return "invalid_entry_command_size";
                if (have_main) return "duplicate_entry";
                memcpy(&entry, cursor, sizeof(entry));
                result->entry_offset = entry.entryoff;
                have_main = true;
                break;
            }
            case LC_SEGMENT_64: {
                struct segment_command_64 segment;
                if (command.cmdsize < sizeof(segment)) return "truncated_segment_command";
                memcpy(&segment, cursor, sizeof(segment));
                if (segment.nsects > (command.cmdsize - sizeof(segment)) / sizeof(struct section_64))
                    return "truncated_segment_sections";
                if (strncmp(segment.segname, "__TEXT", sizeof(segment.segname)) != 0) break;
                if (have_text) return "duplicate_text_segment";
                result->text_file_offset = segment.fileoff;
                result->text_file_size = segment.filesize;
                result->text_vm_size = segment.vmsize;
                if (segment.fileoff != 0) return "text_file_offset_not_zero";
                if (!(segment.initprot & VM_PROT_EXECUTE)) return "text_segment_not_executable";
                have_text = true;
                break;
            }
        }
        cursor += command.cmdsize;
        remaining -= command.cmdsize;
    }

    result->command_index = SIZE_MAX;
    result->command = result->command_size = 0;
    if (remaining) return "load_command_count_does_not_consume_region";
    if (!have_uuid) return "missing_uuid";
    if (memcmp(result->uuid, (uint8_t[16]){0}, sizeof(result->uuid)) == 0) return "nil_uuid";
    if (!have_main) return "missing_entry";
    if (!have_text) return "missing_text_segment";
    uint64_t entry = result->entry_offset;
    const uint64_t instruction_size = 4;
    if (entry < sizeof(header) + (uint64_t)header.sizeofcmds) return "entry_overlaps_mach_metadata";
    if (entry % instruction_size != 0) return "unaligned_entry_offset";
    if (entry > main_span || main_span - entry < instruction_size) return "entry_outside_image_span";
    if (entry > result->text_file_size || result->text_file_size - entry < instruction_size ||
        entry > result->text_vm_size || result->text_vm_size - entry < instruction_size)
        return "entry_outside_text_segment";
    return NULL;
}
