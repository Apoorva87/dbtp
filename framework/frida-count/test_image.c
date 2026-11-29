/* SPDX-License-Identifier: MIT */
#include "count_image.h"

#include <assert.h>
#include <inttypes.h>
#include <mach-o/loader.h>
#include <mach/vm_prot.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <uuid/uuid.h>

typedef struct {
    struct mach_header_64 header;
    struct segment_command_64 text;
    struct uuid_command uuid;
    struct entry_point_command main;
    uint8_t code[4];
} Fixture;

static CountImage image_at(size_t index, void *context) {
    return ((CountImage *)context)[index];
}

static Fixture fixture(void) {
    return (Fixture){
        .header = {.magic = MH_MAGIC_64, .cputype = CPU_TYPE_ARM64, .filetype = MH_EXECUTE,
                   .ncmds = 3, .sizeofcmds = offsetof(Fixture, code) - sizeof(struct mach_header_64)},
        .text = {.cmd = LC_SEGMENT_64, .cmdsize = sizeof(struct segment_command_64), .segname = "__TEXT",
                 .filesize = offsetof(Fixture, code) + 4, .vmsize = sizeof(Fixture), .initprot = VM_PROT_EXECUTE},
        .uuid = {.cmd = LC_UUID, .cmdsize = sizeof(struct uuid_command), .uuid = {1}},
        .main = {.cmd = LC_MAIN, .cmdsize = sizeof(struct entry_point_command), .entryoff = offsetof(Fixture, code)},
    };
}

static void expect_failure(Fixture *input, size_t span, const char *expected) {
    CountImage image = {input, "/main"};
    CountImageCheck check;
    const char *reason = count_image_check((uintptr_t)input, span, image.path, 1, image_at, &image, &check);
    if (!reason || strcmp(reason, expected) != 0) {
        fprintf(stderr, "expected %s, got %s\n", expected, reason ? reason : "(accepted)");
        abort();
    }
    assert(check.image_index == 0);
    printf("Rejected %s\n", reason);
}

static void test_selection(void) {
    Fixture main_image = fixture();
    Fixture injected = fixture();
    injected.header.filetype = MH_DYLIB;
    CountImage images[] = {{&injected, "/injected.dylib"}, {&main_image, "/main"}};
    CountImageCheck check;
    assert(!count_image_check((uintptr_t)&main_image, sizeof(main_image), "/main", 2, image_at, images, &check));
    assert(check.image_index == 1 && check.image.header == &main_image);
    assert(check.entry_offset == offsetof(Fixture, code) && check.uuid[0] == 1);
    puts("Accepted main at dyld index 1 with injected library at index 0");

    const char *reason = count_image_check((uintptr_t)&main_image, sizeof(main_image), "/main",
                                          1, image_at, images, &check);
    assert(reason && strcmp(reason, "dyld_header_at_gum_base_not_found") == 0);
    assert(check.image_index == 0 && check.image.header == &injected);
    images[0].path = "/main";
    reason = count_image_check((uintptr_t)&main_image, sizeof(main_image), "/main", 1, image_at, images, &check);
    assert(reason && strcmp(reason, "dyld_header_at_gum_base_not_found") == 0);
    puts("Rejected mismatched base even when the candidate path matches");

    images[0] = images[1];
    reason = count_image_check((uintptr_t)&main_image, sizeof(main_image), "/main", 2, image_at, images, &check);
    assert(reason && strcmp(reason, "duplicate_dyld_header_at_gum_base") == 0);
    puts("Rejected duplicate dyld records for the Gum base");
}

static void test_validation(void) {
    Fixture normal = fixture();
    expect_failure(&normal, sizeof(normal.header) - 1, "truncated_mach_header");
    expect_failure(&normal, sizeof(normal.header) + normal.header.sizeofcmds - 1, "load_commands_outside_image_span");
    expect_failure(&normal, normal.main.entryoff + 3, "entry_outside_image_span");

#define REJECT_CHANGE(field, value, reason) do { \
    Fixture changed = normal; \
    changed.field = (value); \
    expect_failure(&changed, sizeof(changed), (reason)); \
} while (0)
    REJECT_CHANGE(header.magic, MH_CIGAM_64, "wrong_mach_magic");
    REJECT_CHANGE(header.cputype, CPU_TYPE_X86_64, "wrong_mach_cpu_type");
    REJECT_CHANGE(header.filetype, MH_DYLIB, "wrong_mach_file_type");
    REJECT_CHANGE(header.ncmds, 4, "truncated_load_command_header");
    REJECT_CHANGE(header.ncmds, 2, "load_command_count_does_not_consume_region");
    REJECT_CHANGE(text.cmdsize, 0, "load_command_size_too_small");
    REJECT_CHANGE(text.cmdsize, 73, "unaligned_load_command_size");
    REJECT_CHANGE(text.cmdsize, 512, "load_command_exceeds_command_region");
    REJECT_CHANGE(text.cmdsize, 8, "truncated_segment_command");
    REJECT_CHANGE(text.nsects, 1, "truncated_segment_sections");
    REJECT_CHANGE(text.cmd, LC_NOTE, "missing_text_segment");
    REJECT_CHANGE(text.fileoff, 4, "text_file_offset_not_zero");
    REJECT_CHANGE(text.initprot, VM_PROT_READ, "text_segment_not_executable");
    REJECT_CHANGE(text.filesize, normal.main.entryoff + 3, "entry_outside_text_segment");
    REJECT_CHANGE(text.vmsize, normal.main.entryoff + 3, "entry_outside_text_segment");
    REJECT_CHANGE(uuid.cmd, LC_NOTE, "missing_uuid");
    REJECT_CHANGE(uuid.cmdsize, 8, "invalid_uuid_command_size");
    REJECT_CHANGE(uuid.uuid[0], 0, "nil_uuid");
    REJECT_CHANGE(main.cmd, LC_UUID, "duplicate_uuid");
    REJECT_CHANGE(main.cmd, LC_NOTE, "missing_entry");
    REJECT_CHANGE(main.cmdsize, 8, "invalid_entry_command_size");
    REJECT_CHANGE(main.entryoff, 0, "entry_overlaps_mach_metadata");
    REJECT_CHANGE(main.entryoff, normal.main.entryoff + 1, "unaligned_entry_offset");
    REJECT_CHANGE(main.entryoff, sizeof(normal), "entry_outside_image_span");
#undef REJECT_CHANGE

    Fixture duplicate = normal;
    duplicate.uuid.cmd = LC_MAIN;
    memset(duplicate.uuid.uuid, 0, sizeof(duplicate.uuid.uuid));
    expect_failure(&duplicate, sizeof(duplicate), "duplicate_entry");
}

static void validate_file(const char *path, const char *expected_uuid, uint64_t expected_entry) {
    FILE *file = fopen(path, "rb");
    assert(file && fseek(file, 0, SEEK_END) == 0);
    long size = ftell(file);
    assert(size > 0 && fseek(file, 0, SEEK_SET) == 0);
    void *bytes = malloc((size_t)size);
    assert(bytes && fread(bytes, 1, (size_t)size, file) == (size_t)size);
    assert(fclose(file) == 0);
    CountImage image = {bytes, path};
    CountImageCheck check;
    const char *reason = count_image_check((uintptr_t)bytes, (size_t)size, path, 1, image_at, &image, &check);
    if (reason) {
        fprintf(stderr, "%s: %s\n", path, reason);
        abort();
    }
    char uuid[37];
    uuid_unparse_lower(check.uuid, uuid);
    assert(strcmp(uuid, expected_uuid) == 0 && check.entry_offset == expected_entry);
    printf("Accepted %s offline: uuid=%s entryoff=%" PRIu64 " text_fileoff=%" PRIu64 "\n",
           path, uuid, check.entry_offset, check.text_file_offset);
    free(bytes);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    test_selection();
    test_validation();
    validate_file(argv[1], "00c71220-cdcc-372c-a172-86951b566d6c", 1456);
    validate_file(argv[2], "599ba5ef-988d-36f4-bba4-f5dd27a40599", 1760);
    return 0;
}
