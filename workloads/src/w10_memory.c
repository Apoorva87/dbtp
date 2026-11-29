// SPDX-License-Identifier: MIT
// Library memory traffic: memcpy, memset and bzero through libc, not our own loops.
// On Apple Silicon bzero/memset(0) use `dc zva` (64-byte block zeroing); on a Linux
// guest with FEAT_MOPS glibc uses the cpy*/set* instructions. Both write memory
// without ordinary store instructions, so a tool must size them specially.
// The bytes happen inside libc, so tools attribute them to libc functions; the
// totals printed below are what those functions must add up to.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define COPY_BYTES (1 << 20)   // 1 MiB per copy
#define COPIES 64
#define FILL_BYTES (64 << 20)  // 64 MiB per fill

__attribute__((noinline)) void copy_bytes(void *dst, const void *src, size_t n) { memcpy(dst, src, n); }
__attribute__((noinline)) void set_ones(void *dst, size_t n) { memset(dst, 1, n); }
__attribute__((noinline)) void set_zero(void *dst, size_t n) { bzero(dst, n); }

int main(void) {
    unsigned char *src = malloc(COPY_BYTES), *dst = malloc(COPY_BYTES), *fill = malloc(FILL_BYTES);
    for (size_t i = 0; i < COPY_BYTES; i++) src[i] = (unsigned char)i;
    for (int r = 0; r < COPIES; r++) copy_bytes(dst, src, COPY_BYTES);
    set_ones(fill, FILL_BYTES);
    set_zero(fill, FILL_BYTES);
    printf("result dst[123]=%d fill[7]=%d\n", dst[123], fill[7]);
    printf("expected calls: copy_bytes=%d set_ones=1 set_zero=1\n", COPIES);
    printf("expected library bytes: memcpy read=%lld write=%lld; memset write=%d; bzero write=%d\n",
           (long long)COPY_BYTES * COPIES, (long long)COPY_BYTES * COPIES, FILL_BYTES, FILL_BYTES);
    free(src); free(dst); free(fill);
    return 0;
}
