// SPDX-License-Identifier: MIT
#ifdef __APPLE__
#define NAME(x) _##x
#else
#define NAME(x) x
#endif
.text
.p2align 2
.globl NAME(count_suite)
.globl NAME(count_suite_end)
NAME(count_suite):
    mov w8, #16
    mov w9, #0
    fmov s4, #1.0
    fmov s5, #2.0
    movi v6.4s, #0
1:
    ldp x10, x11, [x0]
    stp x10, x11, [x0]
    ld1 {v0.4s, v1.4s}, [x0]
    fadd s4, s4, s5
    fmla v6.4s, v0.4s, v1.4s
    add w9, w9, #3
    subs w8, w8, #1
    b.ne 1b
    mov w8, #4
2:
    subs w8, w8, #1
    cbz w8, 3f
    add w9, w9, #1
    b 2b
3:
    tbz w9, #0, 4f
    add w9, w9, #1
4:
    add w9, w9, #1
    prfm pldl1keep, [x0]
    ldr w10, 5f
    add w0, w9, w10
    ret
5:
    .long 7
NAME(count_suite_end):

.globl NAME(count_worker)
.globl NAME(count_worker_end)
NAME(count_worker):
    mov w8, #64
    mov w9, wzr
6:
    add w9, w9, #1
    subs w8, w8, #1
    b.ne 6b
    mov w0, w9
    ret
NAME(count_worker_end):

.arch armv8.1-a
.globl NAME(count_memory)
.globl NAME(count_memory_end)
NAME(count_memory):
    mov x8, #0
    mov x9, #3
    cas x8, x9, [x0]
    ldxr x8, [x0]
    stxr w10, x9, [x0]
    ret
NAME(count_memory_end):

.globl NAME(count_dczid)
NAME(count_dczid):
    mrs x0, dczid_el0
    ret
.globl NAME(count_zero)
.globl NAME(count_zero_end)
NAME(count_zero):
    dc zva, x0
    ret
NAME(count_zero_end):
