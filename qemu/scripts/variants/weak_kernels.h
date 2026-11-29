// SPDX-License-Identifier: MIT
/* Force-included (-include) into an unmodified copy of workloads/src/w1_kernels.c.
 * Weak definitions are interposable, so clang cannot infer that dot() is
 * read-only and hoist the loop-invariant call out of main's REPS loop (which
 * Debian clang 19 + glibc's __attribute_malloc__ malloc otherwise does). */
#pragma weak dot
#pragma weak axpy
#pragma weak copy
#pragma weak fib
