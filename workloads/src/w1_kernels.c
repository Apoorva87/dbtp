// SPDX-License-Identifier: MIT
// Shared CPU test workload for evaluating binary instrumentation tools.
// Built twice by the Makefile: scalar (no auto-vectorization) and NEON (-O3).
// Both builds do the same arithmetic, so a tool that counts FLOPs correctly
// must report the same FLOP totals for both, even though the instruction
// counts differ (one NEON fmla does several FLOPs).
//
// Expected counts are printed at the end so a tool's numbers can be checked.
#include <stdio.h>
#include <stdlib.h>

#define N 4096      // vector length
#define REPS 1000   // calls to each kernel

// 2 FLOPs per element (multiply + add).
__attribute__((noinline)) double dot(const double *a, const double *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

// y = alpha*x + y: 2 FLOPs per element. Reads 2 doubles, writes 1 per element.
__attribute__((noinline)) void axpy(double alpha, const double *x, double *y, int n) {
    for (int i = 0; i < n; i++) y[i] = alpha * x[i] + y[i];
}

// Pure memory traffic, no FLOPs: copies n doubles.
__attribute__((noinline)) void copy(const double *src, double *dst, int n) {
    for (int i = 0; i < n; i++) dst[i] = src[i];
}

// Integer recursion: no FLOPs, many calls. fib(20) makes 21891 calls.
__attribute__((noinline)) long fib(int k) {
    return k < 2 ? k : fib(k - 1) + fib(k - 2);
}

int main(void) {
    double *a = malloc(N * sizeof *a), *b = malloc(N * sizeof *b);
    double *y = malloc(N * sizeof *y), *z = malloc(N * sizeof *z);
    for (int i = 0; i < N; i++) { a[i] = i * 0.5; b[i] = 1.0 / (i + 1); y[i] = 0; }

    double acc = 0;
    for (int r = 0; r < REPS; r++) {
        acc += dot(a, b, N);
        axpy(1e-6, a, y, N);
        copy(y, z, N);
    }
    long f = fib(20);

    printf("result acc=%.6f y0=%.6f z1=%.6f fib=%ld\n", acc, y[0], z[1], f);
    printf("expected calls: dot=%d axpy=%d copy=%d fib=21891\n", REPS, REPS, REPS);
    printf("expected FLOPs (double precision): dot=%lld axpy=%lld copy=0 fib=0 total=%lld\n",
           2LL * N * REPS, 2LL * N * REPS, 4LL * N * REPS);
    printf("expected bytes: dot read=%lld; axpy read=%lld write=%lld; copy read=%lld write=%lld\n",
           16LL * N * REPS, 16LL * N * REPS, 8LL * N * REPS, 8LL * N * REPS, 8LL * N * REPS);
    free(a); free(b); free(y); free(z);
    return 0;
}
