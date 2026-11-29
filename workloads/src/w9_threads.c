// SPDX-License-Identifier: MIT
// Multi-threaded counting check: the same scalar kernel runs on 8 threads at once.
// A tool whose counters lose increments under contention reports fewer calls,
// FLOPs and bytes than printed below. Built like w1_scalar (no vectorization).
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define THREADS 8
#define N 1024      // doubles per call
#define REPS 2000   // calls per thread

// 2 FLOPs and 16 bytes read per element.
__attribute__((noinline)) double work(const double *a, const double *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void *worker(void *arg) {
    double *a = malloc(N * sizeof *a), *b = malloc(N * sizeof *b), acc = 0;
    for (int i = 0; i < N; i++) { a[i] = i * 0.25; b[i] = 1.0 / (i + 1); }
    // The barrier stops clang hoisting the side-effect-free call out of the loop
    // (without it, -O2 calls work once per thread and adds the result 2,000 times).
    for (int r = 0; r < REPS; r++) { __asm__ volatile ("" ::: "memory"); acc += work(a, b, N); }
    *(double *)arg = acc;
    free(a); free(b);
    return NULL;
}

int main(void) {
    pthread_t threads[THREADS];
    double results[THREADS], total = 0;
    for (int t = 0; t < THREADS; t++) pthread_create(&threads[t], NULL, worker, &results[t]);
    for (int t = 0; t < THREADS; t++) { pthread_join(threads[t], NULL); total += results[t]; }
    printf("result total=%.6f threads=%d\n", total, THREADS);
    printf("expected calls: work=%d\n", THREADS * REPS);
    printf("expected FLOPs (double precision): work=%lld\n", 2LL * N * THREADS * REPS);
    printf("expected bytes: work read=%lld\n", 16LL * N * THREADS * REPS);
    return 0;
}
