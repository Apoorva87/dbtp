// SPDX-License-Identifier: MIT
// Single-precision NEON kernels (built -O3 -ffast-math, like w2_neon), plus a
// ReLU that uses fmax, which framework/docs/flop-policy.md counts as 0 FLOPs.
// Checks that FP32 work is counted and that every tool follows the same policy.
#include <stdio.h>
#include <stdlib.h>

#define N 4096
#define REPS 1000

// 2 FLOPs per element; reads 8 bytes per element.
__attribute__((noinline)) float sdot(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

// y = alpha*x + y: 2 FLOPs per element; reads 8 and writes 4 bytes per element.
__attribute__((noinline)) void saxpy(float alpha, const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = alpha * x[i] + y[i];
}

// max(x, 0): no counted FLOPs under the policy; reads 4 and writes 4 bytes per element.
__attribute__((noinline)) void srelu(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

int main(void) {
    float *a = malloc(N * sizeof *a), *b = malloc(N * sizeof *b), *y = malloc(N * sizeof *y);
    for (int i = 0; i < N; i++) { a[i] = (float)(i % 17) - 8.0f; b[i] = 1.0f / (i + 1); y[i] = 0; }
    float acc = 0;
    for (int r = 0; r < REPS; r++) {
        acc += sdot(a, b, N);
        saxpy(1e-6f, a, y, N);
        srelu(a, y, N);
    }
    printf("result acc=%.4f y5=%.4f\n", acc, y[5]);
    printf("expected calls: sdot=%d saxpy=%d srelu=%d\n", REPS, REPS, REPS);
    printf("expected FLOPs (single precision): sdot=%lld saxpy=%lld srelu=0\n", 2LL * N * REPS, 2LL * N * REPS);
    printf("expected bytes: sdot read=%lld; saxpy read=%lld write=%lld; srelu read=%lld write=%lld\n",
           8LL * N * REPS, 8LL * N * REPS, 4LL * N * REPS, 4LL * N * REPS, 4LL * N * REPS);
    free(a); free(b); free(y);
    return 0;
}
