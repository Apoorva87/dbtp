// SPDX-License-Identifier: MIT
// Shared test workload: one single-precision matrix multiply through Apple's
// Accelerate framework. On M4 chips Accelerate may run this on SME or on a
// separate matrix unit; which one is part of what the tools should reveal.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>

#define M 256
#define K 256
#define NN 256

int main(void) {
    float *a = malloc(sizeof(float) * M * K);
    float *b = malloc(sizeof(float) * K * NN);
    float *c = malloc(sizeof(float) * M * NN);
    for (int i = 0; i < M * K; i++) a[i] = (float)(i % 10) * 0.1f;
    for (int i = 0; i < K * NN; i++) b[i] = (float)(i % 7) * 0.2f;
    for (int i = 0; i < M * NN; i++) c[i] = 0.0f;

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, NN, K,
                1.0f, a, K, b, NN, 0.0f, c, NN);

    printf("result c[0]=%.4f c[last]=%.4f\n", c[0], c[M * NN - 1]);
    printf("expected FLOPs (single precision): sgemm=%lld (2*M*N*K, M=N=K=256)\n",
           2LL * M * NN * K);
    free(a); free(b); free(c);
    return 0;
}
