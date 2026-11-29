// SPDX-License-Identifier: MIT
#include <pthread.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

extern int count_suite(void *);
extern int count_worker(void);
extern void count_memory(void *);
extern unsigned count_dczid(void);
extern void count_zero(void *);

struct thread_input { atomic_int *start; int value; };
static void *worker(void *context)
{
    struct thread_input *input = context;
    while (!atomic_load_explicit(input->start, memory_order_acquire)) {}
    input->value = count_worker();
    return NULL;
}

int main(void)
{
    alignas(2048) unsigned char data[2048] = {0};
    int value = count_suite(data);
    count_memory(data);
    unsigned dczid = count_dczid();
    unsigned zero_bytes = dczid & 16 ? 0 : 4u << (dczid & 15);
    if (zero_bytes > sizeof data)
        return 1;
    if (zero_bytes)
        count_zero(data);

    atomic_int start = 0;
    struct thread_input inputs[2] = {{&start, 0}, {&start, 0}};
    pthread_t threads[2];
    for (int i = 0; i < 2; ++i)
        if (pthread_create(&threads[i], NULL, worker, &inputs[i]))
            return 2;
    atomic_store_explicit(&start, 1, memory_order_release);
    for (int i = 0; i < 2; ++i)
        if (pthread_join(threads[i], NULL))
            return 3;
    printf("suite=%d workers=%d,%d zero_bytes=%u\n",
           value, inputs[0].value, inputs[1].value, zero_bytes);
    return value != 60 || inputs[0].value != 64 || inputs[1].value != 64;
}
