// SPDX-License-Identifier: MIT
// timeit: run a command N times (fork/exec, stdout to /dev/null) and print
// min / median / max wall time in milliseconds. Same tool on host and guest.
// usage: timeit N cmd [args...]
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: timeit N cmd...\n"); return 2; }
    int n = atoi(argv[1]);
    double *t = calloc(n, sizeof *t);
    for (int i = 0; i < n; i++) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        pid_t p = fork();
        if (p == 0) {
            int fd = open("/dev/null", O_WRONLY);
            dup2(fd, 1);
            execvp(argv[2], argv + 2);
            _exit(127);
        }
        int st;
        waitpid(p, &st, 0);
        clock_gettime(CLOCK_MONOTONIC, &b);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) { fprintf(stderr, "command failed\n"); return 1; }
        t[i] = (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
    }
    qsort(t, n, sizeof *t, cmp);
    printf("timeit n=%d min_ms=%.3f median_ms=%.3f max_ms=%.3f cmd=%s\n",
           n, t[0], t[n / 2], t[n - 1], argv[2]);
    return 0;
}
