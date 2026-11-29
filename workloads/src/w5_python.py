# SPDX-License-Identifier: MIT
"""Shared test workload: pure-Python functions with known call counts.

Run with a CPython 3.12+ interpreter. Under a native binary instrumentation
tool, most time shows up inside the interpreter loop rather than in these
functions; whether a tool can attribute work back to them is part of the test.
"""

N = 2000
REPS = 50


def dot(a, b):
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def scale(a, alpha):
    return [alpha * x for x in a]


def fib(k):
    return k if k < 2 else fib(k - 1) + fib(k - 2)


def main():
    a = [i * 0.5 for i in range(N)]
    b = [1.0 / (i + 1) for i in range(N)]
    acc = 0.0
    for _ in range(REPS):
        acc += dot(a, b)
        a = scale(a, 1.0000001)
    f = fib(18)
    print(f"result acc={acc:.6f} fib={f}")
    print(f"expected calls: dot={REPS} scale={REPS} fib=8361 main=1")
    print(f"expected Python-level float ops: dot={2 * N * REPS} scale={N * REPS}")


if __name__ == "__main__":
    main()
