# SPDX-License-Identifier: MIT
# Builds the shared test workloads into bin/. Run `make` then `make run` for
# native baselines (no instrumentation). Tool reports compare against these.
CC := clang
CXX := clang++
SRC := src
BIN := bin
# -fno-builtin keeps the copy loop a loop instead of a memcpy call.
SCALAR_FLAGS := -O2 -g -fno-vectorize -fno-slp-vectorize -fno-builtin
NEON_FLAGS := -O3 -g -ffast-math -fno-builtin
PY := .venv/bin/python

.PHONY: all run clean venv

all: $(BIN)/w1_scalar $(BIN)/w2_neon $(BIN)/w4_accelerate \
     $(BIN)/w9_threads $(BIN)/w10_memory $(BIN)/w11_fp32

$(BIN)/w1_scalar: $(SRC)/w1_kernels.c
	@mkdir -p $(BIN)
	$(CC) $(SCALAR_FLAGS) $< -o $@

$(BIN)/w2_neon: $(SRC)/w1_kernels.c
	@mkdir -p $(BIN)
	$(CC) $(NEON_FLAGS) $< -o $@

$(BIN)/w4_accelerate: $(SRC)/w4_accelerate.c
	@mkdir -p $(BIN)
	$(CC) -O2 -g $< -framework Accelerate -o $@

# Blind-spot workloads added after the 2026-11-29 review: threads, library memory, FP32.
$(BIN)/w9_threads: $(SRC)/w9_threads.c
	@mkdir -p $(BIN)
	$(CC) $(SCALAR_FLAGS) $< -lpthread -o $@

# Builtins stay on here: the point is libc's memcpy/memset/bzero.
$(BIN)/w10_memory: $(SRC)/w10_memory.c
	@mkdir -p $(BIN)
	$(CC) -O2 -g $< -o $@

$(BIN)/w11_fp32: $(SRC)/w11_fp32.c
	@mkdir -p $(BIN)
	$(CC) $(NEON_FLAGS) $< -o $@

venv:
	uv venv --python 3.14 .venv
	uv pip install --python $(PY) --require-hashes -r w8-mlx-lm.requirements.txt

run: all
	$(BIN)/w1_scalar
	$(BIN)/w2_neon
	$(BIN)/w4_accelerate
	$(BIN)/w9_threads
	$(BIN)/w10_memory
	$(BIN)/w11_fp32
	$(PY) $(SRC)/w5_python.py
	$(PY) $(SRC)/w6_mlx.py

clean:
	rm -f $(BIN)/*
