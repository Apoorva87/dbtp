#!/bin/sh
# SPDX-License-Identifier: MIT
# Build Linux/AArch64 versions of the shared workloads inside the guest.
# Compile flags are copied from workloads/Makefile. The *_static variants add
# only link flags: -static -no-pie and a distinct -Ttext-segment per binary, so
# each one runs at a fixed, unique address range the plugin can filter on.
set -eu
cd /mnt/host
SRC=src; BIN=bin; SYMS=syms
mkdir -p $BIN $SYMS
SCALAR_FLAGS="-O2 -g -fno-vectorize -fno-slp-vectorize -fno-builtin"
NEON_FLAGS="-O3 -g -ffast-math -fno-builtin"

st() { echo "-static -no-pie -Wl,-Ttext-segment=$1"; }

run() { echo "+ $*"; "$@"; }

for v in "" "_static"; do
  L1=""; L2=""
  if [ "$v" = "_static" ]; then
    L1=$(st 0x10000000); L2=$(st 0x20000000)
  fi
  run clang $SCALAR_FLAGS $SRC/w1_kernels.c -o $BIN/w1_scalar$v $L1
  run clang $NEON_FLAGS $SRC/w1_kernels.c -o $BIN/w2_neon$v $L2
done

run clang $SCALAR_FLAGS -include variants/weak_kernels.h $SRC/w1_kernels.c \
  -o $BIN/w1_scalar_weak_static $(st 0x50000000)
run clang $NEON_FLAGS -include variants/weak_kernels.h $SRC/w1_kernels.c \
  -o $BIN/w2_neon_weak_static $(st 0x60000000)
for b in $BIN/*_static; do
  nm -S -n -C --defined-only $b > $SYMS/$(basename $b).syms
done
for b in $BIN/*; do printf "%-26s " $b; file -b $b | cut -c1-90; done
wc -l $SYMS/*.syms
