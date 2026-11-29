#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
src=$root/framework/frida-count
out=$root/framework/build/frida-count-image-validation
mkdir -p "$out"
set -x
xcrun clang -arch arm64 -O2 -Wall -Wextra -Werror -std=c11 -D_DARWIN_C_SOURCE \
  "$src/test_image.c" "$src/count_image.c" -o "$out/test-image"
"$out/test-image" "$root/workloads/bin/w1_scalar" "$root/workloads/bin/w2_neon"
