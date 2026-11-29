#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
src=$root/framework/frida-count
out=$root/framework/build/frida-count
devkit=${FRIDA_COUNT_DEVKIT:-"$root/frida/build/devkit"}
test -f "$devkit/frida-gum.h"
test -f "$devkit/libfrida-gum.a"
mkdir -p "$out"
set -x
xcrun clang -arch arm64 -O2 -Wall -Wextra -Werror -std=c11 -D_DARWIN_C_SOURCE \
  -isystem "$devkit" \
  "$src/test_count.c" "$src/count_core.c" "$devkit/libfrida-gum.a" \
  -lresolv -lc++ -lc++abi -framework Foundation -framework CoreFoundation -lobjc \
  -o "$out/host-test"
"$out/host-test" > "$out/host-blocks.json"
PYTHONPATH="$root/framework" python3.11 -B "$src/verify_host.py" "$out/host-blocks.json"
