#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
src=$root/framework/frida-count
out=$root/framework/build/frida-count-image-validation
devkit=${FRIDA_COUNT_DEVKIT:-"$root/frida/build/devkit"}
test -f "$devkit/frida-gum.h"
test -f "$devkit/libfrida-gum.a"
mkdir -p "$out"
set -x
xcrun clang -arch arm64 -O2 -Wall -Wextra -Werror -std=c11 -D_DARWIN_C_SOURCE \
  -isystem "$devkit" \
  -dynamiclib "$src/fprof_count.c" "$src/count_core.c" "$src/count_image.c" "$devkit/libfrida-gum.a" \
  -lresolv -lc++ -lc++abi -framework Foundation -framework CoreFoundation -lobjc \
  -o "$out/fprof_count.dylib"
codesign --verify --strict "$out/fprof_count.dylib"
