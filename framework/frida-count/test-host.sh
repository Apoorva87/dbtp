#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
src=$root/framework/frida-count
out=$root/framework/build/frida-count
# FRIDA_COUNT_DEVKIT names a self-contained Frida Gum devkit (the release bootstrap builds one at
# frida/build/devkit). Without one, use this checkout's frida-gum build tree and its SDK headers.
devkit=${FRIDA_COUNT_DEVKIT:-}
extra=""
if [ -z "$devkit" ] && [ -f "$root/frida/build/devkit/frida-gum.h" ]; then devkit=$root/frida/build/devkit; fi
if [ -z "$devkit" ]; then
  gum_build=$root/frida/build/frida-gum
  sdk=$root/frida/build/deps/sdk-macos-arm64
  devkit=$gum_build/gum/devkit
  test -f "$sdk/include/capstone/capstone.h"
  test -f "$sdk/include/glib-2.0/glib.h"
  extra="-isystem $gum_build -isystem $sdk/include/capstone -isystem $sdk/include/glib-2.0 -isystem $sdk/lib/glib-2.0/include"
fi
test -f "$devkit/frida-gum.h"
test -f "$devkit/libfrida-gum.a"
mkdir -p "$out"
set -x
xcrun clang -arch arm64 -O2 -Wall -Wextra -Werror -std=c11 -D_DARWIN_C_SOURCE \
  -isystem "$devkit" $extra \
  "$src/test_count.c" "$src/count_core.c" "$devkit/libfrida-gum.a" \
  -lresolv -lc++ -lc++abi -framework Foundation -framework CoreFoundation -lobjc \
  -o "$out/host-test"
"$out/host-test" > "$out/host-blocks.json"
PYTHONPATH="$root/framework" python3.11 -B "$src/verify_host.py" "$out/host-blocks.json"
