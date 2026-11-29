#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
DK="$ROOT/build/devkit"
OUT="$ROOT/build/fprof_v2/fprof_v2.dylib"
test -f "$DK/libfrida-gum.a" || { echo "Run bootstrap/fetch.py frida first." >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
xcrun clang -O2 -g -shared -fPIC -fblocks -I"$DK" "$ROOT/scripts/fprof_v2.c" -o "$OUT" \
  -L"$DK" -lfrida-gum -lresolv -lc++ -lc++abi \
  -framework Foundation -framework CoreFoundation -framework Security -lobjc
codesign -f -s - "$OUT"
