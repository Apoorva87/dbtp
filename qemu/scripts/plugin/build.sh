#!/bin/sh
# SPDX-License-Identifier: MIT
# Build dbtprof.c as a QEMU plugin bundle, with the flags meson uses for the
# contrib plugins on this host (see build/qemu/build.ninja).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
Q=$HERE/../../src
OUT=$HERE/../../build/plugins
mkdir -p "$OUT"
cc -O2 -g -std=gnu11 -Wall -fPIC -I"$Q/include/plugins" $(pkg-config --cflags glib-2.0) \
   -bundle -Wl,-undefined,dynamic_lookup $(pkg-config --libs glib-2.0) \
   "$HERE/dbtprof.c" -o "$OUT/libdbtprof.dylib"
echo "built $OUT/libdbtprof.dylib"
