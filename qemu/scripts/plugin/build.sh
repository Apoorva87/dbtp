#!/bin/sh
# SPDX-License-Identifier: MIT
# Build dbtprof.c as a QEMU plugin bundle, with the flags meson uses for the
# contrib plugins on this host (see build/qemu/build.ninja).
#
# The SME and SVE decoders are QEMU's own: decodetree.py (from the pinned
# qemu/src) turns target/arm/tcg/{sme,sve}.decode into decode-*.c.inc, and
# gen_trans.py writes the trans_* functions classify.h and decode_sve.c need.
# Generated files land in build/plugins/gen.
#
# Also builds test/classify_test (the classifier checked against
# framework/docs/flop-policy.md, with capstone text as QEMU produces it) and
# test/branch_test (branch.h, the call-path decoder, checked against objdump
# by test/branch_test.sh).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
Q=$HERE/../../src
OUT=$HERE/../../build/plugins
GEN=$OUT/gen
PY=${PYTHON:-$HERE/../../build/qemu/pyvenv/bin/python3}
mkdir -p "$OUT" "$GEN"
for d in sme sve; do
    "$PY" "$Q/scripts/decodetree.py" --static-decode=dbtp_decode_$d \
        -o "$GEN/decode-$d.c.inc" "$Q/target/arm/tcg/$d.decode"
    "$PY" "$HERE/gen_trans.py" "$GEN/decode-$d.c.inc" > "$GEN/$d-trans.c.inc"
done
CFLAGS="-O2 -g -std=gnu11 -Wall -I$HERE -I$GEN $(pkg-config --cflags glib-2.0)"
cc $CFLAGS -fPIC -I"$Q/include/plugins" \
   -bundle -Wl,-undefined,dynamic_lookup $(pkg-config --libs glib-2.0) \
   "$HERE/dbtprof.c" "$HERE/decode_sve.c" -o "$OUT/libdbtprof.dylib"
echo "built $OUT/libdbtprof.dylib"
cc $CFLAGS $(pkg-config --cflags capstone) \
   "$HERE/test/classify_test.c" "$HERE/decode_sve.c" -o "$OUT/classify_test" \
   $(pkg-config --libs glib-2.0 capstone)
echo "built $OUT/classify_test"
cc -O2 -g -std=gnu11 -Wall -I$HERE "$HERE/test/branch_test.c" -o "$OUT/branch_test"
echo "built $OUT/branch_test"
