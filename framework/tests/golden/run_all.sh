#!/bin/sh
# SPDX-License-Identifier: MIT
# Run the golden instruction file (instructions.tsv) through each tool's own classifier.
# Each runner prints expected vs got per row and exits 1 on any mismatch; rows a tool cannot
# decode or can only size at run time are reported as such, not as mismatches.
# Known gap (2026-11-29): Frida cannot decode the SME2 vgx4 row until it has a Capstone 6 devkit, so this exits 1.
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
TSV="$ROOT/framework/tests/golden/instructions.tsv"
status=0
for runner in frida/scripts/golden.sh dynamorio/scripts/tests/golden.sh qemu/scripts/plugin/test/golden.sh; do
  echo "== $runner"
  case "$runner" in frida/*) args="--tsv $TSV" ;; *) args="$TSV" ;; esac  # Frida's runner takes --tsv
  sh "$ROOT/$runner" $args >"$ROOT/framework/build/golden-$(echo "$runner" | cut -d/ -f1).log" 2>&1
  code=$?
  grep -iE "golden|match|unsupported|mismatch" "$ROOT/framework/build/golden-$(echo "$runner" | cut -d/ -f1).log" | tail -1
  [ $code -eq 0 ] || status=1
done
exit $status
