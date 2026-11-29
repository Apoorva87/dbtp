#!/bin/bash
# SPDX-License-Identifier: MIT
# Configure and build DynamoRIO from dynamorio/src into dynamorio/build/<variant>.
# Usage: scripts/build.sh <variant> [extra cmake args...]
#   variant: release | debug (debug adds -DDEBUG=ON)
# Logs: logs/build-<variant>-configure.log, logs/build-<variant>-ninja.log (tail kept small).
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VARIANT=${1:?variant}
shift
BUILD=$ROOT/build/$VARIANT
LOGS=$ROOT/logs
mkdir -p "$BUILD" "$LOGS"
case "$VARIANT" in
  debug*) DBG=ON ;;
  *) DBG=OFF ;;
esac
CMAKE_ARGS=(-G Ninja -DDEBUG=$DBG -DBUILD_DOCS=OFF -DBUILD_TESTS=OFF "$@")
echo "cmake ${CMAKE_ARGS[*]} $ROOT/src" > "$LOGS/build-$VARIANT-configure.log"
START=$(date +%s)
( cd "$BUILD" && cmake "${CMAKE_ARGS[@]}" "$ROOT/src" ) >> "$LOGS/build-$VARIANT-configure.log" 2>&1
RC=$?
END=$(date +%s)
echo "configure exit=$RC seconds=$((END-START))" | tee -a "$LOGS/build-$VARIANT-configure.log"
[ $RC -ne 0 ] && exit $RC
START=$(date +%s)
( cd "$BUILD" && ninja -k 0 ) > "$LOGS/build-$VARIANT-ninja.big.log" 2>&1
RC=$?
END=$(date +%s)
echo "ninja exit=$RC seconds=$((END-START))" | tee -a "$LOGS/build-$VARIANT-ninja.big.log"
# Keep a small log: errors plus the tail.
{ echo "== FAILED/error lines"; grep -n -E "FAILED|error:" "$LOGS/build-$VARIANT-ninja.big.log" | head -80;
  echo "== tail"; tail -30 "$LOGS/build-$VARIANT-ninja.big.log"; } > "$LOGS/build-$VARIANT-ninja.log"
SZ=$(wc -c < "$LOGS/build-$VARIANT-ninja.big.log")
if [ "$SZ" -lt 1000000 ]; then mv "$LOGS/build-$VARIANT-ninja.big.log" "$LOGS/build-$VARIANT-ninja-full.log"; fi
exit $RC
