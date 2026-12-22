#!/usr/bin/env bash
# Proxy re-encryption round trips, distance error, unit costs. Parameters: ring 16384, scale 50 bit, depth 21.
# Needs python3 with numpy and scikit-learn (only to export the digits data set).
# Usage: bash scripts/run_checks.sh [build dir]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
OUT="$BUILD/out"
mkdir -p "$OUT"
python3 -P "$ROOT/exp/export_digits.py" "$OUT/digits.csv"
run() {  # <mode> [options...]: full output to $OUT/<mode>.txt, metric lines to the screen
    local mode="$1"; shift
    "$BUILD/repro" "$mode" --data "$OUT/digits.csv" "$@" > "$OUT/$mode.txt"
    grep -E "^$mode," "$OUT/$mode.txt"
}
run pre  --trials 100
run dist --trials 100
run unit --tau_inv 8    # same comparator scaling as src/main.cpp
