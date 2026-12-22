#!/usr/bin/env bash
# Encrypted filter prototype on small inputs (depth 55; about 11 min for n=16 and 23 min for n=32 on 16 threads).
# Usage: bash scripts/run_filter.sh [build dir]     (run scripts/run_checks.sh first: it exports digits.csv)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
OUT="$BUILD/out"
"$BUILD/qs_filter" --data "$OUT/digits.csv" --n 16 --queries 2 --T 8 --Kt 4 --kcap 8  --k 3 --compact 1 --sharpen 6 | tee "$OUT/qs_n16.txt"
"$BUILD/qs_filter" --data "$OUT/digits.csv" --n 32 --queries 2 --T 8 --Kt 8 --kcap 16 --k 5 --compact 1 --sharpen 6 | tee "$OUT/qs_n32.txt"
