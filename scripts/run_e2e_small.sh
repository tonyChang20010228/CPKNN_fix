#!/usr/bin/env bash
# Smallest end-to-end run through src/: M=2 clouds, 2 records each, 6 queries.
# Parameters: ring 32768, scale 45 bit, depth 52 (about 4 min and 7 GB RAM on 16 threads).
# Usage: bash scripts/run_e2e_small.sh [build dir]     (run scripts/run_checks.sh first: it exports digits.csv)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
OUT="$BUILD/out"
"$BUILD/repro" e2e --data "$OUT/digits.csv" --clouds 2 --n 2 --queries 6 --k 3 \
    --ring 32768 --scale 45 --depth 52 > "$OUT/e2e.txt"
grep -E '^e2e,|^# q' "$OUT/e2e.txt"
