#!/usr/bin/env bash
# PLAINTEXT simulation of the filter on digits, MNIST and Covertype (no encryption involved).
# Needs python3 (>=3.11) with numpy and scikit-learn; downloads MNIST (openml.org) and Covertype on first use.
# Usage: bash scripts/run_sim.sh [n_queries] [data dir]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${2:-$ROOT/build/datasets}"
OUT="$ROOT/build/out"
mkdir -p "$DATA" "$OUT"
for ds in digits mnist covtype; do
    python3 -P "$ROOT/exp/sim_safe_filter.py" "$ds" "$DATA" "$OUT" "${1:-100}"
done
