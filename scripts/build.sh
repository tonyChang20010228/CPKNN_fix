#!/usr/bin/env bash
# Usage: bash scripts/build.sh [OpenFHE install prefix] [build dir]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${1:-/usr/local}"
BUILD="${2:-$ROOT/build}"
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_PREFIX_PATH="$PREFIX"
cmake --build "$BUILD" -j "$(nproc)"
