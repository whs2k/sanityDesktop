#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${ROOT_DIR}/hardware/portable_core/build"
mkdir -p "${OUT_DIR}"

cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -dynamiclib \
    -I"${ROOT_DIR}/hardware/portable_core/include" \
    "${ROOT_DIR}/hardware/portable_core/src/sanity_dsp.c" \
    "${ROOT_DIR}/hardware/portable_core/src/sanity_fsm.c" \
    "${ROOT_DIR}/hardware/portable_core/src/sanity_tflite_micro.c" \
    -lm \
    -o "${OUT_DIR}/libsanity_core.dylib"

echo "Built portable C11 embedded core -> ${OUT_DIR}/libsanity_core.dylib"
