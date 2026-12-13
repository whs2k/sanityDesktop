#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MACOS_DIR="${ROOT_DIR}/macos_app"
DIST_DIR="${MACOS_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/Sanity.app"

echo "1. Building portable C11 embedded core shared library..."
"${MACOS_DIR}/scripts/build_portable_core.sh"

echo "2. Building Swift 6 release binaries (SanityApp & SanityAudioTapCLI)..."
cd "${MACOS_DIR}"
swift build -c release

BIN_DIR="$(swift build -c release --show-bin-path)"

echo "3. Assembling Sanity.app bundle -> ${APP_BUNDLE}"
rm -rf "${APP_BUNDLE}"
mkdir -p "${APP_BUNDLE}/Contents/MacOS"
mkdir -p "${APP_BUNDLE}/Contents/Resources"

cp "${BIN_DIR}/SanityApp" "${APP_BUNDLE}/Contents/MacOS/SanityApp"
cp "${MACOS_DIR}/Info.plist" "${APP_BUNDLE}/Contents/Info.plist"

TFLITE_MODEL="${ROOT_DIR}/ml/artifacts/sanity_ad_detector_int8.tflite"
if [[ -f "${TFLITE_MODEL}" ]]; then
    cp "${TFLITE_MODEL}" "${APP_BUNDLE}/Contents/Resources/sanity_ad_detector_int8.tflite"
    echo "   Bundled INT8 model: ${TFLITE_MODEL}"
fi

echo "4. Ad-hoc signing Sanity.app for macOS Core Audio TCC identity..."
codesign --force --deep --sign - "${APP_BUNDLE}"

echo "Built Sanity.app successfully at ${APP_BUNDLE}"
