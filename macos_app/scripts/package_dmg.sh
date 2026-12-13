#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MACOS_DIR="${ROOT_DIR}/macos_app"
DIST_DIR="${MACOS_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/Sanity.app"
STAGING_DIR="${DIST_DIR}/dmg_staging"
DMG_OUT="${DIST_DIR}/Sanity-0.1.0-macOS-arm64.dmg"

if [[ ! -d "${APP_BUNDLE}" ]]; then
    "${MACOS_DIR}/scripts/build_app.sh"
fi

rm -rf "${STAGING_DIR}" "${DMG_OUT}"
mkdir -p "${STAGING_DIR}"
cp -R "${APP_BUNDLE}" "${STAGING_DIR}/Sanity.app"
ln -s /Applications "${STAGING_DIR}/Applications"

hdiutil create \
    -volname "Sanity" \
    -srcfolder "${STAGING_DIR}" \
    -ov \
    -format UDZO \
    "${DMG_OUT}"

rm -rf "${STAGING_DIR}"
echo "Packaged distributable DMG -> ${DMG_OUT}"
