#!/usr/bin/env bash
set -euo pipefail

# Go to the folder where this script lives
cd "$(dirname "$0")"

APP_NAME="FabStack"
DIST_DIR="dist"

BUILD_VENV="build/venv"
ARCH="$(uname -m)"
DMG_NAME="${APP_NAME}-macOS-${ARCH}.dmg"

echo ">>> Creating a separate build environment..."
python3 -m venv --clear "${BUILD_VENV}"
source "${BUILD_VENV}/bin/activate"

echo ">>> Upgrading pip..."
pip install --upgrade pip

echo ">>> Installing Python dependencies (including PyInstaller)..."
python -m pip install -r requirements.txt "pyinstaller>=6.10,<7"

# Pip prefers packages for the macOS of this machine. Use the ones for macOS 11,
# so the app also opens on older Macs.
echo ">>> Selecting packages that support macOS 11 and later..."
NUMPY_VERSION="$(python -c 'import numpy; print(numpy.__version__)')"
python -m pip download "numpy==${NUMPY_VERSION}" --no-deps --only-binary=:all: \
  --platform "macosx_11_0_${ARCH}" --platform "macosx_10_15_${ARCH}" -d build/wheels
python -m pip install --force-reinstall --no-deps build/wheels/numpy-*.whl

# Several published versions after 0.3.30 are damaged archives. Check before updating.
echo ">>> Installing the local-AI runtime (prebuilt, for macOS 11 and later)..."
python -m pip install "llama-cpp-python==0.3.30" --only-binary llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal

echo ">>> Building macOS .app bundle with PyInstaller..."
python -m PyInstaller --clean --noconfirm FabStack.spec

if [ ! -d "${DIST_DIR}/${APP_NAME}.app" ]; then
    echo "ERROR: ${DIST_DIR}/${APP_NAME}.app not found after build."
    exit 1
fi

echo ">>> Preparing and verifying a clean signed bundle..."
STAGING_DIR=$(mktemp -d "/private/tmp/${APP_NAME}-release.XXXXXX")
trap 'rm -rf "${STAGING_DIR}"' EXIT
ditto --norsrc --noextattr \
  "${DIST_DIR}/${APP_NAME}.app" \
  "${STAGING_DIR}/${APP_NAME}.app"
xattr -cr "${STAGING_DIR}/${APP_NAME}.app"
codesign --force --deep --sign - "${STAGING_DIR}/${APP_NAME}.app"
codesign --verify --deep --strict "${STAGING_DIR}/${APP_NAME}.app"
ln -s /Applications "${STAGING_DIR}/Applications"

echo ">>> Creating compressed DMG image ${DMG_NAME}..."
hdiutil create \
  -volname "${APP_NAME}" \
  -srcfolder "${STAGING_DIR}" \
  -ov \
  -format UDZO \
  "${DIST_DIR}/${DMG_NAME}"

echo
echo "✅ Build complete."
echo "You can distribute ${DIST_DIR}/${DMG_NAME} to macOS users."
echo "End users just need to:"
echo "  1) Open the DMG"
echo "  2) Drag ${APP_NAME}.app into /Applications"
echo "  3) Double-click ${APP_NAME}.app to run"
