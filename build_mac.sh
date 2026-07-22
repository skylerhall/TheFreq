#!/bin/bash
# Build TheFreq.app and a .dmg — RUN THIS ON YOUR MAC.
#
#   ./build_mac.sh
#
# If the app still exits on launch, run it from Terminal to see errors live:
#   dist/TheFreq.app/Contents/MacOS/TheFreq
# and check the crash log:
#   cat ~/Library/Logs/TheFreq.log
set -euo pipefail

rm -rf .venv-build build dist
python3 -m venv .venv-build
source .venv-build/bin/activate
pip install -r requirements.txt pyinstaller

# --collect-all pulls in code+data+binaries; librosa's lazy_loader and
# numba's compiled bits are what silently kill windowed builds.
pyinstaller --noconfirm --windowed --name TheFreq \
  --add-data "app/static:app/static" \
  --collect-all librosa \
  --collect-all lazy_loader \
  --collect-all numba \
  --collect-all llvmlite \
  --collect-all soundfile \
  --collect-all audioread \
  --collect-submodules scipy \
  --hidden-import "sklearn.utils._typedefs" \
  launcher.py

# Smoke-test the bundled binary before packaging (10s then kill)
echo "Smoke test..."
(dist/TheFreq.app/Contents/MacOS/TheFreq &) ; APP_PID=$!
sleep 8
if curl -sf "http://127.0.0.1:8756/api/index/status" > /dev/null; then
  echo "Smoke test passed — server responded."
else
  echo "WARNING: server did not respond. Check ~/Library/Logs/TheFreq.log"
fi
pkill -f "TheFreq.app/Contents/MacOS/TheFreq" || true

# Stage and build the DMG
rm -rf dist/dmg && mkdir -p dist/dmg
cp -R dist/TheFreq.app dist/dmg/
ln -s /Applications dist/dmg/Applications
hdiutil create -volname "TheFreq" -srcfolder dist/dmg -ov -format UDZO dist/TheFreq.dmg

echo ""
echo "Done → dist/TheFreq.dmg"
echo "Unsigned build: first launch is right-click TheFreq.app → Open."
