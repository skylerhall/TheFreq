#!/bin/bash
# ============================================================
#  The Freq — one-click installer for macOS
#  (Neural Bass-Music Engine — formerly "SampleMatch")
#
#  Double-click this file. It will:
#    1. Check for Python 3.10–3.12 (offers Homebrew install if missing)
#    2. Copy the app to ~/Library/Application Support/The Freq
#    3. Create a private environment and install dependencies
#    4. Create The Freq.app in /Applications
#    5. Launch it
#
#  After this, The Freq is a normal app: Launchpad, Spotlight,
#  Dock — one click to run. Re-running this installer updates it.
#
#  Note: app data (library index, generated audio, exports, models)
#  lives at ~/.samplematch regardless of the app's display name —
#  that path is unchanged so nothing is lost if you installed this
#  before the rename.
# ============================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
SUPPORT="$HOME/Library/Application Support/The Freq"
APP_DIR="/Applications/The Freq.app"
LOG="$HOME/Library/Logs/TheFreq-install.log"

say() { echo ""; echo "==> $1"; }

echo "The Freq installer — log: $LOG" | tee "$LOG"

# ---- 1. find a suitable python (numba needs <= 3.12) ----
PY=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    ver=$("$cand" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    case "$ver" in
      3.10|3.11|3.12) PY="$cand"; break ;;
    esac
  fi
done

if [ -z "$PY" ]; then
  say "No compatible Python found (need 3.10–3.12)."
  if command -v brew >/dev/null 2>&1; then
    read -r -p "Install python@3.12 with Homebrew now? [y/N] " ans
    if [[ "$ans" =~ ^[Yy]$ ]]; then
      brew install python@3.12 | tee -a "$LOG"
      PY="python3.12"
    fi
  fi
  if [ -z "$PY" ]; then
    echo "Please install Python 3.12 (https://www.python.org/downloads/) and re-run."
    exit 1
  fi
fi
say "Using $($PY --version)"

# ---- 2. copy app code ----
say "Installing to: $SUPPORT"
mkdir -p "$SUPPORT"
rsync -a --delete "$SRC_DIR/app" "$SUPPORT/" >>"$LOG" 2>&1
cp -f "$SRC_DIR/launcher.py" "$SRC_DIR/requirements.txt" "$SUPPORT/" >>"$LOG" 2>&1
if [ -f "$SRC_DIR/requirements-neural.txt" ]; then
  cp -f "$SRC_DIR/requirements-neural.txt" "$SUPPORT/" >>"$LOG" 2>&1
fi

# ---- 3. environment + dependencies ----
say "Setting up environment (first run takes a few minutes)…"
cd "$SUPPORT"
if [ ! -d ".venv" ]; then
  "$PY" -m venv .venv >>"$LOG" 2>&1
fi
./.venv/bin/pip install --upgrade pip >>"$LOG" 2>&1
./.venv/bin/pip install -r requirements.txt >>"$LOG" 2>&1

# ---- 4. build the .app wrapper ----
say "Creating The Freq.app in /Applications…"
TARGET="$APP_DIR"
if ! mkdir -p "$TARGET/Contents/MacOS" 2>/dev/null; then
  TARGET="$HOME/Applications/The Freq.app"   # fallback: no admin rights
  mkdir -p "$TARGET/Contents/MacOS"
fi

cat > "$TARGET/Contents/MacOS/TheFreq" << RUNEOF
#!/bin/bash
cd "$SUPPORT"
exec ./.venv/bin/python launcher.py >> "\$HOME/Library/Logs/TheFreq.log" 2>&1
RUNEOF
chmod +x "$TARGET/Contents/MacOS/TheFreq"

cat > "$TARGET/Contents/Info.plist" << 'PLISTEOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>The Freq</string>
  <key>CFBundleDisplayName</key><string>The Freq</string>
  <key>CFBundleIdentifier</key><string>local.thefreq.app</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>TheFreq</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
PLISTEOF

# ---- 4b. optional: neural backend (Tier 1 MusicGen, ~3 GB) ----
read -r -p "Install the neural generation backend (MusicGen, ~3 GB download)? [y/N] " nans
if [[ "$nans" =~ ^[Yy]$ ]]; then
  ./.venv/bin/pip install -r requirements-neural.txt | tee -a "$LOG"
fi

# ---- 5. optional: ffmpeg for mp3/m4a decoding ----
if ! command -v ffmpeg >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
  say "Note: ffmpeg not found (needed for MP3/M4A files and best results with streaming links)."
  read -r -p "Install ffmpeg with Homebrew? [y/N] " ans
  if [[ "$ans" =~ ^[Yy]$ ]]; then
    brew install ffmpeg | tee -a "$LOG"
  fi
fi

say "Done. Launching The Freq…"
open "$TARGET"
echo ""
echo "Installed:  $TARGET"
echo "App data:   $SUPPORT"
echo "Run log:    ~/Library/Logs/TheFreq.log"
echo ""
echo "You can close this window."
