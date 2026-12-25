#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
APP="$ROOT/Elision.app"

echo "1/3 Building Rust real-time audio engine (autodj-engine)..."
(cd "$ROOT/engine" && cargo build --release)

echo "2/3 Building native macOS desktop shell (autodj-desktop)..."
(cd "$ROOT/desktop" && cargo build --release)

echo "3/3 Assembling $APP bundle..."
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$ROOT/desktop/target/release/autodj-desktop" "$APP/Contents/MacOS/Elision"
chmod +x "$APP/Contents/MacOS/Elision"

# Ensure macOS AppIcon.icns exists and bundle it into Resources
if [ ! -f "$ROOT/desktop/assets/AppIcon.icns" ] && [ -x "$ROOT/.venv/bin/python" ]; then
  "$ROOT/.venv/bin/python" "$ROOT/desktop/generate_icon.py"
fi
if [ -f "$ROOT/desktop/assets/AppIcon.icns" ]; then
  cp "$ROOT/desktop/assets/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
fi

# Write wrapper launcher so Finder double-click always finds AUTODJ_ROOT
mv "$APP/Contents/MacOS/Elision" "$APP/Contents/MacOS/autodj-desktop-bin"
cat > "$APP/Contents/MacOS/Elision" <<EOF
#!/usr/bin/env bash
export AUTODJ_ROOT="$ROOT"
export PATH="/opt/homebrew/bin:/usr/local/bin:\$PATH"
exec "\$(dirname "\$0")/autodj-desktop-bin" "\$@"
EOF
chmod +x "$APP/Contents/MacOS/Elision"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>zh_CN</string>
  <key>CFBundleExecutable</key><string>Elision</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleIdentifier</key><string>com.elision.console</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>Elision</string>
  <key>CFBundleDisplayName</key><string>Elision 智能 DJ 台</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
</dict>
</plist>
PLIST

touch "$APP"
echo "Built native macOS app bundle: $APP"
ls -lh "$APP/Contents/MacOS/" "$APP/Contents/Resources/"
