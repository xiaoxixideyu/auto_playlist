#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x "engine/target/release/autodj-engine" ]; then
  echo "Building Rust real-time audio engine..."
  (cd engine && cargo build --release)
fi

echo "Starting Elision Live Console at http://127.0.0.1:8765 ..."
exec .venv/bin/python -m autodj.live.server --port 8765 --open
