#!/usr/bin/env bash
# Reassembles / fetches the large model assets needed to BUILD the app.
# The Gura net_g already ships in the repo as split parts under
# app/src/main/assets/models and is concatenated on-device at first run,
# so a normal Gradle build needs nothing extra. This script is only for
# regenerating the model from scratch (see export_gura_onnx.py).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PARTS_DIR="$HERE/app/src/main/assets/models"

echo "Verifying committed Gura model parts reassemble correctly..."
cat "$PARTS_DIR"/gura_talk_v2.onnx.part0* > /tmp/_gura_check.onnx
GOT="$(sha256sum /tmp/_gura_check.onnx | awk '{print $1}')"
WANT="$(cat "$PARTS_DIR/gura_talk_v2.onnx.sha256")"
rm -f /tmp/_gura_check.onnx
if [ "$GOT" = "$WANT" ]; then
  echo "OK: parts reassemble to $GOT"
else
  echo "MISMATCH: got $GOT want $WANT" >&2
  exit 1
fi
echo "Nothing else to prepare. Run: ./gradlew :app:assembleDebug"
