#!/usr/bin/env bash
# Download MediaPipe .task models into models/ (not committed).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$ROOT/models"
mkdir -p "$MODELS_DIR"

BASE="https://storage.googleapis.com/mediapipe-models"
declare -a MODELS=(
  "face_landmarker.task|$BASE/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
  "hand_landmarker.task|$BASE/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

for entry in "${MODELS[@]}"; do
  name="${entry%%|*}"
  url="${entry#*|}"
  dest="$MODELS_DIR/$name"
  if [[ -s "$dest" && "${FORCE:-0}" != "1" ]]; then
    echo "✓ $name sudah ada (FORCE=1 untuk unduh ulang)"
    continue
  fi
  echo "↓ Mengunduh $name ..."
  tmp="$dest.part"
  curl -fL --retry 3 --progress-bar -o "$tmp" "$url"
  mv "$tmp" "$dest"
  echo "✓ $name ($(du -h "$dest" | cut -f1))"
done
