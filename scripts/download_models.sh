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

# ---------------------------------------------------------------------------
# Model STT lokal (faster-whisper, format CTranslate2). Diunduh sekali; saat
# runtime model dimuat dengan local_files_only=True (tanpa jaringan).
# Pilih ukuran lewat GESTRA_STT_MODEL di .env atau variabel STT_MODEL.
# ---------------------------------------------------------------------------
STT_MODEL="${STT_MODEL:-}"
if [[ -z "$STT_MODEL" && -f "$ROOT/.env" ]]; then
  STT_MODEL="$(grep -E '^GESTRA_STT_MODEL=' "$ROOT/.env" | head -1 | cut -d= -f2 | awk '{print $1}')" || true
fi
STT_MODEL="${STT_MODEL:-small}"
STT_DIR="$MODELS_DIR/stt/faster-whisper-$STT_MODEL"
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="python3"

if [[ -s "$STT_DIR/model.bin" && "${FORCE:-0}" != "1" ]]; then
  echo "✓ STT faster-whisper-$STT_MODEL sudah ada"
else
  echo "↓ Mengunduh STT faster-whisper-$STT_MODEL ..."
  "$PYTHON" - "$STT_MODEL" "$STT_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

size, dest = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=f"Systran/faster-whisper-{size}",
    local_dir=dest,
    allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*",
                    "preprocessor_config.json"],
)
PY
  echo "✓ STT faster-whisper-$STT_MODEL ($(du -sh "$STT_DIR" | cut -f1))"
fi
