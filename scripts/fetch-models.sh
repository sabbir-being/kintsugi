#!/usr/bin/env bash
# Downloads the AI models, checks them, and writes the browser-ready files to public/models.
# Needs: bash (Git Bash on Windows), curl, and Python 3 (python3, python or py). Run from the project folder: npm run models
set -euo pipefail

CACHE=".model-cache"
OUT="public/models"
mkdir -p "$CACHE" "$OUT"

FF="https://github.com/facefusion/facefusion-assets/releases/download"
ESR="https://github.com/xinntao/Real-ESRGAN/releases/download"

# name | url | sha256
MODELS="
gfpgan_1.4.onnx|$FF/models-3.0.0/gfpgan_1.4.onnx|accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385
ddcolor.onnx|$FF/models-3.0.0/ddcolor.onnx|dd6156f056d0690891ef35f9ee87176d4d976ab19bbd36e57d18e841e064d797
yunet_2023_mar.onnx|$FF/models-3.4.0/yunet_2023_mar.onnx|490d79bc15c0e958d91c999c566c6a338b310ead96e0274dd004e59dd6abecb9
realesr-general-x4v3.pth|$ESR/v0.2.5.0/realesr-general-x4v3.pth|8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292
migan_traced.pt|https://github.com/Sanster/models/releases/download/migan/migan_traced.pt|038b82d90416f1d1af232486d76d07665aecdd988e0f16090b1e11a61820b800
"

# The scratch finder sits inside a 2 GB zip of Microsoft's checkpoints. Only its own file is downloaded.
BOPB_ZIP="https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip"
BOPB_MEMBER="checkpoints/detection/FT_Epoch_latest.pt"
BOPB_HASH="b2d7ab04e9b3885c6b1991bb7a0b823129dd6e3ac078a9fd059ebd2a7ba59a95"

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

echo "$MODELS" | while IFS='|' read -r name url hash; do
  [ -z "$name" ] && continue
  file="$CACHE/$name"
  if [ -f "$file" ] && [ "$(sha "$file")" = "$hash" ]; then
    echo "Have $name"
    continue
  fi
  echo "Downloading $name"
  curl -fL --retry 3 -o "$file.part" "$url"
  if [ "$(sha "$file.part")" != "$hash" ]; then
    echo "Checksum mismatch for $name, stopping." >&2
    rm -f "$file.part"
    exit 1
  fi
  mv "$file.part" "$file"
done

# Windows usually has `python` (or the `py` launcher) and no `python3`.
PY=""
for cand in python3 python py; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys; sys.exit(sys.version_info < (3, 8))" >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3 wasn't found. Install it from https://www.python.org and run this again." >&2
  exit 1
fi

"$PY" -c "import onnx, numpy" 2>/dev/null || "$PY" -m pip install --user onnx numpy
"$PY" tools/convert_models.py "$CACHE" "$OUT"

# ---- Crack and scratch repair models (need PyTorch to convert) ----
DET="$CACHE/bopb_detection.pt"
if [ ! -f "$DET" ] || [ "$(sha "$DET")" != "$BOPB_HASH" ]; then
  echo "Downloading the scratch finder (about 450 MB)"
  "$PY" tools/remote_zip.py "$BOPB_ZIP" "$BOPB_MEMBER" "$DET.part"
  if [ "$(sha "$DET.part")" != "$BOPB_HASH" ]; then
    echo "Checksum mismatch for the scratch finder, stopping." >&2
    rm -f "$DET.part"
    exit 1
  fi
  mv "$DET.part" "$DET"
fi

if ! "$PY" -c "import torch" 2>/dev/null; then
  echo "Installing PyTorch (CPU version) to convert the crack repair models"
  "$PY" -m pip install --user torch --index-url https://download.pytorch.org/whl/cpu || true
fi
if "$PY" -c "import torch" 2>/dev/null; then
  "$PY" tools/export_damage_models.py "$CACHE" "$OUT"
else
  echo "PyTorch couldn't be installed, so crack repair is skipped. Everything else works." >&2
fi
echo "Models are ready in $OUT"
