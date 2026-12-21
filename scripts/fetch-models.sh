#!/usr/bin/env bash
# Downloads the AI models, checks them, and writes the browser-ready files to public/models.
# Needs: curl, python3 (with pip). Run from the project folder: npm run models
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
"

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

python3 -c "import onnx, numpy" 2>/dev/null || python3 -m pip install --user onnx numpy
python3 tools/convert_models.py "$CACHE" "$OUT"
echo "Models are ready in $OUT"
