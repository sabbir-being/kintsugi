#!/usr/bin/env bash
# Uploads the model files and the runtime's WebAssembly file to a Cloudflare R2 bucket, laid out
# the way the app expects when it's built with VITE_ASSET_BASE:
#   <prefix>/models/<model>.onnx
#   <prefix>/ort/<onnxruntime-web version>/ort-wasm-simd-threaded.asyncify.wasm
#
# Usage: bash scripts/upload-r2.sh <rclone remote>:<bucket>/<prefix>
#   e.g. bash scripts/upload-r2.sh r2:kintsugi-models/v1
# Then build with VITE_ASSET_BASE set to the bucket's public address plus the same prefix,
#   e.g. VITE_ASSET_BASE=https://models.example.com/v1/ npm run build
#
# Needs rclone (https://rclone.org) with an R2 remote; see "Deploying" in the README.
# Wrangler can't be used: it uploads files up to 315 MB, and the colouriser is 491 MB.
# Files are uploaded with a one-year cache time, so when a model changes, upload it under a new
# prefix (v2, v3...) and change VITE_ASSET_BASE to match, instead of overwriting.
set -euo pipefail

DEST="${1:?Give the rclone destination, for example r2:kintsugi-models/v1}"
DEST="${DEST%/}"
command -v rclone >/dev/null || { echo "rclone isn't installed. See https://rclone.org/install/" >&2; exit 1; }
ls public/models/*.onnx >/dev/null 2>&1 || { echo "No models in public/models. Run npm run models first." >&2; exit 1; }

ORT_VERSION="$(node -e "console.log(JSON.parse(require('fs').readFileSync('node_modules/onnxruntime-web/package.json','utf8')).version)")"
WASM="node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm"
HEADERS=(--header-upload "Cache-Control: public, max-age=31536000, immutable" --header-upload "Content-Type: application/octet-stream" --s3-no-check-bucket)

for f in public/models/*.onnx; do
  echo "Uploading $(basename "$f")"
  rclone copyto "$f" "$DEST/models/$(basename "$f")" "${HEADERS[@]}" --progress
done
echo "Uploading the runtime (onnxruntime-web $ORT_VERSION)"
rclone copyto "$WASM" "$DEST/ort/$ORT_VERSION/$(basename "$WASM")" "${HEADERS[@]}" --progress
echo "Done. Check one file: curl -I <public address>/models/yunet-2023mar.onnx"
