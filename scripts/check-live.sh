#!/usr/bin/env bash
# Checks a deployed Kintsugi site: the page loads with the headers the AI needs, the deployed
# build points at the model host, and the model host lets this site download from it.
# Usage: bash scripts/check-live.sh https://kintsugi.example.com https://models.example.com/v1/
set -euo pipefail
SITE="${1%/}"; BASE="${2%/}/"
fail() { echo "FAIL: $*" >&2; exit 1; }

for i in 1 2 3 4 5 6; do
  headers="$(curl -sSI -m 20 "$SITE/" || true)"
  echo "$headers" | grep -q "^HTTP/[0-9.]* 200" && break
  echo "Waiting for $SITE ($i)"; sleep 10
done
echo "$headers" | grep -q "^HTTP/[0-9.]* 200" || fail "$SITE/ didn't answer 200"
echo "$headers" | grep -qi "^cross-origin-opener-policy: same-origin" || fail "Cross-Origin-Opener-Policy header missing"
echo "$headers" | grep -qi "^cross-origin-embedder-policy: require-corp" || fail "Cross-Origin-Embedder-Policy header missing"
echo "Page and headers OK"

# A missing file comes back as the home page with a 200, so check these are the real thing.
curl -sS -m 20 "$SITE/robots.txt" | grep -qi "^user-agent:" || fail "robots.txt is missing or is the home page"
curl -sS -m 20 "$SITE/sitemap.xml" | grep -qF "<urlset" || fail "sitemap.xml is missing or is the home page"
echo "robots.txt and sitemap.xml OK"

# The worker script is the one that loads the models; make sure the live build points at BASE.
app="$(curl -sS -m 20 "$SITE/" | grep -o 'assets/index-[A-Za-z0-9_-]*\.js' | head -1)"
[ -n "$app" ] || fail "couldn't find the app's script in the page"
w="$(curl -sS -m 20 "$SITE/$app" | grep -o 'restore\.worker-[A-Za-z0-9_-]*\.js' | head -1)"
[ -n "$w" ] || fail "couldn't find the restore worker in $app"
# New files can reach Cloudflare's edge a few seconds after the page does, so retry before failing.
for i in 1 2 3 4 5 6; do
  curl -sS -m 20 "$SITE/assets/$w" | grep -qF "$BASE" && break
  [ "$i" = 6 ] && fail "the live build doesn't load models from $BASE"
  echo "Waiting for the new build to reach the edge ($i)"; sleep 10
done
echo "Build loads models from $BASE"

origin="$(echo "$SITE" | sed -E 's#^(https?://[^/]+).*#\1#')"
model_headers="$(curl -sSI -m 20 -H "Origin: $origin" "${BASE}models/yunet-2023mar.onnx")"
echo "$model_headers" | grep -q "^HTTP/[0-9.]* 200" || fail "model host didn't answer 200"
echo "$model_headers" | grep -qi "^access-control-allow-origin: $origin" || fail "model host doesn't allow $origin (CORS)"
echo "Model host OK for $origin"
