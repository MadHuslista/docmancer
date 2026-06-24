#!/usr/bin/env bash
# Manual end-to-end GPU smoke test (not run by the unit suite).
#
# Exercises the full GPU path: a managed/external Qdrant on $QDRANT_URL,
# FastEmbed CUDA embeddings, and a real ingest. Requires an NVIDIA GPU and a
# running Qdrant. Skips cleanly (exit 0) when no GPU is present so it is safe
# to call from CI matrices that lack one.
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "No usable NVIDIA GPU detected (nvidia-smi unavailable); skipping GPU validation."
    exit 0
fi

QDRANT_URL="http://localhost:6333"
TEST_DIR="$(mktemp -d)"

cat > "$TEST_DIR/docmancer-gpu-validation.md" <<'EOF'
# Docmancer GPU validation

This is a small validation document.

## Qdrant

Qdrant should receive dense vectors through Docmancer.

## FastEmbed CUDA

FastEmbed should use CUDA when DOCMANCER_FASTEMBED_CUDA=1 is enabled.
EOF

echo "=== Docker container ==="
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Ports}}' | grep -E 'qdrant|6333|6334|6335|6336'

echo
echo "=== Qdrant health ==="
curl -fsS "$QDRANT_URL/healthz" && echo

echo
echo "=== GPU visible inside Qdrant container ==="
docker exec qdrant-gpu nvidia-smi

echo
echo "=== Run Docmancer test ingest with CUDA FastEmbed enabled ==="
DOCMANCER_FASTEMBED_CUDA=1 \
DOCMANCER_QDRANT_URL="$QDRANT_URL" \
docmancer ingest "$TEST_DIR" --format md --recreate

echo
echo "=== Qdrant collections ==="
curl -fsS "$QDRANT_URL/collections" | python3 -m json.tool

echo
echo "=== Qdrant logs: GPU/CUDA/indexing hints ==="
docker logs --tail=200 qdrant-gpu | grep -Ei 'gpu|cuda|index|hnsw|collection|error|warn' || true

echo
echo "Validation temp dir: $TEST_DIR"
