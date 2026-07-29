#!/bin/bash
# Download Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 checkpoint
# Usage: bash scripts/download-model.sh [target-dir]

set -euo pipefail

TARGET="${1:-$HOME/models/hf/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4}"
REPO="nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4"

mkdir -p "$TARGET"

echo "Downloading $REPO to $TARGET..."
echo "~21 GB across 3 safetensor shards"

python3 -c "
from huggingface_hub import snapshot_download
import time

t0 = time.time()
path = snapshot_download(
    '$REPO',
    local_dir='$TARGET',
    max_workers=8
)
elapsed = time.time() - t0
print(f'Downloaded to {path} in {elapsed:.0f}s')
"

# Verify no incomplete files
INCOMPLETE=$(find "$TARGET" -name "*.incomplete" 2>/dev/null | wc -l)
if [ "$INCOMPLETE" -gt 0 ]; then
    echo "WARNING: $INCOMPLETE incomplete files found. Re-run this script."
    exit 1
fi

echo "Download complete."
