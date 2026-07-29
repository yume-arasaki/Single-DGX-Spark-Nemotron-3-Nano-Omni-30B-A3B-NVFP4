#!/bin/bash
# Nemotron-3-Nano-Omni-30B-A3B NVFP4 — single DGX Spark serve script
# Usage: bash scripts/serve.sh
# Port: 8001 (change if another model uses 8000)

set -euo pipefail

export PATH="$HOME/vllm-env/bin:$PATH"
export VLLM_USE_DEEP_GEMM=0
export TORCHINDUCTOR_COMPILE_THREADS=2
export MAX_JOBS=4

MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4}"
PORT="${PORT:-8001}"

# Verify checkpoint exists
if [ ! -f "$MODEL_DIR/model.safetensors.index.json" ]; then
    echo "ERROR: Checkpoint not found at $MODEL_DIR"
    echo "Run scripts/download-model.sh first"
    exit 1
fi

# Verify ninja is available (FlashInfer JIT requirement)
if ! command -v ninja &>/dev/null; then
    echo "ERROR: ninja not found. Install with: pip install ninja"
    exit 1
fi

# Verify vllm[audio] extras
python3 -c "import soundfile" 2>/dev/null || {
    echo "WARNING: soundfile not found. Audio input will not work."
    echo "Install with: pip install 'vllm[audio]'"
}

echo "=== Starting Nemotron Omni on port $PORT ==="
echo "Model: $MODEL_DIR"
echo "Modalities: text + image + audio + video"
echo ""

exec vllm serve "$MODEL_DIR" \
    --served-model-name nemotron-omni \
    --host 0.0.0.0 \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --max-model-len 131072 \
    --kv-cache-memory-bytes 3221225472 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 4096 \
    --limit-mm-per-prompt '{"image": 4, "video": 1, "audio": 4}' \
    --trust-remote-code
