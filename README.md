# Nemotron-3-Nano-Omni-30B-A3B NVFP4 — Single DGX Spark Recipe

> A reproducible config for running NVIDIA's Nemotron-3-Nano-Omni-30B-A3B in NVFP4 on a single DGX Spark (GB10) with full multimodal support: text, image, audio, and video simultaneously.

## The opportunity

Most local AI setups run text-only models. Vision requires a separate model, audio requires another, video yet another. Nemotron Omni changes the equation — one model, four modalities, 3B active params, running at 62 tok/s on a single Spark.

**What you get:**
- 📝 **Text:** 62.7 tok/s decode, 131K context, reasoning-capable
- 👁️ **Vision:** CRADIO v4-H encoder, 512px images, 16px patches, multi-image per prompt
- 🔊 **Audio:** Parakeet ASR encoder, 16kHz, transcribes music + lyrics + mood + instruments
- 🎬 **Video:** Frame extraction with 0.7 pruning rate, understands visual narrative

All on one node. No cloud APIs. No separate whisper/CLIP/gemini dependencies.

## Hardware requirements

- 1× NVIDIA DGX Spark (GB10 Grace-Blackwell, 128GB unified memory, 273 GB/s)
- Ubuntu 24.04 aarch64, Python 3.12, CUDA 13.0
- NVIDIA driver 580.159.03+

## Software requirements

- vLLM 0.25.1+ (with torch 2.11.0+cu130)
- `vllm[audio]` extras (`pip install "vllm[audio]"`) — required for audio input
- `ninja` build tool (`pip install ninja`) — required for FlashInfer JIT compilation
- Checkpoint: `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` (~21 GB)

## Quick start

### 1. Free the node

```bash
pkill -f "[v]llm serve"
ray stop --force 2>/dev/null
free -g  # should show ~4GB used, ~117GB available
```

### 2. Install dependencies

```bash
pip install ninja "vllm[audio]"
```

### 3. Download the checkpoint

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4',
    local_dir='~/models/hf/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4'
)"
```

~21 GB across 3 safetensor shards. Download takes ~11 minutes.

### 4. Serve with all modalities enabled

```bash
export PATH="$HOME/vllm-env/bin:$PATH"
export VLLM_USE_DEEP_GEMM=0
export TORCHINDUCTOR_COMPILE_THREADS=2
export MAX_JOBS=4

vllm serve ~/models/hf/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 \
  --served-model-name nemotron-omni \
  --host 0.0.0.0 \
  --port 8001 \
  --tensor-parallel-size 1 \
  --max-model-len 131072 \
  --kv-cache-memory-bytes 3221225472 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --limit-mm-per-prompt '{"image": 4, "video": 1, "audio": 4}' \
  --trust-remote-code
```

**Startup time:**
- First run: ~20 minutes (FlashInfer JIT-compiles CUTLASS MoE kernels for SM121a — cached after)
- Subsequent runs: ~5 minutes (weight load + CUDA graph capture)

### 5. Warm before measuring

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemotron-omni","messages":[{"role":"user","content":"Write 600 words about tidal energy."}],"max_tokens":800}' >/dev/null
```

Expert planes fault in from NVMe on first touch. Cold first request is ~20% slower.

## Benchmark results

All measurements warm, single-stream, CUDA graphs enabled (no `--enforce-eager`).

### Text decode

| Context | Decode tok/s | Wall time (512 tok) |
|---------|-------------|---------------------|
| 512 | 62.7 | 8.2s |
| 2K | 61.0 | 8.4s |
| 8K | 57.3 | 8.9s |
| 32K | 47.2 | 10.8s |
| 131K (86K actual) | 16.2 | 15.8s |

### Vision

| Test | Latency | Result |
|------|---------|--------|
| Screenshot analysis (588×1280) | 6.95s | Correctly identified UI elements, headlines, branding |
| Photo description (complex scene) | 8.78s | Identified 12+ objects, colors, text, spatial layout |

### Audio

| Test | Audio length | Latency | Prompt tokens | Result |
|------|-------------|---------|---------------|--------|
| Short clip | 30s | 11.2s | ~1,100 | Transcribed lyrics, identified instruments, mood, tempo |
| Full song | 2m 46s | 17.2s | 2,135 | Complete lyric transcription, song structure (verse/chorus/bridge), key identification (C#m), BPM estimate (~91) |

### Video frames

| Test | Frames | Latency | Result |
|------|--------|---------|--------|
| 4 frames from 2:46 video | 4 × 512px | 8.8s | Identified show (Arcane), genre, visual style, branding |

## Memory budget

| Component | Size |
|-----------|------|
| Model weights (NVFP4 + FP8 mixed) | 21.55 GiB |
| KV cache (FP8, pinned 3 GiB) | 3.0 GiB |
| Vision/audio/video encoders | ~2 GiB |
| vLLM engine + CUDA context | ~4 GiB |
| OS baseline | ~4 GiB |
| **Total serving** | ~31-33 GiB |
| **Free** | ~86 GB of 131 GB usable |

Node runs three-quarters empty at maximum context.

## Architecture

**Nemotron-3-Nano-Omni-30B-A3B** is a hybrid Mamba2-Transformer MoE:

- 31.6B total params, **3B active per token** (10:1 sparsity)
- 52 layers in pattern `MEMEM*EMEMEM*…`
  - 23 Mamba2 layers (linear-time recurrent state, no KV cache)
  - 23 MoE layers (128 routed experts, 6 per token + 1 shared)
  - 6 attention layers (only these hold KV cache)
- KV cost: 3.20 KiB/token (vs tens of KiB for equivalent dense attention model)

**Encoders:**
- **Vision:** CRADIO v4-H — 512px native, 16px patches, up to 12 tiles per image
- **Audio:** Parakeet ASR — 16kHz, 128 mel bins, 8x subsampling
- **Video:** Frame extraction with 0.7 pruning rate (drops 70% of frames to save tokens)

**Quantization:** Mixed precision
- MoE experts: NVFP4 (group_size=16)
- Mamba layers: FP8
- Linear layers: FP8
- KV cache: FP8

## Usage examples

### Text

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-omni",
    "messages": [{"role": "user", "content": "What is 17*23?"}],
    "max_tokens": 200
  }'
```

### Image analysis

```bash
# Base64-encode your image first
IMG=$(base64 -w0 photo.jpg)

curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"nemotron-omni\",
    \"messages\": [{\"role\": \"user\", \"content\": [
      {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/jpeg;base64,$IMG\"}},
      {\"type\": \"text\", \"text\": \"Describe what you see.\"}
    ]}],
    \"max_tokens\": 300
  }"
```

### Audio analysis

```python
import base64, json, requests

# Convert to 16kHz mono WAV first:
# ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le output.wav

with open("output.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

resp = requests.post("http://127.0.0.1:8001/v1/chat/completions", json={
    "model": "nemotron-omni",
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
        {"type": "text", "text": "What do you hear? Describe the music, instruments, vocals, and transcribe any lyrics."}
    ]}],
    "max_tokens": 500
})
print(resp.json()["choices"][0]["message"]["content"])
```

## Key parameters explained

| Parameter | Value | Why |
|-----------|-------|-----|
| `--port 8001` | 8001 | Default port. Change if another model uses 8000 |
| `--max-model-len` | 131072 | Model's native `max_sequence_length` (not 262K like text-only variant) |
| `--kv-cache-memory-bytes` | 3221225472 (3 GiB) | Only 6/52 layers use KV → 3 GiB holds ~982K tokens |
| `--limit-mm-per-prompt` | `{"image": 4, "video": 1, "audio": 4}` | Enables all modalities. Set any to 0 to disable |
| `--trust-remote-code` | required | Loads custom NemotronH architecture code |
| (no `--enforce-eager`) | omitted | CUDA graphs give 85% speedup. First startup is 5 min longer |
| `VLLM_USE_DEEP_GEMM=0` | env | DeepGEMM has no SM121 path for this checkpoint |
| `MAX_JOBS=4` | env | Prevents nvcc OOM during JIT compilation |

## Troubleshooting

**`FileNotFoundError: 'ninja'`**
FlashInfer needs ninja for JIT compilation. `pip install ninja` in the venv, ensure venv/bin is in PATH.

**`Please install vllm[audio] for audio support`**
Audio modality requires extra packages. `pip install "vllm[audio]"` (installs av, soundfile, soxr, scipy).

**First startup takes 20 minutes**
FlashInfer compiles CUTLASS MoE GEMM kernels for SM121a using nvcc. Cached at `~/.cache/flashinfer/`. Subsequent restarts skip this.

**Cold decode slower than warm**
Expert planes fault from NVMe on first touch. Send a few hundred tokens before benchmarking.

**Port conflict with another model**
If another model server is already on port 8000, use 8001 (default in this recipe). Nemotron uses ~33GB — check total combined VRAM if running side by side.

## What's missing

- **No speculative decoding.** Checkpoint has no MTP head, no EAGLE/DFlash draft. 62.7 tok/s is the unassisted ceiling.
- **Audio is request-scoped, not streaming.** vLLM processes complete audio clips, not real-time streams.
- **Video is frame-based, not native video processing.** vLLM extracts frames; the model's video pruning rate (0.7) is applied during tokenization.

## Comparison: Text-only Nano vs Omni

| Metric | Text-Only Nano | Omni (this recipe) |
|--------|---------------|-------------------|
| Decode @ 2K ctx | 61.2 tok/s | 61.0 tok/s |
| Context window | 262,144 | 131,072 |
| Checkpoint size | 18.66 GiB | 21.55 GiB |
| Image input | ❌ | ✅ CRADIO v4-H |
| Audio input | ❌ | ✅ Parakeet ASR |
| Video input | ❌ | ✅ Frame extraction |
| `vllm[audio]` required | No | Yes |
| Port | 8000 (shared) | 8001 |

At short context (512-2K), the Omni matches the text-only Nano almost exactly — the multimodal encoders don't tax the decode path when not processing media.

## License

Scripts and documentation: MIT. Model weights follow NVIDIA's license — check [the model page](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4) for terms.
