# Findings: Nemotron-3-Nano-Omni on DGX Spark

**Date:** 2026-07-29
**Hardware:** 1× NVIDIA DGX Spark (GB10, SM121, 128GB, 273 GB/s)
**Engine:** vLLM 0.25.1, torch 2.11.0+cu130

---

## Summary

Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 is the first model we've found that delivers all four modalities — text, image, audio, and video — on a single DGX Spark with zero cloud dependencies. At 62.7 tok/s for text and functional performance for vision/audio/video, it's a practical multimodal perception engine.

---

## Key Discoveries

### 1. vLLM supports audio input natively — but requires `vllm[audio]`

**The surprise:** vLLM's OpenAI-compatible API includes an `input_audio` content type. When we sent audio to the model, the server returned: `"Please install vllm[audio] for audio support"`.

**The fix:** `pip install "vllm[audio]"` installs PyAV, soundfile, soxr, and scipy. After restart, audio input works through the standard `/v1/chat/completions` endpoint.

**The implication:** Anyone serving Nemotron Omni on vLLM already has audio support — they just don't know it because the dependency isn't installed by default.

### 2. FlashInfer JIT compilation takes 20 minutes on first start

**The problem:** First boot crashes with `FileNotFoundError: 'ninja'`. After installing ninja, the server appears to hang for 15-20 minutes during startup.

**The cause:** FlashInfer compiles CUTLASS MoE GEMM kernels for SM121a (GB10's compute capability) using nvcc. This is a one-time JIT compilation, cached at `~/.cache/flashinfer/0.6.13/121a/`.

**The fix:** Install ninja (`pip install ninja`), ensure venv/bin is in PATH, wait. Subsequent restarts skip compilation entirely.

### 3. CUDA graphs double decode speed

**Eager mode:** 33.8 tok/s at 2K context
**CUDA graph mode:** 62.7 tok/s at 2K context
**Speedup:** 85%

Removing `--enforce-eager` enables torch.compile + CUDA graph capture. This adds ~5 minutes to startup but nearly doubles throughput. The hybrid Mamba architecture compiles and captures cleanly on SM121 with vLLM 0.25.1.

### 4. Omni matches text-only Nano at short context

The multimodal encoders add ~3 GiB to the checkpoint but don't tax the decode path when not processing media. At 512-2K context, decode speed is identical between the Omni and text-only variants (61 vs 61 tok/s). The gap widens at long context due to the encoder profiler's KV headroom overhead.

### 5. Audio token compression is aggressive

A 2:46 song (2.7 million audio samples at 16kHz) compresses to only 2,135 prompt tokens through Parakeet's 8x subsampling. That's a 1,266:1 compression ratio from raw samples to tokens. The model still transcribes lyrics, identifies instruments, estimates BPM, and detects song structure.

### 6. Port choice

The recipe defaults to port 8001. If you're running another model on 8000, use a different port for Nemotron. Both can coexist on one Spark if combined memory fits (Nemotron uses ~33GB).

---

## Performance Data

### Text decode (CUDA graphs, warm)

| Context | tok/s | Wall time (512 tok output) |
|---------|-------|---------------------------|
| 512 | 62.7 | 8.2s |
| 2K | 61.0 | 8.4s |
| 8K | 57.3 | 8.9s |
| 32K | 47.2 | 10.8s |
| 131K | 16.2 | 15.8s |

### Eager vs CUDA graph

| Context | Eager tok/s | Graph tok/s | Speedup |
|---------|------------|-------------|---------|
| 512 | 33.8 | 62.7 | 1.85x |
| 2K | 33.0 | 61.0 | 1.85x |
| 8K | 31.7 | 57.3 | 1.81x |
| 32K | 28.1 | 47.2 | 1.68x |

### Vision

- Screenshot (588×1280): 6.95s, correctly identified all UI elements, headlines, branding
- Complex photo (12+ objects): 8.78s, identified toys, puzzle, socks pattern, decorative items

### Audio

- 30s clip: 11.2s latency, ~1,100 prompt tokens, transcribed 5 lyric lines
- Full 2:46 song: 17.2s latency, 2,135 prompt tokens, complete transcription + song structure + key/tempo

### Memory

- Weights: 21.55 GiB
- KV cache: 3.0 GiB (982K tokens)
- Total serving: ~31-33 GiB
- Free: ~86 GB of 131 GB

---

## Agent Integration

This model was wired as the auxiliary vision provider for a Hermes Agent instance, replacing a broken `provider: auto` → GLM-5V-Turbo path that required a cloud API.

```yaml
auxiliary:
  vision:
    provider: custom:spark-nemotron-omni
    model: nemotron-omni
    base_url: http://your-spark-ip:8001/v1
    api_key: ''
    timeout: 120
```

This routes all `vision_analyze` and `browser_vision` calls through Nemotron on Spark-1, giving the agent local image understanding with zero cloud cost.

---

## Limitations

1. **No speculative decoding** — checkpoint has no MTP head
2. **Audio is request-scoped** — complete clips, not real-time streaming
3. **Video is frame-based** — not native video tensor processing
4. **Reasoning leaks into output** — model generates `<think>` blocks; needs `--reasoning-parser` to separate cleanly
5. **131K context limit** (vs 262K for text-only variant)

---

## Files

- `scripts/serve.sh` — serve script with all modalities
- `scripts/download-model.sh` — checkpoint downloader
- `scripts/benchmark.sh` — benchmark sweep
- `config/` — serve config reference
