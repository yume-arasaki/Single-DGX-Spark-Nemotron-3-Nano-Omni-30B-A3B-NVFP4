#!/bin/bash
# Benchmark sweep for Nemotron Omni on DGX Spark
# Usage: bash scripts/benchmark.sh [endpoint]
# Default endpoint: http://127.0.0.1:8001

set -euo pipefail

ENDPOINT="${1:-http://127.0.0.1:8001}"
MODEL="nemotron-omni"

echo "=== Nemotron Omni Benchmark Sweep ==="
echo "Endpoint: $ENDPOINT"
echo ""

# Warmup
echo "--- Warmup ---"
curl -s "$ENDPOINT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Write 200 words about tidal energy."}],"max_tokens":300,"temperature":0}' >/dev/null
echo "Warmed."

# Text decode sweep
echo ""
echo "--- Text Decode ---"
for ctx in "512" "2048" "8192" "32768"; do
    RESULT=$(python3 -c "
import json, time, urllib.request
word = 'lorem ipsum dolor sit amet consectetur adipiscing elit '
repeats = max(1, $ctx // 8)
prompt = (word * repeats)[:$ctx * 4]
body = {
    'model': '$MODEL',
    'messages': [{'role': 'user', 'content': prompt + ' Write exactly 100 words about tidal energy.'}],
    'max_tokens': 512, 'temperature': 0
}
req = urllib.request.Request('$ENDPOINT/v1/chat/completions',
    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
t0 = time.time()
resp = urllib.request.urlopen(req, timeout=300)
elapsed = time.time() - t0
data = json.loads(resp.read())
tokens = data['usage']['completion_tokens']
prompt_tok = data['usage']['prompt_tokens']
tps = tokens / elapsed
print(f'{$ctx:>6} ctx | prompt={prompt_tok:>7} tok | output={tokens:>4} tok | {elapsed:>6.2f}s | {tps:>6.2f} tok/s')
" 2>&1)
    echo "$RESULT"
done

echo ""
echo "--- Vision Test ---"
echo "(Requires a test image at /tmp/test_image.jpg)"
if [ -f /tmp/test_image.jpg ]; then
    IMG=$(base64 -w0 /tmp/test_image.jpg)
    RESULT=$(python3 -c "
import json, time, urllib.request
body = {
    'model': '$MODEL',
    'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,$IMG'}},
        {'type': 'text', 'text': 'Describe this image briefly.'}
    ]}],
    'max_tokens': 200, 'temperature': 0
}
req = urllib.request.Request('$ENDPOINT/v1/chat/completions',
    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
t0 = time.time()
resp = urllib.request.urlopen(req, timeout=60)
elapsed = time.time() - t0
data = json.loads(resp.read())
tokens = data['usage']['completion_tokens']
print(f'Vision | output={tokens:>4} tok | {elapsed:>6.2f}s')
" 2>&1)
    echo "$RESULT"
else
    echo "SKIP: no test image"
fi

echo ""
echo "--- Audio Test ---"
echo "(Requires a 16kHz WAV at /tmp/test_audio.wav)"
if [ -f /tmp/test_audio.wav ]; then
    echo "Found audio file. Testing..."
    # Audio test requires Python script — see docs/FINDINGS.md
    echo "See docs/FINDINGS.md for audio test methodology"
else
    echo "SKIP: no test audio"
fi

echo ""
echo "=== Benchmark complete ==="
