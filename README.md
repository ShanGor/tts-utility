# Qwen3-TTS — Batch & Real-Time Speech Synthesis

Local TTS built on [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (12Hz 1.7B Base
model), running on an NVIDIA GPU.

## Quick start — `./say.sh` (recommended)

```bash
./say.sh "Your text here" out.wav      # default voice: p362 (AmE female, VCTK clone)
./say.sh "文本" out.wav --voice peach   # Chinese voices; ./say.sh --list shows all
./say.sh "Text" out.wav --hd           # + loudness-normalized 48 kHz delivery file
```

Locked settings (xvec mode, seed 42, temp 0.25) make output reproducible and
keep voice/pace stable across runs — see `.opencode/skills/qwen3-tts/SKILL.md`
for the full rationale and how to add voices (`voices.json`).
 The online server defaults to the Peach voice-clone
prompt derived from `voice_samples/peach.m4a`; VoiceDesign remains available for explicit
persona experiments. Two ways to use it:

- **Batch mode** — one-shot scripts: text in, WAV file out.
- **Online (real-time) mode** — a long-running HTTP server that keeps the model
  loaded in GPU memory and streams audio sentence-by-sentence, low enough
  latency for an AI agent to speak.

The model does not support true token-level streaming generation, so real-time
mode works by **sentence-level pipelining**: audio for the first sentence starts
flowing (~1–2 s on an RTX 5080) while the remaining sentences are still being
synthesized.

## Requirements

- NVIDIA GPU with CUDA (tested on RTX 5080, CUDA 13)
- Python 3.12 + the project virtualenv (`venv/`)
- Model weights in `models/` (see `download_models.sh`)

## Setup

```bash
# model weights (only needed once)
./download_models.sh
```

## Batch mode

No server needed — each run loads the model, generates, saves a WAV, exits.

```bash
source venv/bin/activate

# VoiceDesign British female voice persona (optional)
python generate_tts_british.py "Your text here" output.wav

# Chinese, energetic young-girl persona
python generate_tts.py "你的台词" output.wav
```

Suitable for offline jobs; not for interactive use (model reload per run).

## Online (real-time) mode

### Start the server

```bash
./run_online_server.sh                          # http://127.0.0.1:8000

# listen on the LAN so other machines / agents can reach it:
HOST=0.0.0.0 PORT=8000 ./run_online_server.sh

# run in background:
nohup ./run_online_server.sh > server.log 2>&1 &

# optional delivery-style instruction (the default speaker remains Peach):
INSTRUCT_FILE=my_voice.txt ./run_online_server.sh

# optional alternate precomputed Base voice-clone prompt:
VOICE_CLONE_PROMPT=voice_samples/another_voice.pt ./run_online_server.sh
```

The first startup loads the model onto the GPU (takes a little while); after
that every request is fast. Stop with `Ctrl+C` or `pkill -f tts_server.py`.

### Endpoints

#### `GET /health`

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","sample_rate":24000}
```

#### `POST /tts` — batch over HTTP

Whole text in, single WAV file out.

```bash
curl -X POST http://127.0.0.1:8000/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "Hello, this is a test."}' \
     -o output.wav
```

#### `POST /tts/stream` — real-time streaming

Streams raw little-endian signed 16-bit PCM, **one chunk per sentence**, each
chunk sent as soon as it is synthesized. Concatenate the chunks and play.

Response headers: `X-Sample-Rate: 24000`, `X-Format: pcm16le`.

```bash
curl -N -X POST http://127.0.0.1:8000/tts/stream \
     -H 'Content-Type: application/json' \
     -d '{"text": "First sentence. Second sentence!"}' \
     -o speech.pcm
```

Python example for an AI agent:

```python
import requests

r = requests.post("http://127.0.0.1:8000/tts/stream",
                  json={"text": agent_reply}, stream=True)
r.raise_for_status()
sample_rate = int(r.headers["X-Sample-Rate"])  # 24000

for pcm_chunk in r.iter_content(chunk_size=None):
    play(pcm_chunk)   # mono 16-bit PCM @ sample_rate; start playing immediately
```

### Request JSON (both endpoints)

| Field       | Type   | Default                          | Notes                                   |
|-------------|--------|----------------------------------|-----------------------------------------|
| `text`      | string | *(required)*                     | Text to synthesize.                     |
| `language`  | string | `"English"`                      | e.g. `"Chinese"`, `"French"`, `"Auto"`. |
| `instruct`  | string | server default (British persona) | Natural-language voice description.     |

### Test client

```bash
# batch
venv/bin/python test_tts_client.py "Hello there." out.wav

# streaming (reports time-to-first-audio and RTF)
venv/bin/python test_tts_client.py --stream \
    "Sentence one. Sentence two! Sentence three." out.wav
```

### Concurrency note

GPU generation is serialized with a lock: one client speaks at a time.
Concurrent requests queue rather than run in parallel.

## Files

| File                    | Purpose                                             |
|-------------------------|-----------------------------------------------------|
| `generate_tts.py`       | One-shot batch TTS, Chinese energetic-girl persona. |
| `generate_tts_british.py` | One-shot batch TTS, British female persona.       |
| `tts_server.py`         | FastAPI server: batch + real-time streaming modes.  |
| `run_online_server.sh`  | Starts the server (env overrides: `HOST`, `PORT`).  |
| `test_tts_client.py`    | CLI test client for both server modes.              |
| `download_models.sh`    | Downloads model weights from Hugging Face.          |
| `models/`               | Local model weights.                                |
| `voice_samples/peach.m4a` | User-provided source recording for the default clone. |
| `voice_samples/peach_clone_prompt.pt` | Reusable speaker-embedding prompt for Qwen Base. |
| `voice_samples/chuanchuan.m4a` | User-provided source recording for the "川川" clone. |
| `voice_samples/clone_chuanchuan.py` | Builds `chuanchuan_clone_prompt.pt` from the reference WAV. |
| `voice_samples/chuanchuan_clone_prompt.pt` | Reusable speaker-embedding prompt for the "川川" voice. |
| `Qwen3-TTS/`            | Upstream Qwen3-TTS source (inference API lives here). |
