#!/bin/bash
# Start the real-time TTS server (loads the model on GPU, serves HTTP).
#
# Usage:
#   ./run_online_server.sh                # 127.0.0.1:8000, foreground
#   HOST=0.0.0.0 PORT=8000 ./run_online_server.sh   # listen on LAN
#   nohup ./run_online_server.sh > server.log 2>&1 &  # background
#
# Env overrides: HOST, PORT, MODEL, INSTRUCT_FILE, VOICE_CLONE_PROMPT
set -euo pipefail
cd "$(dirname "$0")"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
MODEL="${MODEL:-models/Qwen3-TTS-12Hz-1.7B-Base}"

INSTRUCT_ARGS=()
if [ -n "${INSTRUCT_FILE:-}" ]; then
    # read the whole file as the voice persona instruction
    INSTRUCT_ARGS=(--instruct "$(cat "$INSTRUCT_FILE")")
fi

VOICE_ARGS=()
if [ -n "${VOICE_CLONE_PROMPT:-}" ]; then
    VOICE_ARGS=(--voice-clone-prompt "$VOICE_CLONE_PROMPT")
fi

echo "Starting TTS server on http://${HOST}:${PORT} (model: ${MODEL}) ..."
exec venv/bin/python tts_server.py --host "$HOST" --port "$PORT" --model "$MODEL" "${VOICE_ARGS[@]}" "${INSTRUCT_ARGS[@]}"
