#!/bin/bash
# Robust resumable download of Qwen3-TTS model weights
set -u
cd /home/sam/ai/tts

BASE_FILES=(
config.json generation_config.json merges.txt model.safetensors
preprocessor_config.json tokenizer_config.json vocab.json
speech_tokenizer/config.json speech_tokenizer/configuration.json
speech_tokenizer/model.safetensors speech_tokenizer/preprocessor_config.json
)
VD_FILES=(
config.json generation_config.json merges.txt model.safetensors
preprocessor_config.json tokenizer_config.json vocab.json
speech_tokenizer/config.json speech_tokenizer/configuration.json
speech_tokenizer/model.safetensors speech_tokenizer/preprocessor_config.json
)
TK_FILES=(config.json configuration.json model.safetensors preprocessor_config.json)

download() {
    local repo="$1" dir="$2"; shift 2
    mkdir -p "$dir"
    for f in "$@"; do
        mkdir -p "$dir/$(dirname "$f")"
        local url="https://huggingface.co/$repo/resolve/main/$f"
        for attempt in 1 2 3 4 5; do
            echo "[$(date +%H:%M:%S)] downloading $repo/$f (attempt $attempt)"
            if wget -q -c -T 30 -t 3 -O "$dir/$f" "$url"; then
                echo "OK: $dir/$f"; break
            else
                echo "FAILED, will retry: $f"; sleep 5
            fi
        done
    done
}

download "Qwen/Qwen3-TTS-12Hz-1.7B-Base" "models/Qwen3-TTS-12Hz-1.7B-Base" "${BASE_FILES[@]}"
download "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign" "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign" "${VD_FILES[@]}"
download "Qwen/Qwen3-TTS-Tokenizer-12Hz" "models/Qwen3-TTS-Tokenizer-12Hz" "${TK_FILES[@]}"
echo "ALL DONE"
