#!/bin/bash
# Qwen3-TTS one-shot synthesis — stable voice, reproducible output.
#
#   ./say.sh "Your text here" out.wav              # default voice (p362, English)
#   ./say.sh "文本" out.wav --voice peach           # other registered voices
#   ./say.sh --list                                # list voices
#   ./say.sh "Text" out.wav --hd                   # also write out_48k.wav (loudness-normalized)
#
# Extra args (--seed, --temp, --file ...) are passed to qwen_say.py.
# Env: QWEN_DEVICE=cpu forces CPU.
set -euo pipefail
cd "$(dirname "$0")"

if [ "${1:-}" = "--list" ] || [ $# -lt 1 ]; then
    exec venv/bin/python qwen_say.py --list
fi

TEXT="$1"
OUT="${2:-output.wav}"
shift $(( $# >= 2 ? 2 : 1 ))

HD=0
ARGS=()
for a in "$@"; do
    if [ "$a" = "--hd" ]; then HD=1; else ARGS+=("$a"); fi
done

venv/bin/python qwen_say.py "$TEXT" "$OUT" "${ARGS[@]}"

if [ "$HD" = 1 ]; then
    HD_OUT="${OUT%.wav}_48k.wav"
    ffmpeg -y -v error -i "$OUT" -af "\
highpass=f=70,\
acompressor=threshold=-20dB:ratio=2:attack=8:release=120:makeup=1.5,\
loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000" \
        -ar 48000 -c:a pcm_s16le "$HD_OUT"
    echo "[hd] -> $HD_OUT"
fi
