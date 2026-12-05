#!/usr/bin/env python3
"""Generate speech from Chinese text with an energetic young girl voice
using Qwen3-TTS (VoiceDesign model).

Usage:
    python generate_tts.py "你的台词" [output.wav]
"""

import os
import sys

# Triton JIT-compiles a small C extension at runtime and needs Python headers.
# They are extracted locally from the python3.12-dev deb (no system changes).
_HEADERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyheaders", "usr", "include")
if os.path.isdir(_HEADERS):
    os.environ["C_INCLUDE_PATH"] = _HEADERS + os.pathsep + os.environ.get("C_INCLUDE_PATH", "")

import torch
import soundfile as sf

from qwen_tts import Qwen3TTSModel

MODEL_NAME = "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"  # local path; use "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign" to fetch from HF

# Voice persona: energetic young girl, Mandarin
VOICE_INSTRUCTION = (
    "A young girl's voice speaking Mandarin Chinese, lively and full of energy, "
    "bright and sweet with cheerful ups and downs in pitch, "
    "like an animated teenage anime character or a playful kids' show host. "
    "steady pacing with clear and crisp pronunciation."
)

DEFAULT_TEXT = (
    "有个小孩叫小杜，上街打醋又买布，打了醋，买了布，回头看见鹰抓兔。"
    "放下布，搁下醋，上前去追鹰和兔，飞了鹰，跑了兔。洒了醋，湿了布。"
)
DEFAULT_OUTPUT = "output_energetic_girl.wav"


def main() -> None:
    text = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TEXT
    output = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT

    print(f"Loading model {MODEL_NAME} ...")
    model = Qwen3TTSModel.from_pretrained(
        MODEL_NAME,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    print("Generating speech ...")
    wavs, sr = model.generate_voice_design(
        text=text,
        language="Chinese",
        instruct=VOICE_INSTRUCTION,
    )

    sf.write(output, wavs[0], sr)
    print(f"Saved: {output} (sample rate: {sr})")


if __name__ == "__main__":
    main()
