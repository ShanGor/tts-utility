#!/usr/bin/env python3
"""Generate speech from English text with a professional female British voice
using Qwen3-TTS (VoiceDesign model).

Usage:
    python generate_tts.py "Your text here" [output.wav]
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

# Voice persona: professional female, British accent
VOICE_INSTRUCTION = (
    "A professional adult female voice with a clear British English accent, "
    "warm, confident and articulate, like a BBC news presenter. "
    "Natural pacing with a polished, authoritative tone."
)

DEFAULT_TEXT = (
    "Good morning, and welcome to today's briefing. "
    "In the headlines: markets rally across Europe, and a new chapter "
    "begins in renewable energy investment."
)
DEFAULT_OUTPUT = "output_british_female.wav"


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
        language="English",
        instruct=VOICE_INSTRUCTION,
    )

    sf.write(output, wavs[0], sr)
    print(f"Saved: {output} (sample rate: {sr})")


if __name__ == "__main__":
    main()
