#!/usr/bin/env python3
"""Generate Ray's 2026 year-end thank-you speech via the local TTS server.

Segmented synthesis:
- English and Chinese segments are synthesized separately (authentic Mandarin
  for the Chinese words instead of accented code-switching).
- Explicit silence is inserted at punctuation boundaries so the pauses are
  actually audible.
"""

from __future__ import annotations

import io
import sys

import numpy as np
import requests
import soundfile as sf

SERVER = "http://127.0.0.1:8001"
OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "ray_2026_thanks_v2.wav"

EN_INSTRUCT = (
    "A full, rich, resonant male voice — warm, enthusiastic and heartfelt, "
    "with genuine appreciation, like a leader giving an uplifting year-end "
    "thank-you speech. Deep and rounded tone, unhurried and steady pace, "
    "clearly articulated, with natural expressive intonation and cheerful "
    "festive warmth."
)
ZH_INSTRUCT = (
    "一位热情饱满的男士，用标准地道的普通话说中文，发音清晰自然，"
    "语速从容不迫，带有真诚的节日祝福语气，没有任何外国口音。"
)

# (text, language, pause_after_seconds)
# English is kept at sentence level (not clause level) so prosody stays
# consistent across the speech; silence is only inserted between sentences.
SEGMENTS = [
    ("Hello everyone, this is Ray from International & Premier VS.", "English", 0.55),
    ("Thank you for all your hard work and contributions throughout 2026 on our five priorities: "
     "GCIO performance, HK DICO, ICM for OBKYC, CEAIA, and AI-native engineering.", "English", 0.6),
    ("I'm looking forward to 2027 and the opportunities we'll create by continuing to work together.", "English", 0.6),
    ("Wishing you a joyful festive season — a Winter Solstice,", "English", 0.2),
    ("冬 至", "Chinese", 0.2),
    (", in China, a Merry Christmas, a happy, healthy 2027 New Year, "
     "and a Chinese Lunar Year of the Goat —", "English", 0.25),
    ("农历羊年!", "Chinese", 0.0),
]


def synthesize(text: str, language: str) -> tuple[np.ndarray, int]:
    instruct = ZH_INSTRUCT if language == "Chinese" else EN_INSTRUCT
    r = requests.post(
        f"{SERVER}/tts",
        json={"voice_name": "ray", "text": text, "language": language, "instruct": instruct},
        timeout=300,
    )
    r.raise_for_status()
    wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
    return wav, sr


def main() -> None:
    pieces: list[np.ndarray] = []
    sample_rate = 24000
    for i, (text, language, pause) in enumerate(SEGMENTS):
        wav, sample_rate = synthesize(text, language)
        print(f"[{i + 1}/{len(SEGMENTS)}] ({language}) {text!r} -> {len(wav) / sample_rate:.2f}s")
        pieces.append(wav)
        if pause > 0:
            pieces.append(np.zeros(int(sample_rate * pause), dtype="float32"))

    out = np.concatenate(pieces)
    # gentle fade at the very end to avoid a hard cut
    fade = min(len(out), int(sample_rate * 0.05))
    out[-fade:] *= np.linspace(1.0, 0.0, fade)
    sf.write(OUTPUT, out, sample_rate)
    print(f"Saved {OUTPUT} ({len(out) / sample_rate:.1f}s)")


if __name__ == "__main__":
    main()
