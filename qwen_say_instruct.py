#!/usr/bin/env python3
"""One-off: voice clone + instruct (e.g. French accent) via instruct_ids kwarg.

Base model generate() accepts instruct_ids alongside voice_clone_prompt;
generate_voice_clone forwards **kwargs, so we tokenize the instruct with the
same helpers the VoiceDesign path uses and pass it through.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_say import MODEL, REGISTRY, load_prompt, resolve_voice  # noqa: E402

from qwen_tts import Qwen3TTSModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text_file")
    ap.add_argument("output")
    ap.add_argument("--voice", default="p280")
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.25)
    args = ap.parse_args()

    text = Path(args.text_file).read_text(encoding="utf-8")
    voice = resolve_voice(args.voice)

    device = os.environ.get("QWEN_DEVICE", "cuda:0")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL), device_map=device, dtype=dtype, attn_implementation="sdpa")
    prompt = load_prompt(model, voice)

    instruct_ids = [model._tokenize_texts(
        [model._build_instruct_text(args.instruct)])[0]]

    torch.manual_seed(args.seed)
    wavs, sample_rate = model.generate_voice_clone(
        text=text,
        language=REGISTRY[voice]["language"],
        voice_clone_prompt=prompt,
        instruct_ids=instruct_ids,
        max_new_tokens=1024,
        do_sample=True,
        temperature=args.temp,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.05,
    )
    sf.write(args.output, wavs[0], sample_rate)
    print(f"[qwen3-tts+instruct] {len(wavs[0])/sample_rate:.2f}s -> {args.output} "
          f"(voice={voice}, instruct={args.instruct!r}, seed={args.seed})")


if __name__ == "__main__":
    main()
