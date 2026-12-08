#!/usr/bin/env python3
"""One-off: ICL-mode voice clone (ref_audio + ref_text context, not just xvec).

ICL mode conditions on the reference clip's acoustic tokens, so the output
inherits the reference speaker's pronunciation/prosody (accent) in addition
to timbre. Risk noted in the skill: drift on long text -> generate per
paragraph and concatenate.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_say import MODEL, REGISTRY, resolve_voice  # noqa: E402

from qwen_tts import Qwen3TTSModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text_file")
    ap.add_argument("output")
    ap.add_argument("--voice", default="p280")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.25)
    args = ap.parse_args()

    full_text = Path(args.text_file).read_text(encoding="utf-8")
    voice = resolve_voice(args.voice)
    entry = REGISTRY[voice]
    ref = Path(os.path.expanduser(entry["ref"]))
    ref_id = ref.stem.split("_")[1]  # e.g. p280_023_mic1 -> 023
    ref_txt = Path(
        f"~/datasets/vctk-corpus/txt/{voice}/{voice}_{ref_id}.txt"
    ).expanduser().read_text(encoding="utf-8").strip()

    # split into paragraphs (chunks), keep non-empty ones
    chunks = [c.strip() for c in full_text.split("\n\n") if c.strip()]
    print(f"[icl] {len(chunks)} chunks, ref={ref.name}, ref_text={ref_txt[:50]!r}...")

    device = os.environ.get("QWEN_DEVICE", "cuda:0")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL), device_map=device, dtype=dtype, attn_implementation="sdpa")

    prompt = model.create_voice_clone_prompt(
        ref_audio=str(ref), ref_text=ref_txt, x_vector_only_mode=False)[0]
    # pass the prompt ITEM (not the merged dict): ICL mode needs ref_text
    # from the item to rebuild ref_ids inside generate_voice_clone
    voice_clone_prompt = [prompt]

    wavs_out: list[np.ndarray] = []
    total = 0.0
    for i, chunk in enumerate(chunks):
        torch.manual_seed(args.seed)
        wavs, sr = model.generate_voice_clone(
            text=chunk,
            language=entry["language"],
            voice_clone_prompt=voice_clone_prompt,
            max_new_tokens=1024,
            do_sample=True,
            temperature=args.temp,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.05,
        )
        w = wavs[0]
        wavs_out.append(w)
        total += len(w) / sr
        print(f"[icl] chunk {i+1}/{len(chunks)}: {len(w)/sr:.2f}s (total {total:.2f}s)")

    sf.write(args.output, np.concatenate(wavs_out), sr)
    print(f"[qwen3-tts:icl] {total:.2f}s -> {args.output} (voice={voice}, seed={args.seed})")


if __name__ == "__main__":
    main()
