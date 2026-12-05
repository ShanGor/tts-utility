#!/usr/bin/env python3
"""Qwen3-TTS batch synthesis with locked, reproducible settings.

Voices are registered in voices.json. Each voice uses x-vector-only cloning
(speaker embedding): clean timbre without leaking the reference clip's room
tone or pace. Do NOT switch to ICL mode or greedy decoding — see the
qwen3-tts skill notes for why.

    venv/bin/python qwen_say.py "Text" out.wav
    venv/bin/python qwen_say.py "Text" out.wav --voice peach --seed 7 --temp 0.3
    venv/bin/python qwen_say.py --list

Env: QWEN_DEVICE=cpu forces CPU (default cuda:0).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "Qwen3-TTS-12Hz-1.7B-Base"
_REGISTRY = json.loads((ROOT / "voices.json").read_text(encoding="utf-8"))
REGISTRY = _REGISTRY["voices"]
DEFAULTS = _REGISTRY.get("defaults", {})  # accent alias -> voice name, e.g. "british" -> "p250"


def resolve_voice(name: str) -> str:
    """Voice name or accent alias ('british'/'american') -> registered voice."""
    if name in REGISTRY:
        return name
    if name in DEFAULTS:
        return DEFAULTS[name]
    raise SystemExit(f"unknown voice '{name}' — use --list (aliases: {', '.join(DEFAULTS)})")


def load_prompt(model: Qwen3TTSModel, voice: str):
    """Cached xvec prompt for the voice; built from its reference on first use."""
    entry = REGISTRY[voice]
    cache = ROOT / "voice_samples" / f"{voice}_clone_prompt.pt"
    if "prompt" in entry:  # pre-built prompt shipped with the repo
        cache = ROOT / entry["prompt"]
    if cache.is_file():
        return torch.load(cache, map_location="cpu", weights_only=True)
    ref = Path(os.path.expanduser(entry["ref"]))
    if not ref.is_file():
        raise FileNotFoundError(f"voice '{voice}': reference audio missing: {ref}")
    item = model.create_voice_clone_prompt(
        ref_audio=str(ref), ref_text=None, x_vector_only_mode=True
    )[0]
    prompt = {
        "ref_code": [None],
        "ref_spk_embedding": [item.ref_spk_embedding.detach().cpu()],
        "x_vector_only_mode": [True],
        "icl_mode": [False],
    }
    torch.save(prompt, cache)
    return prompt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="text to synthesize")
    ap.add_argument("output", nargs="?", default="output.wav")
    ap.add_argument("--voice", default="p362",
                    help="voice name or accent alias (british/american); default p362")
    ap.add_argument("--seed", type=int, default=42,
                    help="fixed seed = reproducible; same text+seed gives bit-identical audio")
    ap.add_argument("--temp", type=float, default=0.25,
                    help="0.2-0.3 keeps style/pace stable; >=0.7 drifts per run")
    ap.add_argument("--file", help="read text from a file")
    ap.add_argument("--list", action="store_true", help="list registered voices")
    args = ap.parse_args()

    if args.list:
        for alias, target in sorted(DEFAULTS.items()):
            print(f"{alias:12s} -> {target} (accent default)")
        for name, v in sorted(REGISTRY.items()):
            print(f"{name:12s} [{v['language']}] {v['desc']}")
        return
    voice = resolve_voice(args.voice)
    text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
    if not text:
        ap.error("text or --file is required")

    device = os.environ.get("QWEN_DEVICE", "cuda:0")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL), device_map=device, dtype=dtype, attn_implementation="sdpa")
    prompt = load_prompt(model, voice)

    torch.manual_seed(args.seed)
    wavs, sample_rate = model.generate_voice_clone(
        text=text,
        language=REGISTRY[voice]["language"],
        voice_clone_prompt=prompt,
        max_new_tokens=1024,
        do_sample=True,
        temperature=args.temp,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.05,
    )
    sf.write(args.output, wavs[0], sample_rate)
    dur = len(wavs[0]) / sample_rate
    print(f"[qwen3-tts] {dur:.2f}s -> {args.output} "
          f"(voice={voice}, seed={args.seed}, temp={args.temp})")


if __name__ == "__main__":
    main()
