#!/usr/bin/env python3
"""Customer-recording enhancement pipeline: noisy/quiet m4a -> clean delivery WAV.

Chain (do NOT reorder; each step's pitfalls are documented in the skill):
  1. ffmpeg decode -> 48 kHz mono wav
  2. DeepFilterNet3 denoise (GPU) -> *_denoised.wav (float32 intermediate)
  3. EQ/de-hiss + small-room stereo IR convolution reverb (afir) + compressor
  4. two-pass loudness: measure integrated LUFS, static makeup gain -> target
  5. limiter -1.5 dBTP, write 48 kHz PCM16 WAV

Usage:
  venv/bin/python audio_enhance.py inputs/steph-1.m4a [more.m4a ...] [-o out_dir] [--lufs -14]

Defaults: out_dir = <input_dir>/enhanced, lufs = -14 (short voice clips sound
better at -14 than the usual -16 after reverb is added).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 48000
from df.enhance import enhance, init_df  # noqa: E402  (needs torchaudio<2.7 shim, see skill)

# v3b-proven chain. NOTE: no second-pass FFT denoise, no aecho (see skill).
EQ_CHAIN = ("highpass=f=70,"
            "equalizer=f=120:t=q:w=1.2:g=-2,"
            "highshelf=f=9500:g=-3,"      # de-hiss: sibilance/breath live here
            "highshelf=f=14000:g=1.5,"    # air band so the cut doesn't sound dull
            "acompressor=threshold=-22dB:ratio=2.5:attack=6:release=150:makeup=2")
WET = 0.158  # IR reverb wet gain (~-16 dB)


def make_room_ir(path: Path, rt: float = 0.35, predelay: float = 0.010, seed: int = 7) -> None:
    """Synthesize small-room stereo IR: decorrelated exp-decaying noise, HF-damped."""
    n = int(rt * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    decay = np.exp(-6.91 * t / rt)
    damp = np.exp(-2 * np.pi * 2500 * t / 2)
    lp = np.exp(-2 * np.pi * 250 * np.arange(64) / SR)
    lp /= lp.sum()

    def chan() -> np.ndarray:
        x = rng.standard_normal(n) * decay * damp
        return np.convolve(x, lp, "full")[:n]

    ir = np.stack([chan(), chan()], 0)
    ir = np.concatenate([np.zeros((2, int(predelay * SR))), ir], 1)
    ir *= 0.5 / np.max(np.abs(ir))
    sf.write(path, ir.T, SR)


def run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stderr


def integrated_lufs(path: Path) -> float:
    err = run(["ffmpeg", "-hide_banner", "-i", str(path),
               "-af", "loudnorm=print_format=summary", "-f", "null", "-"])
    m = re.search(r"Input Integrated:\s+(-?[\d.]+)", err)
    return float(m.group(1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("-o", "--out-dir", type=Path, default=None)
    ap.add_argument("--lufs", type=float, default=-14.0)
    args = ap.parse_args()

    out_dir = args.out_dir or (args.inputs[0].parent / "enhanced")
    out_dir.mkdir(parents=True, exist_ok=True)
    ir = Path("/tmp/opencode") / "enhance_room_ir.wav"
    make_room_ir(ir)

    model, df_state, _ = init_df()
    assert df_state.sr() == SR

    for src in args.inputs:
        tmp = Path("/tmp/opencode") / f"{src.stem}_decoded.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(SR), str(tmp)])
        audio, sr = sf.read(tmp, dtype="float32")
        with torch.no_grad():
            out = enhance(model, df_state, torch.from_numpy(audio)[None])[0]
        denoised = out_dir / f"{src.stem}_denoised.wav"
        sf.write(denoised, out.numpy(), SR, subtype="FLOAT")

        mid = Path("/tmp/opencode") / f"{src.stem}_mid.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(denoised), "-i", str(ir),
             "-filter_complex",
             f"[0:a]{EQ_CHAIN}[a];[a][1:a]afir=wet={WET}:dry=1,aresample=48000",
             "-ar", str(SR), str(mid)])

        gain = args.lufs - integrated_lufs(mid)  # single-pass loudnorm undershoots
        final = out_dir / f"{src.stem}_final.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(mid),
             "-af", f"volume={gain:+.2f}dB,alimiter=limit=0.84:level=false",
             "-ar", str(SR), "-c:a", "pcm_s16le", str(final)])
        print(f"[enhance] {src.name}: gain {gain:+.2f} dB -> {final} "
              f"({integrated_lufs(final):.1f} LUFS)")


if __name__ == "__main__":
    main()
