---
name: audio-enhance
description: Enhance noisy/quiet customer voice recordings (m4a/aac/wav) into clean, loud, delivery-quality 48 kHz WAV — DeepFilterNet3 denoise, de-hiss EQ, small-room IR reverb, two-pass loudness to -14 LUFS. Use for any audio cleanup / 降噪 / 音质优化 / 音量提升 / de-hiss task on speech recordings in ~/ai/tts.
---

# audio-enhance

Speech-recording enhancement pipeline in `~/ai/tts`. Turns phone/mic
recordings that are noisy, quiet, and hissy into clean bright delivery WAVs.
One command per batch:

```bash
cd ~/ai/tts
venv/bin/python audio_enhance.py inputs/a.m4a inputs/b.m4a [-o out_dir] [--lufs -14]
# -> out_dir/a_final.wav (48 kHz PCM16), plus a_denoised.wav intermediates
```

Pipeline stages (all inside the script — don't hand-rerun partial chains):
decode (ffmpeg) → DeepFilterNet3 denoise (GPU, ~5 s/file) → EQ/de-hiss →
small-room stereo IR reverb (`afir` convolution) → compressor → measure LUFS
→ static makeup gain → limiter (−1.5 dBTP) → 48 kHz WAV.

## Hard-won lessons (do not rediscover)

- **Never stack a second FFT denoiser** (ffmpeg `afftdn`, noisereduce, RNNoise)
  after DeepFilterNet. Spectral subtraction on an already-denoised signal
  produces hollow "空空声"/underwater distortion. If hiss survives DeepFilterNet,
  fix it with EQ only (9.5 kHz shelf, −3 dB) — the remaining energy sits in
  the 6–10 kHz sibilance/breath band.
- **Never use multi-tap `aecho` for room feel.** Its comb filtering colors the
  voice ("空腔感"). Synthesize a stereo room IR (10 ms predelay, exp-decaying
  HF-damped noise, ~0.35 s RT, decorrelated L/R, seed 7 — see
  `make_room_ir()` in audio_enhance.py) and convolve with `afir=wet≈0.16:dry=1`.
- **De-hiss EQ is a pair, not a single shelf:** cut −3 dB @ 9.5 kHz **and**
  boost +1.5 dB @ 14 kHz. The cut alone makes the voice dull and "small";
  the air-band boost restores brightness (this combo also reads as louder).
- **Short voice clips target −14 LUFS, not −16.** After reverb is added, −16
  sounds quiet; −14 LUFS / −1.5 dBTP was A/B-approved for this use case.
- **Single-pass `loudnorm` undershoots ~1 dB on short files** (reverb tail
  confuses its live measurement). Always measure afterwards
  (`loudnorm=print_format=summary`, parse "Input Integrated") and apply the
  residual as a static `volume=+X.XXdB` — that is what the script does.
- **ffmpeg `agate` is a gate, not a downward expander** (ratio must be ≥ 1).
  Don't try to gate tail hiss with it; the EQ shelf + reverb tail masking is
  the right tool.
- `df.enhance.enhance(model, df_state, tensor)` works on tensors — bypass
  `df.io` completely (it needs `torchaudio.load/info`, removed in torchaudio
  2.11). A shim `torchaudio/backend/common.py` (AudioMetaData dataclass) was
  dropped into the venv so `from df.enhance import ...` imports; **recreate it
  if the venv is ever rebuilt**:
  ```python
  # venv/lib/python3.12/site-packages/torchaudio/backend/common.py
  from dataclasses import dataclass
  @dataclass
  class AudioMetaData:
      sample_rate: int; num_frames: int = 0; num_channels: int = 0
      bits_per_sample: int = 0; encoding: str = ""
  ```
- The venv has **no pip** — install with `uv pip install --python venv/bin/python <pkg>`.
- **scipy is broken in this venv** (numpy 1.26 vs scipy wanting ≥2.0). For
  spectral measurements use numpy rfft, e.g. tail-hiss check: RMS of the last
  0.6 s above 7 kHz (`20*log10` of windowed rfft bins) — compare before/after
  chains; good result is ≥8 dB down.
- This venv's scipy breakage means **do not** install anything that hard-depends
  on scipy unless you upgrade numpy (which would risk torch breakage).

## When the customer recording is a voice-clone reference

`*_final.wav` (processed) works well as a Qwen3-TTS clone reference, but if the
result sounds off, try `*_denoised.wav` instead — reverb tails in a reference
clip leak into cloned output prosody. Register in voices.json per the
qwen3-tts skill; 5–15 s steady speech is ideal, so pick the best single
segment rather than concatenating.

## Honest limits

Source is lossy AAC with a noise floor — lost detail (air, bandwidth) cannot
be truly recreated; "enhanced" means denoised, de-hissed, brightened and
loudness-normalized into a lossless 48 kHz container. Set expectations with
the requester if the original is severely clipped or distorted.
