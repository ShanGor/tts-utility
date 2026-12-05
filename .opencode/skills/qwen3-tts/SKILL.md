---
name: qwen3-tts
description: Generate high-quality, reproducible speech with Qwen3-TTS in ~/ai/tts — the primary TTS pipeline. Voices: p362 (professional American English female, default), p250 (professional British female, SE England — the "british" accent default), Chinese voices (peach, ray, chuanchuan). Use for any TTS / voice cloning / 语音合成 / 声音克隆 task.
---

# qwen3-tts

All commands run from `~/ai/tts`. Engine: Qwen3-TTS-12Hz-1.7B-Base (models/).
Output 24000 Hz mono WAV. GPU ~12 s per run incl. model load; CPU works but
takes minutes (`QWEN_DEVICE=cpu`).

## CLI (locked, reproducible defaults)

```bash
./say.sh "Your text here" out.wav            # default voice p362 (AmE female)
./say.sh "Text" out.wav --voice british      # British default = p250 (SE England,
                                             # professional workplace tone)
./say.sh "Text" out.wav --voice american     # American default = p362
./say.sh "文本" out.wav --voice peach         # Chinese voices: peach, ray, chuanchuan
./say.sh --list                              # voices + accent aliases (voices.json)
./say.sh "Text" out.wav --hd                 # + loudness-normalized 48 kHz version
./say.sh "Text" out.wav --seed 7 --temp 0.3  # override locked defaults
./say.sh --file script.txt out.wav           # long text from file
```

Accent aliases live in `voices.json` under `"defaults"` (american → p362,
british → p250). Other registered English voices: p276 (Oxford, RP-leaning),
p225 (Southern England).

Locked config: **xvec clone mode, seed 42, temp 0.25, top_p 0.9, top_k 50,
rep_penalty 1.05**. Properties (verified):

- Same text + same seed → **bit-identical** audio (md5-stable).
- Different seed or different text → same voice, pace within ~5 %; only
  minor stress differences. Safe for batch jobs.

Backend: `qwen_say.py` (voices from `voices.json`; xvec prompts cached in
`voice_samples/<name>_clone_prompt.pt`). `voice_samples/clone_p362.py` is the
older single-voice script kept for reference.

## Adding a new voice

1. Pick a reference clip: 5–15 s of clean, steady speech. The VCTK corpus
   (109 speakers, 48 kHz studio flac) is at `~/datasets/vctk-corpus/`;
   `speaker-info.csv` there lists age/gender/accent — 21 American speakers.
2. Add an entry to `voices.json` with `"ref": "<path to clip>"` and language.
3. First `./say.sh --voice <name>` run builds and caches the xvec prompt.

## Hard-won lessons (do not rediscover)

- **xvec mode only.** `x_vector_only_mode=True` clones timbre via speaker
  embedding — clean. ICL mode (`ref_code` context) leaks the reference clip's
  room tone/pace into the output and drifts badly across seeds (17 s vs 22 s
  for the same text at temp 0.5).
- **Never greedy.** `do_sample=False` on this codec LM degrades audio badly
  (muffled, 3× too long, repetitive) even with `subtalker_dosample=False`.
  Determinism comes from the fixed seed, not greedy decoding.
- **Low temperature = stability.** temp ≥0.7 makes style/pace random per run;
  0.2–0.3 keeps them locked while preserving quality.
- Matcha-TTS (22 kHz, thin) and F5-TTS+vocos ("telephone" artifacts) were
  quality dead ends (the old ~/ai/tts-matcha setup, since deleted);
  F5+BigVGAN distorts (mel mismatch). Spectral analysis showed F5's bandwidth
  was fine — the artifacts come from the vocoder, so EQ/post-processing
  cannot fix them. Don't revisit these engines.
- Final deliverables live in `outputs/` (e.g. hermes_final_48k.wav).
- `say.sh --hd` chain (highpass 70 Hz, 2:1 compression, loudnorm -16 LUFS,
  48 kHz) is the delivery format for company audio.

## HTTP server (for agents / repeated calls)

```bash
./run_online_server.sh                 # http://127.0.0.1:8001
HOST=0.0.0.0 PORT=8000 ./run_online_server.sh
VOICE_CLONE_PROMPT=voice_samples/p362_clone_prompt.pt ./run_online_server.sh
```

Server details: README.md. Server default voice is Peach; pass
VOICE_CLONE_PROMPT to serve p362. Batch CLI above is simpler for one-offs.
