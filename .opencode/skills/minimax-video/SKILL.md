---
name: minimax-video
description: Generate digital-human / scene videos with the MiniMax H3 video API (reference-to-video with lip-sync), then post-produce (concat, text overlay, BGM mix) with ffmpeg. Use for any talking-avatar video, year-end greeting video, or MiniMax-H3 clip generation task.
---

# Skill: minimax-video

Generate videos with **MiniMax-H3** via the video-generation V2 API, using
reference-to-video mode (reference image + reference audio = lip-synced digital
human). Then post-produce with ffmpeg.

## Environment

- API key in `~/ai/tts/.env` as `MINIMAX_TOKEN`. Load with
  `set -a; source ~/ai/tts/.env; set +a` (do not echo the value).
- Base URL: `https://api.minimax.cn` (China endpoint — this is what has been
  used and works; the docs also list `https://api.minimax.io`).
- Auth: `Authorization: Bearer $MINIMAX_TOKEN`, `Content-Type: application/json`.

## How it works (proven workflow, see video/generate_clips.py)

**Mode: reference-to-video.** Each request sends:

1. `text` — scene prompt (required).
2. `image_url` with `role: "reference_image"` — the cartoon avatar (data URI
   base64 is fine, ≤30 MB).
3. `audio_url` with `role: "reference_audio"` — a WAV slice of the narration
   for that scene. H3 lip-syncs the character to this audio, so no separate
   lip-sync step is needed. Output video carries this audio
   (`generate_audio: true`).

```python
payload = {
    "model": "MiniMax-H3",
    "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": data_uri(img, "image/png")}, "role": "reference_image"},
        {"type": "audio_url", "audio_url": {"url": data_uri(wav, "audio/wav")}, "role": "reference_audio"},
    ],
    "resolution": "2K",
    "duration": 13,          # integer seconds, 4-15
    "ratio": "16:9",
    "generate_audio": True,
    "aigc_watermark": False,
}
r = requests.post(f"{BASE}/v2/video_generation", headers=HEADERS, json=payload, timeout=120)
task_id = r.json()["task_id"]
```

**Async polling:** `GET /v2/query/video_generation/{task_id}` every ~20 s until
`status == "succeeded"` → download `task["content"]["url"]`. Terminal states:
`failed` / `cancelled`.

**Scene timing:** find narration sentence/paragraph boundaries with
`ffmpeg -i audio.wav -af silencedetect=noise=-35dB:d=0.3 -f null - 2>&1 |
grep silence_`, cut the voice into per-scene WAV segments, and request one clip
per scene with `duration` = rounded scene length (integer, 4–15 s; overshoot is
fine — trim at concat). Final concat can also use `acrossfade` for softer cuts
(the ray video used hard trims).

## Prompt template that worked

- Chinese prompts worked well; describe the character by pointing at the
  reference image ("the cartoon woman in the reference image, long silver-grey
  wavy hair ... must match the reference image exactly, same character
  throughout").
- Always include: "mouth and expressions must sync exactly to the reference
  audio", "no text/letters/numbers/subtitles/watermarks" (unless the scene
  *needs* on-screen text, e.g. a drone show spelling THANK YOU — then say so
  explicitly).
- One clip ≈ one scene. Don't cram more beats than the duration allows
  (~13 s handled 4–5 quick beats).

## Post-production (see video/post_produce.sh)

1. `trim=0:N,setpts=PTS-STARTPTS` each clip, `concat`, optional `drawtext`
   overlays (fade alpha in/out via `alpha=` expression; font
   `/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc` covers CJK).
2. BGM: `atrim`, `volume≈0.14`, `afade` in/out, `amix` with voice
   (`apad=whole_dur`, `duration=first`).
3. Encode: `-c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k`.
4. Royalty-free BGM used before: Kevin MacLeod "Wholesome" (CC-BY,
   incompetech) at `/tmp/opencode/bgm_try.mp3`.

## Gotchas

- Keep a copy of submitted `task_id`s — script resume pattern:
  `python generate_clips.py clip1=ID clip2=ID ...` avoids re-billing on rerun.
- `MINIMAX_TOKEN` from `.env`, NOT `MINIMAX_API_KEY` (old scripts used the
  latter name; the .env only defines `MINIMAX_TOKEN`).
- Reference image must be a clear, front-facing cartoon avatar for character
  consistency.
- 2K + long duration is slow (~5–15 min per clip). Poll patiently.
