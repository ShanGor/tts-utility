#!/usr/bin/env python3
"""Real-time TTS server for Qwen3-TTS.

Backed by faster-qwen3-tts (https://github.com/andimarafioti/faster-qwen3-tts):
the talker/code-predictor decode step runs as replayed CUDA graphs and audio
is decoded token-by-token, so /tts/stream yields playable PCM while the model
is still generating — time to first audio is a few hundred milliseconds
instead of one whole-sentence synthesis. The model stays loaded in GPU memory;
the server keeps the same HTTP contract as before:

  1. Batch:    POST /tts            -> whole text -> single WAV file
  2. Realtime: POST /tts/stream     -> raw PCM16 stream (chunk_size=8,
                                       ~667 ms of audio per yielded chunk)

Client contract for /tts/stream:
    Response headers include X-Sample-Rate (e.g. 24000).
    Body is a stream of little-endian signed 16-bit PCM chunks.
    Just concatenate and play.

Usage:
    python tts_server.py [--host 127.0.0.1] [--port 8001]
"""

import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import io
import logging
import os
import re
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tts_server")

DEFAULT_MODEL = "models/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_VOICE_CLONE_PROMPT = "voice_samples/peach_clone_prompt.pt"

DEFAULT_VOICE_INSTRUCTION = (
    "Speak clearly and naturally in the requested language, at a steady moderate pace. "
    "Use a professional, calm and warm tone, with natural short pauses and restrained intonation."
)

# The 12 Hz codec renders at 24 kHz; declared up front because the streaming
# response headers must be set before the first audio chunk exists.
SAMPLE_RATE = 24000


@contextmanager
def voice_rng(instruct: str) -> Iterator[None]:
    """Reuse voice sampling across requests without changing global RNG state.

    Generation already holds the service's GPU lock. Seed by voice description,
    never text, so sentence boundaries do not choose a fresh random delivery.
    This reduces sampling variation for a stable reference speaker.
    """
    seed = int.from_bytes(hashlib.sha256(instruct.encode()).digest()[:8], "big")
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield

# Decode/output bound: a single generate call caps at max_new_tokens (2048
# steps ≈ 170 s of audio), so very long inputs are split into segments that
# are synthesized sequentially (each still streams token-by-token).
MAX_SEGMENT_CHARS = 600

_SENTENCE_RE = re.compile(r"[^.!?…\n。！？]+[.!?…。！？]*[\"')\」\]]*\s*|\n+", re.UNICODE)


def split_segments(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.findall(text)]
    parts = [p for p in parts if p]
    segments: list[str] = []
    current = ""
    for part in parts:
        if current and len(current) + len(part) > MAX_SEGMENT_CHARS:
            segments.append(current)
            current = part
        else:
            current = f"{current} {part}".strip() if current else part
    if current:
        segments.append(current)
    return segments or [text.strip()]


def pcm16_bytes(wav: np.ndarray) -> bytes:
    return (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def wav_bytes(wav: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16_bytes(wav))
    return buf.getvalue()


# --------------------------------------------------------------------------
# Model wrapper: loaded once, CUDA graphs captured at startup, GPU work
# serialized through a single lock (the graphs/static cache are not reentrant).
# --------------------------------------------------------------------------

class TTS:
    def __init__(
        self,
        model_path: str,
        default_instruct: str,
        max_seq_len: int,
        chunk_size: int,
        voice_clone_prompt_path: str | None,
    ):
        from faster_qwen3_tts import FasterQwen3TTS

        log.info("Loading model %s (faster-qwen3-tts) ...", model_path)
        self.model = FasterQwen3TTS.from_pretrained(
            model_path,
            device="cuda",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            max_seq_len=max_seq_len,
            backend="torch",
        )
        log.info("Capturing CUDA graphs (warmup) ...")
        self.model.warmup()
        self.default_instruct = default_instruct
        self.chunk_size = chunk_size
        self.sample_rate = SAMPLE_RATE
        self.lock = asyncio.Lock()
        self.voice_clone_prompt = None
        if voice_clone_prompt_path:
            model_type = getattr(getattr(self.model.model, "model", None), "tts_model_type", None)
            if model_type != "base":
                raise ValueError("A voice clone prompt requires a Qwen3-TTS Base model")
            prompt_path = Path(voice_clone_prompt_path)
            if not prompt_path.is_absolute():
                prompt_path = Path(__file__).resolve().parent / prompt_path
            if not prompt_path.is_file():
                raise FileNotFoundError(f"Voice clone prompt not found: {prompt_path}")
            self.voice_clone_prompt = torch.load(
                prompt_path, map_location="cpu", weights_only=True
            )
            required = {"ref_code", "ref_spk_embedding", "x_vector_only_mode", "icl_mode"}
            if not isinstance(self.voice_clone_prompt, dict) or not required.issubset(
                self.voice_clone_prompt
            ):
                raise ValueError(f"Invalid voice clone prompt: {prompt_path}")
            if not self.voice_clone_prompt["x_vector_only_mode"][0]:
                raise ValueError("The default Peach prompt must use speaker-embedding-only mode")
            log.info("Loaded voice clone prompt %s", prompt_path)
        # Names map only to operator-owned assets; requests never supply paths.
        self.voice_prompts = {}
        if self.voice_clone_prompt is not None:
            for name in ("peach", "chuanchuan", "ray"):
                path = Path(__file__).resolve().parent / "voice_samples" / f"{name}_clone_prompt.pt"
                if path.is_file():
                    prompt = torch.load(path, map_location="cpu", weights_only=True)
                    if not isinstance(prompt, dict) or not required.issubset(prompt):
                        raise ValueError(f"Invalid named voice prompt: {name}")
                    if not prompt["x_vector_only_mode"][0]:
                        raise ValueError(f"Named voice requires speaker-embedding-only mode: {name}")
                    self.voice_prompts[name] = prompt
                    log.info("Loaded named voice %s", name)
        # "Auto" lets the model resolve Latin-script languages on its own; fall
        # back to the previous server default if this build rejects it.
        try:
            self.model.model._validate_languages(["Auto"])
            self.default_language = "Auto"
        except Exception:
            self.default_language = "English"
        log.info("Model ready (default language: %s).", self.default_language)

    def resolve_voice(self, name: str | None):
        if name is None:
            return self.voice_clone_prompt
        if name not in self.voice_prompts:
            raise HTTPException(status_code=422, detail="Voice unavailable")
        return self.voice_prompts[name]

    def synthesize_segments(self, text: str, language: str, instruct: str, voice_name: str | None = None):
        """Yields (pcm16 bytes) per decoded chunk across all segments."""
        prompt = self.resolve_voice(voice_name)
        voice = instruct or self.default_instruct
        for segment in split_segments(text):
            with voice_rng(voice):
                if prompt is not None:
                    audio = self.model.generate_voice_clone_streaming(
                        text=segment,
                        language=language or self.default_language,
                        instruct=voice,
                        voice_clone_prompt=prompt,
                        chunk_size=self.chunk_size,
                    )
                else:
                    audio = self.model.generate_voice_design_streaming(
                        text=segment,
                        instruct=voice,
                        language=language or self.default_language,
                        chunk_size=self.chunk_size,
                    )
                for wav, _sr, _timing in audio:
                    yield pcm16_bytes(wav)

    def synthesize_batch(self, text: str, language: str, instruct: str, voice_name: str | None = None):
        prompt = self.resolve_voice(voice_name)
        voice = instruct or self.default_instruct
        with voice_rng(voice):
            if prompt is not None:
                return self.model.generate_voice_clone(
                    text=text,
                    language=language or self.default_language,
                    instruct=voice,
                    voice_clone_prompt=prompt,
                )
            return self.model.generate_voice_design(
                text, voice, language or self.default_language,
            )


class TTSRequest(BaseModel):
    voice_name: str | None = Field(default=None, max_length=64)
    text: str = Field(..., min_length=1)
    language: str | None = None  # None -> server default (Auto when supported)
    instruct: str | None = None  # None -> server default voice persona


def create_app(
    model_path: str,
    instruct: str,
    max_seq_len: int,
    chunk_size: int,
    voice_clone_prompt_path: str | None,
) -> FastAPI:
    app = FastAPI(title="Qwen3-TTS Server (realtime)")
    tts = TTS(model_path, instruct, max_seq_len, chunk_size, voice_clone_prompt_path)

    @app.get("/health")
    def health():
        return {"status": "ok", "sample_rate": tts.sample_rate}

    @app.get("/voices")
    def voices():
        return {"voices": list(tts.voice_prompts)}

    @app.post("/tts")
    async def tts_batch(req: TTSRequest):
        """Batch mode: whole text in, single WAV file out."""
        tts.resolve_voice(req.voice_name)
        async with tts.lock:
            try:
                audio_list, sr = await asyncio.to_thread(
                    tts.synthesize_batch,
                    req.text,
                    req.language or tts.default_language,
                    req.instruct or tts.default_instruct,
                    req.voice_name,
                )
            except Exception:
                log.exception("generation failed")
                raise HTTPException(status_code=500, detail="generation failed")
        wav = np.concatenate(audio_list) if len(audio_list) > 1 else audio_list[0]
        return Response(content=wav_bytes(wav, sr), media_type="audio/wav")

    @app.post("/tts/stream")
    async def tts_stream(req: TTSRequest, request: Request):
        """Realtime mode: streams raw PCM16 chunks as they are decoded.

        A worker thread pulls the (synchronous, pull-based) streaming
        generator; the async response consumes the queue, so generation and
        delivery overlap. The GPU lock is held until generation actually ends,
        not merely until the response object is returned. Client disconnect
        sets a stop flag without waiting; the worker then halts and releases
        the lock itself, even when the response was cancelled.
        """
        tts.resolve_voice(req.voice_name)
        await tts.lock.acquire()

        def worker(queue: asyncio.Queue, stop: threading.Event) -> None:
            try:
                for pcm in tts.synthesize_segments(
                    req.text, req.language or "", req.instruct or "", req.voice_name
                ):
                    if stop.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)
            except Exception as exc:  # surfaced to the response iterator
                log.exception("streaming generation failed")
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                # The worker owns generation, so it must also own lock release.
                # A cancelled StreamingResponse is not guaranteed to finish
                # awaits in its own finally block.
                loop.call_soon_threadsafe(queue.put_nowait, None)
                loop.call_soon_threadsafe(tts.lock.release)

        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        loop = asyncio.get_running_loop()
        thread = threading.Thread(target=worker, args=(queue, stop), daemon=True)

        async def pcm():
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        return
                    if isinstance(item, Exception):
                        raise HTTPException(status_code=500, detail="generation failed")
                    yield item
            finally:
                # Synchronous and cancellation-safe. The worker notices this
                # between decoded chunks and releases the GPU lock itself.
                stop.set()

        thread_started = False
        try:
            thread.start()
            thread_started = True
            return StreamingResponse(
                pcm(),
                media_type="application/octet-stream",
                headers={
                    "X-Sample-Rate": str(tts.sample_rate),
                    "X-Format": "pcm16le",
                    "X-Accel-Buffering": "no",
                    "Cache-Control": "no-store, no-transform",
                },
            )
        except BaseException:
            stop.set()
            if not thread_started:
                tts.lock.release()
            raise

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Realtime Qwen3-TTS server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--voice-clone-prompt",
        default=None,
        help="Precomputed Qwen Base voice-clone prompt (.pt); Base defaults to the Peach prompt.",
    )
    parser.add_argument("--instruct", default=DEFAULT_VOICE_INSTRUCTION,
                        help="Default voice persona instruction")
    parser.add_argument("--max-seq-len", type=int, default=4096,
                        help="Static KV-cache sequence length")
    parser.add_argument("--chunk-size", type=int, default=8,
                        help="Decode steps per yielded audio chunk (~83 ms each)")
    args = parser.parse_args()

    voice_clone_prompt = args.voice_clone_prompt
    if voice_clone_prompt is None and Path(args.model).name.endswith("-Base"):
        voice_clone_prompt = DEFAULT_VOICE_CLONE_PROMPT

    app = create_app(
        args.model,
        args.instruct,
        args.max_seq_len,
        args.chunk_size,
        voice_clone_prompt,
    )

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
