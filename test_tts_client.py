#!/usr/bin/env python3
"""Test client for the real-time TTS server.

Usage:
    # batch mode
    python test_tts_client.py "Hello there, this is a test." out.wav

    # streaming mode (measures time-to-first-chunk, saves all audio)
    python test_tts_client.py --stream "Sentence one. Sentence two!" out.wav

Requires: requests (in venv), server running on 127.0.0.1:8000
"""

import argparse
import sys
import time

import numpy as np
import requests


def run_batch(text: str, out: str, url: str) -> None:
    t0 = time.time()
    r = requests.post(f"{url}/tts", json={"text": text}, timeout=300)
    r.raise_for_status()
    with open(out, "wb") as f:
        f.write(r.content)
    print(f"Batch: got {len(r.content)} bytes WAV in {time.time()-t0:.2f}s -> {out}")


def run_stream(text: str, out: str, url: str) -> None:
    t0 = time.time()
    r = requests.post(f"{url}/tts/stream", json={"text": text}, timeout=300, stream=True)
    r.raise_for_status()
    sr = int(r.headers.get("X-Sample-Rate", "24000"))
    pcm = bytearray()
    n_chunks = 0
    first = True
    for chunk in r.iter_content(chunk_size=None):
        if not chunk:
            continue
        if first:
            print(f"Time to first audio: {time.time()-t0:.2f}s (sample rate {sr} Hz)")
            first = False
        pcm.extend(chunk)
        n_chunks += 1
        print(f"  chunk {n_chunks}: +{len(chunk)} bytes at t={time.time()-t0:.2f}s")
    total = time.time() - t0
    wav = np.frombuffer(bytes(pcm), dtype="<i2").astype(np.float32) / 32767.0
    import soundfile as sf
    sf.write(out, wav, sr)
    dur = len(wav) / sr
    print(f"Stream: {n_chunks} chunks, {dur:.2f}s audio in {total:.2f}s "
          f"(RTF={total/dur:.2f}) -> {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("output", nargs="?", default="client_out.wav")
    p.add_argument("--stream", action="store_true", help="use streaming endpoint")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    args = p.parse_args()

    if args.stream:
        run_stream(args.text, args.output, args.url)
    else:
        run_batch(args.text, args.output, args.url)


if __name__ == "__main__":
    main()
