#!/usr/bin/env python3
"""Ali Fathi Persian VITS ONNX runner. This file intentionally does not use Edge TTS.

Default speaker is psd_M40. The speaker ID is read from the model's own ONNX
metadata; the script refuses to silently substitute another voice.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

MODEL_REPO = "alifthi/persian-TTS"  # Official Ali Fathi VITS model; never Edge/Farid.
ROOT = Path(__file__).resolve().parent


def resolve_speaker(mapping: dict[str, int], requested: str) -> tuple[str, int]:
    if requested in mapping:
        return requested, int(mapping[requested])
    # Permit only an unambiguous case-insensitive exact match.
    matches = [k for k in mapping if k.casefold() == requested.casefold()]
    if len(matches) == 1:
        key = matches[0]
        return key, int(mapping[key])
    # M40 may be stored with or without the dataset prefix. Accept it only
    # when exactly one mapping entry identifies that speaker.
    if requested.casefold() in {"m40", "psd_m40"}:
        matches = [k for k in mapping if k.casefold().split("_")[-1] == "m40"]
        if len(matches) == 1:
            key = matches[0]
            return key, int(mapping[key])
    raise ValueError(
        f"Speaker {requested!r} is not uniquely present in model metadata. "
        f"Available speakers: {', '.join(mapping.keys())}"
    )


def split_text(text: str) -> list[str]:
    # Synthesize each complete paragraph as one utterance. Splitting at every
    # punctuation mark resets the VITS prosody repeatedly and can create a
    # bright/ringing pitch onset at the start of each fragment.
    paragraphs = re.split(r"\n\s*\n+", text.strip())
    return [p.strip().replace("\n", " ") for p in paragraphs if p.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize Persian speech with Ali Fathi VITS (M40).")
    ap.add_argument("--text-file", default=str(ROOT / "narration.txt"))
    ap.add_argument("--out", default=str(ROOT / "narration.mp3"))
    ap.add_argument("--speaker", default=os.getenv("TTS_SPEAKER", "psd_M40"))
    ap.add_argument("--noise-scale", type=float, default=float(os.getenv("TTS_NOISE_SCALE", "0.0")))
    ap.add_argument("--length-scale", type=float, default=float(os.getenv("TTS_LENGTH_SCALE", "1.05")))
    ap.add_argument("--pause-ms", type=int, default=int(os.getenv("TTS_PAUSE_MS", "180")))
    ap.add_argument("--model", default=os.getenv("ALI_TTS_MODEL", MODEL_REPO))
    args = ap.parse_args()

    text = Path(args.text_file).read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError("Narration text is empty.")

    model_path = hf_hub_download(repo_id=args.model, filename="onnx/model.onnx")
    config_path = hf_hub_download(repo_id=args.model, filename="onnx/model.onnx.json")

    import json
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)

    speaker_map = cfg.get("speaker_id_map") or {}
    if not speaker_map:
        raise RuntimeError("The ONNX sidecar has no speaker_id_map; refusing to guess the M40 ID.")
    speaker_name, speaker_id = resolve_speaker(speaker_map, args.speaker)

    from persian_tts.text import get_frontend
    frontend_name = cfg.get("text_frontend", "chars")
    _, encode = get_frontend(frontend_name)

    import onnxruntime as ort
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    sample_rate = int(cfg.get("audio", {}).get("sample_rate", 22050))
    scales = np.asarray([args.noise_scale, args.length_scale, 0.8], dtype=np.float32)
    sid = np.asarray([speaker_id], dtype=np.int64)

    segments = split_text(text)
    rendered = []
    pause = np.zeros(int(sample_rate * max(0, args.pause_ms) / 1000), dtype=np.float32)

    for index, segment in enumerate(segments):
        ids = np.asarray([encode(segment)], dtype=np.int64)
        if ids.size == 0 or ids.shape[1] == 0:
            continue
        result = session.run(
            None,
            {
                "input": ids,
                "input_lengths": np.asarray([ids.shape[1]], dtype=np.int64),
                "scales": scales,
                "sid": sid,
            },
        )[0]
        audio = np.asarray(result, dtype=np.float32).reshape(-1)
        if audio.size:
            rendered.append(audio)
            if index < len(segments) - 1:
                rendered.append(pause)

    if not rendered:
        raise RuntimeError("The model returned no audio.")
    waveform = np.concatenate(rendered)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to create the requested MP3 output.")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        sf.write(wav_path, waveform, sample_rate, subtype="PCM_16")
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(wav_path),
             "-af", "lowshelf=f=1000:g=20.0,highshelf=f=10:g=-5.0",
             "-codec:a", "libmp3lame", "-q:a", "2", str(out_path)],
            check=True,
        )
    finally:
        wav_path.unlink(missing_ok=True)

    if not out_path.is_file() or out_path.stat().st_size < 1000:
        raise RuntimeError("MP3 output was not created correctly.")

    print(f"Engine: Ali Fathi Persian VITS ONNX ({args.model})")
    print(f"Speaker: {speaker_name} (sid={speaker_id})")
    print(f"Frontend: {frontend_name}; sample rate: {sample_rate}")
    print(f"noise_scale={args.noise_scale}; length_scale={args.length_scale}; pause_ms={args.pause_ms}")
    print(f"Duration: {waveform.size / sample_rate:.2f}s")
    print(f"MP3: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
