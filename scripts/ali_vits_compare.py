#!/usr/bin/env python3
"""Synthesize the same Persian test passage with every speaker in Ali Fathi VITS."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".cache" / "ali-vits" / "onnx" / "model.onnx"
CONFIG = ROOT / ".cache" / "ali-vits" / "onnx" / "model.onnx.json"
OUTPUT = ROOT / "speaker-comparison.mp3"

TEST_TEXT = (
    "رشدِ مُرَکَّب با قَضاوَتِ درست و انتخاب‌های کوچک شکل می‌گیرد. "
    "بِمَحض اینکه موجودی صندوق به حد نصاب برسد، می‌توانی یک داراییِ کوچک و مُوَلِّد بخری. "
    "این چَرخِه را با دقت ادامه بده. "
    "برای ادامه، روی گزینهٔ کِلیک کن. "
    "مبلغ یک میلیون دویست هزار تومان و بیست و هشت میلیون نهصد هزار تومان است. "
    "این پول را اَز دَسترَسِ خَرج کَردَن خارج کن."
)

NOISE_SCALE = 0.667  # Standard VITS-style stochasticity; compare against prior 0.0 run
LENGTH_SCALE = 1.12
NOISE_W = 0.8
GAP_SECONDS = 1.5


def main() -> None:
    if not MODEL.is_file() or not CONFIG.is_file():
        raise FileNotFoundError("The ONNX model or its matching JSON config is missing.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the comparison MP3.")

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    speaker_map = cfg.get("speaker_id_map")
    if not isinstance(speaker_map, dict) or not speaker_map:
        raise RuntimeError("The model config has no speaker_id_map.")

    frontend_name = cfg.get("text_frontend", "phonemes")
    from persian_tts.text import get_frontend

    _, encode = get_frontend(frontend_name)
    token_ids = encode(TEST_TEXT)
    if not token_ids:
        raise RuntimeError("The Persian frontend returned no phoneme IDs.")

    ids = np.asarray([token_ids], dtype=np.int64)
    sample_rate = int(cfg["audio"]["sample_rate"])
    speakers = sorted(
        ((str(name), int(sid)) for name, sid in speaker_map.items()),
        key=lambda item: item[1],
    )

    model_sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    model_bytes = MODEL.stat().st_size
    print(f"ONNX bytes: {model_bytes}")
    print(f"ONNX MiB: {model_bytes / (1024 * 1024):.3f}")
    print(f"ONNX SHA256: {model_sha}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Frontend: {frontend_name}")
    print(f"Speakers: {len(speakers)}")
    print(f"Test characters: {len(TEST_TEXT)}")
    print(f"length_scale: {LENGTH_SCALE}")

    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    scales = np.asarray([NOISE_SCALE, LENGTH_SCALE, NOISE_W], dtype=np.float32)
    silence = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.float32)
    clips: list[np.ndarray] = []

    for name, speaker_id in speakers:
        sid = np.asarray([speaker_id], dtype=np.int64)
        outputs = session.run(
            None,
            {
                "input": ids,
                "input_lengths": np.asarray([ids.shape[1]], dtype=np.int64),
                "scales": scales,
                "sid": sid,
            },
        )
        audio = np.asarray(outputs[0])
        if audio.ndim == 3:
            audio = audio[0, 0]
        elif audio.ndim == 2:
            audio = audio[0]
        else:
            raise RuntimeError(f"Unexpected audio tensor shape for {name}: {audio.shape}")
        if audio.size < sample_rate // 2 or not np.isfinite(audio).all():
            raise RuntimeError(f"Invalid audio generated for speaker {name}.")
        clips.append(audio.astype(np.float32, copy=False))
        print(f"Speaker {speaker_id} ({name}): {audio.size / sample_rate:.2f} seconds")

    parts: list[np.ndarray] = []
    for index, clip in enumerate(clips):
        parts.append(clip)
        if index < len(clips) - 1:
            parts.append(silence)
    combined = np.concatenate(parts)

    with tempfile.TemporaryDirectory(prefix="ali-vits-") as temp_dir:
        wav_path = Path(temp_dir) / "speaker-comparison.wav"
        sf.write(wav_path, combined, sample_rate, subtype="PCM_16")
        speaker_order = ", ".join(f"{sid}:{name}" for name, sid in speakers)
        attribution = (
            "Persian VITS TTS — created by Ali Fathi (CC BY 4.0). "
            "Dataset credits: LibriTTS-R and FLEURS where applicable. "
            f"Speaker order: {speaker_order}"
        )
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "160k",
                "-metadata", "artist=Ali Fathi",
                "-metadata", f"comment={attribution}",
                str(OUTPUT),
            ],
            check=True,
        )

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("The comparison MP3 was not created.")
    print(f"MP3 bytes: {OUTPUT.stat().st_size}")
    print(f"Speaker order: {speaker_order}")


if __name__ == "__main__":
    main()
