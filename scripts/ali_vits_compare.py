#!/usr/bin/env python3
"""Create a short, upbeat Persian comparison using one likely female and one male speaker."""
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
OUTPUT = ROOT / "speaker-gender-30s.mp3"

# Same lively Persian passage for both voices; the model has no explicit emotion control.
TEST_TEXT = (
    "سلام! امروز یه روز تازه و پر از فرصته. "
    "بیا با انرژی شروع کنیم، چیزهای تازه یاد بگیریم "
    "و به هدف‌هامون نزدیک‌تر بشیم. آماده‌ای؟ پس بزن بریم!"
)

# ID 1 (gptinformal) was the highest-pitched non-labelled speaker in the prior comparison;
# ID 3 is explicitly named psd_M04 in the model's speaker map.
SPEAKERS = [("gptinformal — likely female by acoustic pitch", 1),
            ("psd_M04 — male-labelled", 3)]
NOISE_SCALE = 0.667
LENGTH_SCALE = 1.0
NOISE_W = 0.8
GAP_SECONDS = 0.8


def main() -> None:
    if not MODEL.is_file() or not CONFIG.is_file():
        raise FileNotFoundError("The ONNX model or its matching JSON config is missing.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the comparison MP3.")

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    speaker_map = cfg.get("speaker_id_map", {})
    for label, sid in SPEAKERS:
        if sid not in {int(v) for v in speaker_map.values()}:
            raise RuntimeError(f"Selected speaker ID {sid} is absent from model config.")

    frontend_name = cfg.get("text_frontend", "phonemes")
    from persian_tts.text import get_frontend
    _, encode = get_frontend(frontend_name)
    token_ids = encode(TEST_TEXT)
    if not token_ids:
        raise RuntimeError("The Persian frontend returned no phoneme IDs.")

    ids = np.asarray([token_ids], dtype=np.int64)
    sample_rate = int(cfg["audio"]["sample_rate"])
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    scales = np.asarray([NOISE_SCALE, LENGTH_SCALE, NOISE_W], dtype=np.float32)
    silence = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.float32)
    parts: list[np.ndarray] = []
    order: list[str] = []

    print(f"ONNX SHA256: {hashlib.sha256(MODEL.read_bytes()).hexdigest()}")
    print(f"Sample rate: {sample_rate}; frontend: {frontend_name}")
    print(f"Text: {TEST_TEXT}")

    for index, (label, speaker_id) in enumerate(SPEAKERS):
        outputs = session.run(
            None,
            {
                "input": ids,
                "input_lengths": np.asarray([ids.shape[1]], dtype=np.int64),
                "scales": scales,
                "sid": np.asarray([speaker_id], dtype=np.int64),
            },
        )
        audio = np.asarray(outputs[0])
        if audio.ndim == 3:
            audio = audio[0, 0]
        elif audio.ndim == 2:
            audio = audio[0]
        else:
            raise RuntimeError(f"Unexpected audio tensor shape for {label}: {audio.shape}")
        if audio.size < sample_rate // 2 or not np.isfinite(audio).all():
            raise RuntimeError(f"Invalid audio generated for {label}.")
        audio = audio.astype(np.float32, copy=False)
        parts.append(audio)
        order.append(f"{speaker_id}:{label}")
        print(f"{label}: {audio.size / sample_rate:.2f} seconds")
        if index < len(SPEAKERS) - 1:
            parts.append(silence)

    combined = np.concatenate(parts)
    duration = combined.size / sample_rate
    if duration > 32:
        raise RuntimeError(f"Comparison is too long ({duration:.2f}s); shorten the test text.")
    with tempfile.TemporaryDirectory(prefix="ali-vits-") as temp_dir:
        wav_path = Path(temp_dir) / "comparison.wav"
        sf.write(wav_path, combined, sample_rate, subtype="PCM_16")
        attribution = (
            "Persian VITS TTS by Ali Fathi (CC BY 4.0); "
            "dataset credits: LibriTTS-R and FLEURS where applicable. "
            f"Speaker order: {'; '.join(order)}"
        )
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "160k",
             "-metadata", "artist=Ali Fathi",
             "-metadata", f"comment={attribution}", str(OUTPUT)],
            check=True,
        )

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("The comparison MP3 was not created.")
    print(f"Final duration: {duration:.2f} seconds")
    print(f"MP3 bytes: {OUTPUT.stat().st_size}")


if __name__ == "__main__":
    main()
