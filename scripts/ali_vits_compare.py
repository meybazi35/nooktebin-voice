#!/usr/bin/env python3
"""Controlled Ali Fathi VITS male-speaker/noise-scale comparison."""
# Quality lab: compare model-default stochasticity before any audio post-processing.
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / ".cache" / "ali-vits" / "onnx" / "model.onnx"
CONFIG = ROOT / ".cache" / "ali-vits" / "onnx" / "model.onnx.json"
DICTIONARY = ROOT / "pronunciation_dictionary.json"
OUTPUT = ROOT / "ali-vits-quality-test.mp3"

TEST_TEXT = "برای هفت روز، همهٔ هزینه‌هات رو یادداشت کن؛ بعد دو خرج غیرضروری رو کنار بذار."
# Two male-labelled voices, with identical text and duration settings.
CANDIDATES = [("psd_M04", 3), ("psd_M40", 6)]
NOISE_SCALES = [float(x) for x in os.getenv("ALI_VITS_NOISE_SCALES", "0.45,0.667,0.8").split(",")]
LENGTH_SCALE = float(os.getenv("ALI_VITS_LENGTH_SCALE", "1.0"))
GAP_SECONDS = float(os.getenv("ALI_VITS_GAP_SECONDS", "1.1"))
# The third ONNX scale is documented as unused by this model.
UNUSED_SCALE = 0.8

CHAR_MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "ـ": ""})

def normalize_persian(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(CHAR_MAP)
    return " ".join(text.replace("\u200c", "\u200c").split()).strip()

def main() -> None:
    if not MODEL.is_file() or not CONFIG.is_file():
        raise FileNotFoundError("The ONNX model or matching JSON config is missing.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the final MP3.")

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    speaker_map = cfg.get("speaker_id_map")
    if not isinstance(speaker_map, dict) or not speaker_map:
        raise RuntimeError("The model config has no speaker_id_map.")

    _, encode = __import__("persian_tts.text", fromlist=["get_frontend"]).get_frontend(
        cfg.get("text_frontend", "phonemes")
    )
    from pronunciation import apply_pronunciation_dictionary, load_pronunciation_dictionary
    dictionary = load_pronunciation_dictionary(DICTIONARY)
    text = apply_pronunciation_dictionary(normalize_persian(TEST_TEXT), dictionary)
    if not text:
        raise RuntimeError("Pronunciation preparation returned empty text.")

    configured_ids = {int(value) for value in speaker_map.values()}
    missing = [sid for _, sid in CANDIDATES if sid not in configured_ids]
    if missing:
        raise RuntimeError(f"Speaker IDs missing from model config: {missing}")

    sample_rate = int(cfg["audio"]["sample_rate"])
    ids = np.asarray([encode(text)], dtype=np.int64)
    if ids.shape[1] == 0:
        raise RuntimeError("Phoneme frontend returned no IDs.")

    print(f"Model SHA256: {hashlib.sha256(MODEL.read_bytes()).hexdigest()}")
    print(f"Sample rate: {sample_rate} Hz | length_scale={LENGTH_SCALE}")
    print(f"Noise-scale sweep: {NOISE_SCALES}; third scale is unused by this model")
    print(f"Same Persian text for every candidate: {text}")

    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    silence = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.float32)
    parts = []
    total_samples = 0
    candidate_index = 0

    for name, speaker_id in CANDIDATES:
        for noise_scale in NOISE_SCALES:
            candidate_index += 1
            scales = np.asarray([noise_scale, LENGTH_SCALE, UNUSED_SCALE], dtype=np.float32)
            outputs = session.run(None, {
                "input": ids,
                "input_lengths": np.asarray([ids.shape[1]], dtype=np.int64),
                "scales": scales,
                "sid": np.asarray([speaker_id], dtype=np.int64),
            })
            audio = np.asarray(outputs[0])
            if audio.ndim == 3:
                audio = audio[0, 0]
            elif audio.ndim == 2:
                audio = audio[0]
            else:
                raise RuntimeError(f"Unexpected audio tensor shape: {audio.shape}")
            if audio.size < sample_rate // 2 or not np.isfinite(audio).all():
                raise RuntimeError(f"Invalid audio for {name}, noise_scale={noise_scale}.")
            audio = audio.astype(np.float32, copy=False)
            parts.append(audio)
            total_samples += audio.size
            print(f"Candidate {candidate_index}: {name} (sid={speaker_id}), noise_scale={noise_scale}, {audio.size/sample_rate:.2f}s")
            if candidate_index < len(CANDIDATES) * len(NOISE_SCALES):
                parts.append(silence)
                total_samples += silence.size

    combined = np.concatenate(parts)
    duration = total_samples / sample_rate
    with tempfile.TemporaryDirectory(prefix="ali-vits-quality-") as temp_dir:
        wav_path = Path(temp_dir) / "temporary.wav"
        sf.write(wav_path, combined, sample_rate, subtype="PCM_16")
        note = (
            "Ali Fathi Persian VITS CC BY 4.0; order: M04 noise 0.45, 0.667, 0.8; "
            "then M40 noise 0.45, 0.667, 0.8; length_scale=1.0; "
            "third ONNX scale documented unused"
        )
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "192k",
            "-metadata", "artist=Ali Fathi",
            "-metadata", f"comment={note}",
            str(OUTPUT),
        ], check=True)

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("Final MP3 was not created.")
    print(f"Final MP3 duration: {duration:.2f}s")
    print(f"Final MP3 size: {OUTPUT.stat().st_size} bytes")

if __name__ == "__main__":
    main()
