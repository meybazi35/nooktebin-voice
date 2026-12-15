#!/usr/bin/env python3
"""Compare the four male-labelled Ali Fathi VITS speakers on identical Persian text."""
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
OUTPUT = ROOT / "ali-vits-male-voice-candidates.mp3"

# Keep the exact same line for every speaker so timbre can be compared fairly.
TEST_TEXT = "برای هفت روز، همهٔ هزینه‌هات رو یادداشت کن؛ بعد دو خرج غیرضروری رو کنار بذار."
CANDIDATES = [
    ("psd_M04", 3),
    ("psd_M12", 4),
    ("psd_M27", 5),
    ("psd_M40", 6),
]

# Slightly more natural variation and a less dragged-out delivery than the prior test.
NOISE_SCALE = float(os.getenv("ALI_VITS_NOISE_SCALE", "0.18"))
LENGTH_SCALE = float(os.getenv("ALI_VITS_LENGTH_SCALE", "0.98"))
NOISE_W = float(os.getenv("ALI_VITS_NOISE_W", "0.65"))
GAP_SECONDS = float(os.getenv("ALI_VITS_GAP_SECONDS", "1.25"))

CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "ـ": "",
})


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

    frontend_name = cfg.get("text_frontend", "phonemes")
    from persian_tts.text import get_frontend
    _, encode = get_frontend(frontend_name)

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
    scales = np.asarray([NOISE_SCALE, LENGTH_SCALE, NOISE_W], dtype=np.float32)
    silence = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.float32)
    token_ids = encode(text)
    if not token_ids:
        raise RuntimeError("Phoneme frontend returned no IDs.")

    print(f"Model SHA256: {hashlib.sha256(MODEL.read_bytes()).hexdigest()}")
    print(f"Sample rate: {sample_rate} Hz | frontend: {frontend_name}")
    print(f"Settings: noise_scale={NOISE_SCALE}, length_scale={LENGTH_SCALE}, noise_w={NOISE_W}")
    print(f"Same test line used for every candidate: {text}")

    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    ids = np.asarray([token_ids], dtype=np.int64)
    parts = []
    total_audio_samples = 0

    for index, (name, speaker_id) in enumerate(CANDIDATES):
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
            raise RuntimeError(f"Invalid audio generated for speaker {name}.")
        audio = audio.astype(np.float32, copy=False)
        parts.append(audio)
        total_audio_samples += audio.size
        print(f"Candidate {index + 1}: speaker {speaker_id} ({name}), {audio.size / sample_rate:.2f}s")
        if index < len(CANDIDATES) - 1:
            parts.append(silence)
            total_audio_samples += silence.size

    duration = total_audio_samples / sample_rate
    combined = np.concatenate(parts)

    with tempfile.TemporaryDirectory(prefix="ali-vits-voice-lab-") as temp_dir:
        wav_path = Path(temp_dir) / "temporary.wav"
        sf.write(wav_path, combined, sample_rate, subtype="PCM_16")
        attribution = (
            "Persian VITS TTS by Ali Fathi (CC BY 4.0); "
            "four male-labelled speaker candidates in order: "
            "3 psd_M04, 4 psd_M12, 5 psd_M27, 6 psd_M40; "
            f"noise_scale={NOISE_SCALE}; length_scale={LENGTH_SCALE}; noise_w={NOISE_W}"
        )
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "160k",
            "-metadata", "artist=Ali Fathi",
            "-metadata", f"comment={attribution}",
            str(OUTPUT),
        ], check=True)

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("Final candidate MP3 was not created.")
    print(f"Final MP3 duration: {duration:.2f}s")
    print(f"Final MP3 size: {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
