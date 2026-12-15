#!/usr/bin/env python3
"""Create a roughly 20-second two-speaker Ali Fathi VITS dialogue test."""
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
OUTPUT = ROOT / "ali-vits-two-character-20s.mp3"

# A short two-person exchange based on the user's Persian narration topic.
DIALOGUE = [
    ("gptinformal — female-sounding candidate", 1,
     "خرج‌های ریزِ امروزت کجا می‌رن؟ تا حالا فکر کردی همین هزینه‌های کوچیک، وقتی هر روز تکرار می‌شن، چقدر از پولت رو کم می‌کنن؟ می‌دونی چطور می‌تونن به‌جای هدر رفتن، کم‌کم تبدیل به سرمایه بشن؟"),
    ("psd_M04 — male-labelled candidate", 3,
     "اول از همه، فقط برای هفت روز، تمام هزینه‌های کوچیکت رو با دقت یادداشت کن. بعد از یک هفته، فهرستت رو بررسی کن و دو خرج غیرضروری رو کنار بذار. همین قدم ساده می‌تونه شروع یک عادت مالی بهتر باشه."),
]

NOISE_SCALE = float(os.getenv("ALI_VITS_NOISE_SCALE", "0.0"))
LENGTH_SCALE = float(os.getenv("ALI_VITS_LENGTH_SCALE", "1.0"))
NOISE_W = float(os.getenv("ALI_VITS_NOISE_W", "0.8"))
GAP_SECONDS = float(os.getenv("ALI_VITS_GAP_SECONDS", "0.35"))

CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "ـ": "",
})


def normalize_persian(text: str) -> str:
    """Safe orthographic cleanup; retain vowel marks and half-spaces."""
    text = unicodedata.normalize("NFC", text).translate(CHAR_MAP)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.strip() for line in text.splitlines())
    text = " ".join(text.split())
    return text.strip()


def prepare_dialogue():
    from pronunciation import (
        apply_pronunciation_dictionary,
        load_pronunciation_dictionary,
    )

    dictionary = load_pronunciation_dictionary(DICTIONARY)
    prepared = []
    for name, speaker_id, raw_text in DIALOGUE:
        normalized = normalize_persian(raw_text)
        cleaned = apply_pronunciation_dictionary(normalized, dictionary)
        if not cleaned:
            raise ValueError(f"Empty dialogue segment for {name}")
        prepared.append((name, speaker_id, cleaned))
    (ROOT / "ali-vits-test.cleaned.txt").write_text(
        "\n".join(f"{name}: {text}" for name, _, text in prepared) + "\n",
        encoding="utf-8",
    )
    print(
        "Pronunciation rules applied: "
        f"{len(dictionary.get('phrases', [])) + len(dictionary.get('words', []))}"
    )
    return prepared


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

    dialogue = prepare_dialogue()
    configured_ids = {int(value) for value in speaker_map.values()}
    if any(sid not in configured_ids for _, sid, _ in dialogue):
        raise RuntimeError("A selected speaker ID is absent from the model config.")

    sample_rate = int(cfg["audio"]["sample_rate"])
    scales = np.asarray([NOISE_SCALE, LENGTH_SCALE, NOISE_W], dtype=np.float32)
    silence = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.float32)
    clips = []

    print(f"Model SHA256: {hashlib.sha256(MODEL.read_bytes()).hexdigest()}")
    print(f"Sample rate: {sample_rate} Hz | frontend: {frontend_name}")
    print(
        f"VITS settings: noise_scale={NOISE_SCALE}, "
        f"length_scale={LENGTH_SCALE}, noise_w={NOISE_W}"
    )

    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    for name, speaker_id, text in dialogue:
        token_ids = encode(text)
        if not token_ids:
            raise RuntimeError(f"Phoneme frontend returned no IDs for {name}.")
        ids = np.asarray([token_ids], dtype=np.int64)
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
        clips.append(audio.astype(np.float32, copy=False))
        print(f"Speaker {speaker_id} ({name}): {audio.size / sample_rate:.2f}s")

    parts = []
    for index, clip in enumerate(clips):
        parts.append(clip)
        if index < len(clips) - 1:
            parts.append(silence)
    combined = np.concatenate(parts)
    duration = combined.size / sample_rate

    with tempfile.TemporaryDirectory(prefix="ali-vits-dialogue-") as temp_dir:
        wav_path = Path(temp_dir) / "temporary.wav"
        sf.write(wav_path, combined, sample_rate, subtype="PCM_16")
        speaker_order = ", ".join(f"{sid}:{name}" for name, sid, _ in dialogue)
        attribution = (
            "Persian VITS TTS by Ali Fathi (CC BY 4.0); "
            f"two-speaker dialogue; {speaker_order}; length_scale={LENGTH_SCALE}"
        )
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "160k",
            "-metadata", "artist=Ali Fathi",
            "-metadata", f"comment={attribution}",
            str(OUTPUT),
        ], check=True)

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("Final two-speaker MP3 was not created.")
    print(f"Final MP3 duration: {duration:.2f}s")
    if not 16.0 <= duration <= 24.0:
        raise RuntimeError(f"Expected approximately 20 seconds, got {duration:.2f}s.")
    print(f"Final MP3 size: {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
