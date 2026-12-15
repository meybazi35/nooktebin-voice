#!/usr/bin/env python3
"""Create a roughly 20-second two-speaker Ali Fathi VITS voice test."""
from __future__ import annotations

import hashlib
import json
import os
import re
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
SOURCE = ROOT / "narration.txt"
DICTIONARY = ROOT / "pronunciation_dictionary.json"
OUTPUT = ROOT / "ali-vits-two-character-20s.mp3"

# Edge TTS's neutral rate is +0%. VITS has no equivalent rate control;
# LENGTH_SCALE > 1 makes its speech slower. Keep this explicit and overridable.
NOISE_SCALE = float(os.getenv("ALI_VITS_NOISE_SCALE", "0.0"))
LENGTH_SCALE = float(os.getenv("ALI_VITS_LENGTH_SCALE", "1.12"))
NOISE_W = float(os.getenv("ALI_VITS_NOISE_W", "0.8"))
GAP_SECONDS = float(os.getenv("ALI_VITS_GAP_SECONDS", "1.0"))

CHAR_MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "ـ": ""})
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
MULTIPLE_PUNCTUATION = re.compile(r"([،؛.!؟])(?:\\s*[,،؛.!؟])+")
SPACE_BEFORE_PUNCTUATION = re.compile(r"\\s+([،؛.!؟])")
MULTIPLE_SPACES = re.compile(r"[ \\t]+")


def normalize_persian(text: str) -> str:
    """Match narration preprocessing while preserving pronunciation marks."""
    text = unicodedata.normalize("NFC", text).translate(CHAR_MAP)
    text = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    text = re.sub(r"[ \\t]*\\n[ \\t]*", "\\n", text)
    text = MULTIPLE_PUNCTUATION.sub(r"\\1", text)
    text = SPACE_BEFORE_PUNCTUATION.sub(r"\\1", text)
    text = MULTIPLE_SPACES.sub(" ", text)
    text = re.sub(r"\\n{3,}", "\\n\\n", text)
    return text.strip()


def prepare_text() -> str:
    from pronunciation import apply_pronunciation_dictionary, load_pronunciation_dictionary

    normalized = normalize_persian(TEST_TEXT)
    dictionary = load_pronunciation_dictionary(DICTIONARY)
    cleaned = apply_pronunciation_dictionary(normalized, dictionary)
    if not cleaned.strip():
        raise ValueError('Test narration is empty after pronunciation processing.')
    (ROOT / 'ali-vits-test.cleaned.txt').write_text(cleaned + '\n', encoding='utf-8')
    print(f'Pronunciation rules applied: {len(dictionary.get("phrases", [])) + len(dictionary.get("words", []))}')
    print(f'Test text characters: {len(cleaned)}')
    return cleaned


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

    text = prepare_text()
    token_ids = encode(text)
    if not token_ids:
        raise RuntimeError("Persian phoneme frontend returned no token IDs.")

    ids = np.asarray([token_ids], dtype=np.int64)
    sample_rate = int(cfg["audio"]["sample_rate"])
    speakers = [("gptinformal — female-sounding candidate", 1), ("psd_M04 — male-labelled candidate", 3)]
    configured_ids = {int(value) for value in speaker_map.values()}
    if any(sid not in configured_ids for _, sid in speakers):
        raise RuntimeError("Selected speaker IDs are not present in the model config.")
    scales = np.asarray([NOISE_SCALE, LENGTH_SCALE, NOISE_W], dtype=np.float32)
    silence = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.float32)
    clips: list[np.ndarray] = []

    print(f"Model SHA256: {hashlib.sha256(MODEL.read_bytes()).hexdigest()}")
    print(f"Sample rate: {sample_rate} Hz | frontend: {frontend_name}")
    print(f"VITS settings: noise_scale={NOISE_SCALE}, length_scale={LENGTH_SCALE}, noise_w={NOISE_W}")
    print("Both selected voices receive the same normalized and dictionary-corrected test passage.")

    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    for name, speaker_id in speakers:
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
            raise RuntimeError(f"Unexpected audio tensor shape for speaker {name}: {audio.shape}")
        if audio.size < sample_rate // 2 or not np.isfinite(audio).all():
            raise RuntimeError(f"Invalid audio generated for speaker {name}.")
        clips.append(audio.astype(np.float32, copy=False))
        print(f"Speaker {speaker_id} ({name}): {audio.size / sample_rate:.2f}s")

    parts: list[np.ndarray] = []
    for index, clip in enumerate(clips):
        parts.append(clip)
        if index < len(clips) - 1:
            parts.append(silence)
    combined = np.concatenate(parts)
    duration = combined.size / sample_rate

    with tempfile.TemporaryDirectory(prefix="ali-vits-narration-") as temp_dir:
        wav_path = Path(temp_dir) / "combined.wav"
        sf.write(wav_path, combined, sample_rate, subtype="PCM_16")
        speaker_order = ", ".join(f"{sid}:{name}" for name, sid in speakers)
        attribution = (
            "Persian VITS TTS by Ali Fathi (CC BY 4.0); "
            "same short test text and pronunciation dictionary applied to two selected speakers. "
            f"Speaker order: {speaker_order}; length_scale={LENGTH_SCALE}"
        )
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "160k",
            "-metadata", "artist=Ali Fathi",
            "-metadata", f"comment={attribution}",
            str(OUTPUT),
        ], check=True)

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("Seven-speaker narration MP3 was not created.")
    print(f"Final MP3 duration: {duration:.2f}s")
    if not 17.0 <= duration <= 23.0:
        raise RuntimeError(f"Expected approximately 20 seconds, got {duration:.2f}s.")
    print(f"Final MP3 size: {OUTPUT.stat().st_size} bytes")
    print(f"Speaker sequence: {speaker_order}")


if __name__ == "__main__":
    main()

# Two-character 20-second test configuration is maintained on this isolated branch.
