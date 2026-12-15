#!/usr/bin/env python3
"""Normalize Persian narration and render it with Microsoft Edge TTS.

The source narration.txt is never modified. The normalized text is written to
narration.cleaned.txt for inspection, and the audio is written to narration.mp3.
"""
from __future__ import annotations

import asyncio
import os
import re
import unicodedata
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "narration.txt"
CLEANED = ROOT / "narration.cleaned.txt"
OUTPUT = ROOT / "narration.mp3"

VOICE = os.getenv("TTS_VOICE", "fa-IR-FaridNeural")
RATE = os.getenv("TTS_RATE", "-3%")
REMOVE_DIACRITICS = os.getenv("TTS_REMOVE_DIACRITICS", "true").lower() in {
    "1", "true", "yes", "on"
}

# Persian and Arabic variants that should be made consistent for Persian TTS.
CHAR_MAP = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ۀ": "ه",
    "ة": "ه",
    "ـ": "",
})

DIACRITICS = re.compile("[\\u064B-\\u065F\\u0670\\u06D6-\\u06ED]")
MULTIPLE_PUNCTUATION = re.compile(r"([،؛.!؟])(?:\\s*[,،؛.!؟])+")
SPACE_BEFORE_PUNCTUATION = re.compile(r"\\s+([،؛.!؟])")
MULTIPLE_SPACES = re.compile(r"[ \\t]+")


def normalize_persian(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(CHAR_MAP)

    # Strip decorative/over-applied vowel marks by default. Set
    # TTS_REMOVE_DIACRITICS=false if explicit marks are needed for a word.
    if REMOVE_DIACRITICS:
        text = DIACRITICS.sub("", text)

    text = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    text = re.sub(r"[ \\t]*\\n[ \\t]*", "\\n", text)
    text = MULTIPLE_PUNCTUATION.sub(r"\\1", text)
    text = SPACE_BEFORE_PUNCTUATION.sub(r"\\1", text)
    text = MULTIPLE_SPACES.sub(" ", text)
    text = re.sub(r"\\n{3,}", "\\n\\n", text)
    return text.strip()


async def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing source file: {SOURCE}")

    original = SOURCE.read_text(encoding="utf-8-sig")
    cleaned = normalize_persian(original)
    if not cleaned:
        raise ValueError("Narration is empty after text normalization.")

    CLEANED.write_text(cleaned + "\\n", encoding="utf-8")
    await edge_tts.Communicate(
        text=cleaned,
        voice=VOICE,
        rate=RATE,
    ).save(str(OUTPUT))

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("TTS did not produce a valid MP3 file.")

    print(f"Voice: {VOICE}")
    print(f"Rate: {RATE}")
    print(f"Diacritics removed: {REMOVE_DIACRITICS}")
    print(f"Cleaned characters: {len(cleaned)}")
    print(f"MP3 size: {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    asyncio.run(main())
