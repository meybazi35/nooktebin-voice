#!/usr/bin/env python3
"""Untouched backup of tts.py from main before M40 experiments.

Restore by replacing tts.py with this file if experimental changes fail.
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
# A modest speed increase: faster, while keeping Persian consonants intelligible.
RATE = os.getenv("TTS_RATE", "+20%")
REMOVE_DIACRITICS = os.getenv("TTS_REMOVE_DIACRITICS", "true").lower() in {
    "1", "true", "yes", "on"
}

CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "ـ": "",
})
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
MULTIPLE_PUNCTUATION = re.compile(r"([،؛.!؟])(?:\s*[,،؛.!؟])+")
SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([،؛.!؟])")
MULTIPLE_SPACES = re.compile(r"[ \t]+")


def normalize_persian(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(CHAR_MAP)
    if REMOVE_DIACRITICS:
        text = DIACRITICS.sub("", text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = MULTIPLE_PUNCTUATION.sub(r"\1", text)
    text = SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    text = MULTIPLE_SPACES.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing source file: {SOURCE}")

    original = SOURCE.read_text(encoding="utf-8-sig")
    cleaned = normalize_persian(original)
    if not cleaned:
        raise ValueError("Narration is empty after text normalization.")

    CLEANED.write_text(cleaned + "\n", encoding="utf-8")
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
