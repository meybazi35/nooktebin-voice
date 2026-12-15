#!/usr/bin/env python3
"""Persian narration TTS with reversible Edge TTS / ElevenLabs v4 providers.

Free Edge baseline render: natural default rate; retain pronunciation marks.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

from pronunciation import apply_pronunciation_dictionary, load_pronunciation_dictionary

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "narration.txt"
CLEANED = ROOT / "narration.cleaned.txt"
OUTPUT = ROOT / "narration.mp3"
PRONUNCIATION_FILE = ROOT / "pronunciation_dictionary.json"
PROVIDER = os.getenv("TTS_PROVIDER", "edge").strip().lower()
REMOVE_DIACRITICS = os.getenv("TTS_REMOVE_DIACRITICS", "false").lower() in {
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
    """Apply safe orthographic cleanup without rewriting the narration."""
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


async def render_edge(text: str) -> None:
    import edge_tts

    voice = os.getenv("TTS_VOICE", "fa-IR-FaridNeural")
    rate = os.getenv("TTS_RATE", "+0%")
    await edge_tts.Communicate(text=text, voice=voice, rate=rate).save(str(OUTPUT))
    print(f"Provider: Edge TTS | Voice: {voice} | Rate: {rate}")


def render_elevenlabs(text: str) -> None:
    """Use Eleven v4 through the official Text-to-Dialogue endpoint."""
    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
    if not api_key:
        raise RuntimeError(
            "ELEVENLABS_API_KEY is missing. Add it under GitHub Settings > "
            "Secrets and variables > Actions > New repository secret."
        )
    if not voice_id:
        raise RuntimeError(
            "ELEVENLABS_VOICE_ID is missing. Enter a voice ID in the workflow "
            "dispatch form."
        )

    if len(text) > 2000:
        raise ValueError(
            f"Eleven v4 dialogue request is {len(text)} characters; "
            "split the narration into shorter passages before retrying."
        )

    payload = {
        "inputs": [{"text": text, "voice_id": voice_id}],
        "model_id": "eleven_v4",
        "language_code": "fa",
        "apply_text_normalization": "on",
        "seed": int(os.getenv("ELEVENLABS_SEED", "42")),
    }
    request = urllib.request.Request(
        "https://api.elevenlabs.io/v1/text-to-dialogue?output_format=mp3_44100_128",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            audio = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
        raise RuntimeError(
            f"ElevenLabs API returned HTTP {exc.code}: {detail}"
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach ElevenLabs API: {exc.reason}") from None

    if not audio.startswith(b"ID3") and not audio.startswith(b"\xff\xfb"):
        raise RuntimeError("ElevenLabs response was not recognized as an MP3 file.")
    OUTPUT.write_bytes(audio)
    print("Provider: ElevenLabs | Model: eleven_v4 | Language: Persian (fa)")


async def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing source file: {SOURCE}")

    original = SOURCE.read_text(encoding="utf-8-sig")
    normalized = normalize_persian(original)
    if not normalized:
        raise ValueError("Narration is empty after text normalization.")

    dictionary = load_pronunciation_dictionary(PRONUNCIATION_FILE)
    cleaned = apply_pronunciation_dictionary(normalized, dictionary)
    if not cleaned.strip():
        raise ValueError("Narration is empty after pronunciation processing.")

    # Keep pronunciation marks added by the dictionary in the final TTS text.
    CLEANED.write_text(cleaned + "\n", encoding="utf-8")
    print(f"Pronunciation rules applied: {len(dictionary.get('phrases', [])) + len(dictionary.get('words', []))}")

    if PROVIDER == "edge":
        await render_edge(cleaned)
    elif PROVIDER == "elevenlabs":
        render_elevenlabs(cleaned)
    else:
        raise ValueError("TTS_PROVIDER must be either 'edge' or 'elevenlabs'.")

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("TTS did not produce a valid MP3 file.")

    (ROOT / "narration.provider.txt").write_text(
        f"provider={PROVIDER}\ncharacters={len(cleaned)}\n",
        encoding="utf-8",
    )
    print(f"Cleaned characters: {len(cleaned)}")
    print(f"MP3 size: {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    asyncio.run(main())
