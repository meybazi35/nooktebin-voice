#!/usr/bin/env python3
"""Persian narration TTS with reversible Edge TTS / ElevenLabs providers."""
from __future__ import annotations

import asyncio
import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "narration.txt"
CLEANED = ROOT / "narration.cleaned.txt"
OUTPUT = ROOT / "narration.mp3"
PROVIDER = os.getenv("TTS_PROVIDER", "edge").strip().lower()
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
    rate = os.getenv("TTS_RATE", "+20%")
    await edge_tts.Communicate(text=text, voice=voice, rate=rate).save(str(OUTPUT))
    print(f"Provider: Edge TTS | Voice: {voice} | Rate: {rate}")


def render_elevenlabs(text: str) -> None:
    """Use the official ElevenLabs HTTP API; API key is read only from env."""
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

    model_id = os.getenv("ELEVENLABS_MODEL_ID", "eleven_v4").strip()
    if model_id != "eleven_v4":
        raise ValueError("This Persian workflow currently supports eleven_v4 only.")

    stability = float(os.getenv("ELEVENLABS_STABILITY", "0.55"))
    similarity = float(os.getenv("ELEVENLABS_SIMILARITY", "0.80"))
    if not 0 <= stability <= 1 or not 0 <= similarity <= 1:
        raise ValueError("ElevenLabs stability and similarity must be between 0 and 1.")

    url = (
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        "?output_format=mp3_44100_128"
    )
    payload = {
        "text": text,
        "model_id": model_id,
        "language_code": "fa",
        "voice_settings": {
            "stability": stability,
            "similarity_boost": similarity,
        },
        "apply_text_normalization": "on",
        "seed": int(os.getenv("ELEVENLABS_SEED", "42")),
    }
    request = urllib.request.Request(
        url,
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
        # Never print request headers or the API key.
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
        raise RuntimeError(
            f"ElevenLabs API returned HTTP {exc.code}: {detail}"
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach ElevenLabs API: {exc.reason}") from None

    if not audio.startswith(b"ID3") and not audio.startswith(b"\xff\xfb"):
        raise RuntimeError("ElevenLabs response was not recognized as an MP3 file.")
    OUTPUT.write_bytes(audio)
    print(
        f"Provider: ElevenLabs | Model: {model_id} | "
        f"Stability: {stability} | Similarity: {similarity} | "
        f"Seed: {payload['seed']}"
    )


async def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing source file: {SOURCE}")

    original = SOURCE.read_text(encoding="utf-8-sig")
    cleaned = normalize_persian(original)
    if not cleaned:
        raise ValueError("Narration is empty after text normalization.")

    CLEANED.write_text(cleaned + "\n", encoding="utf-8")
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
