#!/usr/bin/env python3
"""Read-only inventory and duration measurement for Persian Speech Dataset M40."""
from __future__ import annotations

import io
import json
import time
import wave
from collections import Counter

import requests

DATASET = "SeyedAli/Persian-Speech-Dataset"
BASE = "https://datasets-server.huggingface.co/rows"
SPEAKER = "M40"
PAGE_SIZE = 100
SESSION = requests.Session()


def fetch_split(split: str) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while True:
        response = SESSION.get(
            BASE,
            params={"dataset": DATASET, "config": "default", "split": split,
                    "offset": offset, "length": PAGE_SIZE},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        batch = [item["row"] for item in payload.get("rows", [])]
        rows.extend(batch)
        offset += len(batch)
        if not batch or offset >= payload.get("num_rows_total", len(rows)):
            break
        time.sleep(0.15)
    return rows


def audio_sources(value):
    """Yield source URLs from the viewer's nested audio payload."""
    if isinstance(value, dict):
        src = value.get("src")
        if isinstance(src, str) and src.startswith(("https://", "http://")):
            yield src
        for key, child in value.items():
            if key != "src":
                yield from audio_sources(child)
    elif isinstance(value, list):
        for child in value:
            yield from audio_sources(child)


def measure_wav(url: str) -> tuple[float | None, str | None]:
    try:
        response = SESSION.get(url, timeout=45)
        response.raise_for_status()
        with wave.open(io.BytesIO(response.content), "rb") as wav:
            frames, rate = wav.getnframes(), wav.getframerate()
            if rate <= 0:
                return None, "invalid_sample_rate"
            return frames / float(rate), None
    except Exception as exc:
        return None, type(exc).__name__


def safe_audio_shape(value):
    if isinstance(value, list):
        return {"type": "list", "length": len(value),
                "first": safe_audio_shape(value[0]) if value else None}
    if isinstance(value, dict):
        return {str(k): ("<redacted-url>" if k == "src" else safe_audio_shape(v))
                for k, v in value.items()}
    if isinstance(value, str):
        return {"type": "str", "length": len(value)}
    return value if value is None or isinstance(value, (int, float, bool)) else type(value).__name__


def main() -> None:
    report = {"dataset": DATASET, "speaker_id": SPEAKER,
              "source": "Hugging Face dataset viewer rows API; WAV durations measured from audio bytes",
              "splits": {}}
    all_matches: list[dict] = []
    duration_cache: dict[str, tuple[float | None, str | None]] = {}

    for split in ("train", "test"):
        source_rows = fetch_split(split)
        matches = [r for r in source_rows if str(r.get("speaker_id", "")).upper() == SPEAKER]
        seconds, failures, measured = 0.0, Counter(), 0
        for row in matches:
            urls = list(audio_sources(row.get("audio")))
            row_seconds = 0.0
            row_ok = False
            for url in urls:
                if url not in duration_cache:
                    duration_cache[url] = measure_wav(url)
                duration, error = duration_cache[url]
                if duration is not None:
                    row_seconds += duration
                    row_ok = True
                elif error:
                    failures[error] += 1
            if row_ok:
                seconds += row_seconds
                measured += 1
        report["splits"][split] = {
            "rows_scanned": len(source_rows), "speaker_rows": len(matches),
            "measured_rows": measured, "duration_seconds": round(seconds, 3),
            "duration_minutes": round(seconds / 60, 3),
            "download_or_decode_failures": dict(failures),
            "gender_labels": dict(Counter(str(r.get("gender", "unknown")) for r in matches)),
            "emotion_labels": dict(Counter(str(r.get("emotion", "unknown")) for r in matches)),
        }
        all_matches.extend(matches)
        time.sleep(0.2)

    total_seconds = sum(v[0] or 0.0 for v in duration_cache.values())
    successful_urls = sum(1 for v in duration_cache.values() if v[0] is not None)
    failed_urls = Counter(v[1] for v in duration_cache.values() if v[1])
    report["total"] = {
        "speaker_rows": len(all_matches), "unique_audio_files": len(duration_cache),
        "measured_audio_files": successful_urls,
        "duration_seconds": round(total_seconds, 3),
        "duration_minutes": round(total_seconds / 60, 3),
        "duration_hours": round(total_seconds / 3600, 4),
        "download_or_decode_failures": dict(failed_urls),
        "gender_labels": dict(Counter(str(r.get("gender", "unknown")) for r in all_matches)),
        "emotion_labels": dict(Counter(str(r.get("emotion", "unknown")) for r in all_matches)),
    }
    report["sample_structure"] = {
        "row_keys": sorted(all_matches[0].keys()) if all_matches else [],
        "audio_payload_shape": safe_audio_shape(all_matches[0].get("audio")) if all_matches else None,
    }
    report["duration_note"] = (
        "Durations measured from downloaded WAV headers."
        if successful_urls else
        "No WAV durations could be measured; see failure categories."
    )
    report["assessment"] = (
        "Review duration and clip quality before choosing any speaker-preserving training experiment."
        if successful_urls else
        "Audio retrieval/decoding needs repair before estimating speaker-specific training data."
    )
    with open("m40-speaker-data-audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
