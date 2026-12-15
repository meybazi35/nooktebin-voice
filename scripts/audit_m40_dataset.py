#!/usr/bin/env python3
"""Read-only inventory of Persian Speech Dataset samples for speaker M40."""
from __future__ import annotations

import json
import time
from collections import Counter

import requests

DATASET = "SeyedAli/Persian-Speech-Dataset"
BASE = "https://datasets-server.huggingface.co/rows"
SPEAKER = "M40"
PAGE_SIZE = 100


def fetch_split(split: str) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while True:
        response = requests.get(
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


def collect_durations(value) -> list[float]:
    found: list[float] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"duration", "duration_seconds", "length_seconds"} and isinstance(item, (int, float)):
                found.append(float(item))
            elif isinstance(item, (dict, list)):
                found.extend(collect_durations(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(collect_durations(item))
    return found


def describe(value, depth=0):
    """Expose payload shape and URL-like strings, never audio bytes/base64."""
    if depth > 4:
        return type(value).__name__
    if isinstance(value, dict):
        return {str(k): describe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return {"type": "list", "length": len(value),
                "first": describe(value[0], depth + 1) if value else None}
    if isinstance(value, str):
        if value.startswith(("http://", "https://", "s3://")):
            return value[:500]
        return {"type": "str", "length": len(value)}
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return type(value).__name__


def main() -> None:
    report = {"dataset": DATASET, "speaker_id": SPEAKER,
              "source": "Hugging Face dataset viewer rows API", "splits": {}}
    all_matches: list[dict] = []
    for split in ("train", "test"):
        source_rows = fetch_split(split)
        matches = [r for r in source_rows if str(r.get("speaker_id", "")).upper() == SPEAKER]
        durations = [d for row in matches
                     for d in (collect_durations(row.get("audio")) or collect_durations(row))]
        report["splits"][split] = {
            "rows_scanned": len(source_rows), "speaker_rows": len(matches),
            "duration_seconds": round(sum(durations), 3),
            "duration_minutes": round(sum(durations) / 60, 3),
            "gender_labels": dict(Counter(str(r.get("gender", "unknown")) for r in matches)),
            "emotion_labels": dict(Counter(str(r.get("emotion", "unknown")) for r in matches)),
            "rows_with_duration": len(durations),
        }
        all_matches.extend(matches)

    total_durations = [d for row in all_matches
                       for d in (collect_durations(row.get("audio")) or collect_durations(row))]
    total_seconds = sum(total_durations)
    report["total"] = {
        "speaker_rows": len(all_matches), "duration_seconds": round(total_seconds, 3),
        "duration_minutes": round(total_seconds / 60, 3),
        "duration_hours": round(total_seconds / 3600, 4),
        "gender_labels": dict(Counter(str(r.get("gender", "unknown")) for r in all_matches)),
        "emotion_labels": dict(Counter(str(r.get("emotion", "unknown")) for r in all_matches)),
    }
    report["sample_structure"] = {
        "row_keys": sorted(all_matches[0].keys()) if all_matches else [],
        "audio_payload": describe(all_matches[0].get("audio")) if all_matches else None,
    }
    report["duration_note"] = (
        "Duration metadata found in dataset rows."
        if total_durations else
        "Duration metadata absent. Audio payload structure is included to determine whether clips can be measured from their source URLs."
    )
    report["assessment"] = (
        "Measure actual audio duration from the exposed audio payload before deciding on training."
        if not total_durations else
        "Use measured M40 duration and data quality to decide whether a small speaker-preserving adaptation is viable."
    )
    with open("m40-speaker-data-audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
