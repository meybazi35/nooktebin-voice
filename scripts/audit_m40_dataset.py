#!/usr/bin/env python3
"""Measure the public Persian Speech Dataset material for speaker M40.

Uses the Hugging Face dataset viewer rows API; it does not download audio or
identify the speaker. It reports row counts, summed clip duration, gender and
emotion labels for the exact M40 speaker_id across train and test splits.
"""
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
        params = {
            "dataset": DATASET,
            "config": "default",
            "split": split,
            "offset": offset,
            "length": PAGE_SIZE,
        }
        response = requests.get(BASE, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        batch = [item["row"] for item in payload.get("rows", [])]
        rows.extend(batch)
        total = payload.get("num_rows_total", len(rows))
        offset += len(batch)
        if not batch or offset >= total:
            break
        time.sleep(0.15)
    return rows


def collect_durations(value) -> list[float]:
    """Find duration values in nested HF audio feature payloads."""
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


def main() -> None:
    report = {
        "dataset": DATASET,
        "speaker_id": SPEAKER,
        "source": "Hugging Face dataset viewer rows API",
        "splits": {},
    }
    all_matches: list[dict] = []
    for split in ("train", "test"):
        source_rows = fetch_split(split)
        matches = [r for r in source_rows if str(r.get("speaker_id", "")).upper() == SPEAKER]
        durations = []
        for row in matches:
            # Some dataset-viewer configurations expose audio as a list of
            # clips rather than a single object. Walk either representation.
            row_durations = collect_durations(row.get("audio"))
            if not row_durations:
                row_durations = collect_durations(row)
            if row_durations:
                # A row may contain multiple clips; count all reported clips.
                durations.extend(row_durations)
        report["splits"][split] = {
            "rows_scanned": len(source_rows),
            "speaker_rows": len(matches),
            "duration_seconds": round(sum(durations), 3),
            "duration_minutes": round(sum(durations) / 60, 3),
            "gender_labels": dict(Counter(str(r.get("gender", "unknown")) for r in matches)),
            "emotion_labels": dict(Counter(str(r.get("emotion", "unknown")) for r in matches)),
            "rows_with_duration": len(durations),
        }
        all_matches.extend(matches)

    total_seconds = sum(
        sum(collect_durations(r.get("audio")) or collect_durations(r))
        for r in all_matches
    )
    report["total"] = {
        "speaker_rows": len(all_matches),
        "duration_seconds": round(total_seconds, 3),
        "duration_minutes": round(total_seconds / 60, 3),
        "duration_hours": round(total_seconds / 3600, 4),
        "gender_labels": dict(Counter(str(r.get("gender", "unknown")) for r in all_matches)),
        "emotion_labels": dict(Counter(str(r.get("emotion", "unknown")) for r in all_matches)),
    }
    duration_rows = sum(report["splits"][s]["rows_with_duration"] for s in report["splits"])
    report["duration_note"] = (
        "Per-clip duration metadata was exposed by the dataset viewer."
        if duration_rows else
        "Per-clip duration metadata was not exposed by the dataset viewer. Speaker row counts are reported, but audio duration remains unverified."
    )
    report["sample_structure"] = {
        "row_keys": sorted(all_matches[0].keys()) if all_matches else [],
        "audio_value_type": type(all_matches[0].get("audio")).__name__ if all_matches else None,
        "audio_list_length": len(all_matches[0].get("audio")) if all_matches and isinstance(all_matches[0].get("audio"), list) else None,
    }
    report["assessment"] = (
        "Duration unavailable: do not infer that M40 has under two hours. Use row counts as a preliminary indicator and measure actual audio duration before deciding on training."
        if duration_rows == 0 else
        "M40 has under 2 hours: insufficient for reproducing the published x-VITS "
        "training recipe as-is; proceed only with a small, reversible prosody "
        "conditioning experiment initialized from the Ali VITS checkpoint."
        if total_seconds < 7200 else
        "M40 has at least 2 hours: a carefully controlled x-VITS-style adaptation "
        "may be evaluated, subject to phoneme/config compatibility and data quality."
    )
    with open("m40-speaker-data-audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
