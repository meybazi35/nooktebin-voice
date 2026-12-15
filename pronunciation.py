"""Editable Persian pronunciation rules for TTS preprocessing."""
from __future__ import annotations

import json
import re
from pathlib import Path

# Treat Persian letters, digits, underscore and half-space as word characters.
_BOUNDARY_CHARS = r"\w\u200c"


def load_pronunciation_dictionary(path: str | Path) -> dict:
    """Load and validate the user-editable JSON pronunciation dictionary."""
    path = Path(path)
    if not path.is_file():
        return {"phrases": [], "words": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Pronunciation dictionary must be a JSON object.")

    normalized = {}
    for category in ("phrases", "words"):
        entries = data.get(category, [])
        if not isinstance(entries, list):
            raise ValueError(f"'{category}' must be a list.")
        checked = []
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"{category}[{index}] must be an object.")
            source = entry.get("from")
            target = entry.get("to")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"{category}[{index}].from must be non-empty text.")
            if not isinstance(target, str) or not target.strip():
                raise ValueError(f"{category}[{index}].to must be non-empty text.")
            if entry.get("enabled", True):
                checked.append({"from": source.strip(), "to": target.strip()})
        normalized[category] = checked
    return normalized


def _replace_rule(text: str, source: str, target: str) -> str:
    # Permit normal spaces or Persian half-spaces between phrase components.
    parts = re.split(r"[\s\u200c]+", source.strip())
    body = r"(?:[\s\u200c]+)".join(re.escape(part) for part in parts)
    pattern = re.compile(
        rf"(?<![{_BOUNDARY_CHARS}]){body}(?![{_BOUNDARY_CHARS}])"
    )
    return pattern.sub(lambda _match: target, text, count=0)


def apply_pronunciation_dictionary(text: str, dictionary: dict) -> str:
    """Apply enabled longer multi-word phrases first, then single-word rules."""
    result = text
    phrases = sorted(
        (rule for rule in dictionary.get("phrases", []) if rule.get("enabled", True)),
        key=lambda rule: len(rule["from"]),
        reverse=True,
    )
    words = (rule for rule in dictionary.get("words", []) if rule.get("enabled", True))
    for rule in phrases:
        result = _replace_rule(result, rule["from"], rule["to"])
    for rule in words:
        result = _replace_rule(result, rule["from"], rule["to"])
    return result
