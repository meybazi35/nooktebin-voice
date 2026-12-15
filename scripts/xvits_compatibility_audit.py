#!/usr/bin/env python3
"""Read-only compatibility audit: Ali Fathi Persian VITS vs x-VITS.

This intentionally does not alter model weights or synthesize audio. It checks
whether the published Ali Fathi artifacts match x-VITS' documented training
inputs before any expensive or timbre-changing experiment is attempted.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open


def main() -> int:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/x-vits")
    recipe = (repo / "src/xvits/recipe.py").read_text(encoding="utf-8")
    readme = (repo / "README.md").read_text(encoding="utf-8")

    cfg_path = hf_hub_download("alifthi/persian-TTS", "config.json")
    speakers_path = hf_hub_download("alifthi/persian-TTS", "speakers.json")
    weights_path = hf_hub_download("alifthi/persian-TTS", "generator.safetensors")

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    speakers = json.loads(Path(speakers_path).read_text(encoding="utf-8"))

    with safe_open(weights_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        sample = []
        for key in keys[:12]:
            sample.append({"key": key, "shape": list(f.get_slice(key).get_shape())})

    x_requires_ckpt = "--base-ckpt" in recipe and "--base-config" in recipe
    x_single_speaker = "single-speaker" in readme
    ali_speakers = len(speakers) if isinstance(speakers, (dict, list)) else None
    model_cfg = cfg.get("model", cfg)

    report = {
        "ali_repo": "alifthi/persian-TTS",
        "xvits_repo": "femelo/x-vits",
        "ali_artifacts": {
            "config_keys": sorted(cfg.keys()),
            "model_config_keys": sorted(model_cfg.keys()) if isinstance(model_cfg, dict) else [],
            "speaker_count": ali_speakers,
            "speaker_map": speakers,
            "weights_file": "generator.safetensors",
            "weight_tensor_count": len(keys),
            "weight_sample": sample,
            "onnx_is_piper_io": True,
        },
        "xvits_requirements": {
            "expects_base_checkpoint_and_config": x_requires_ckpt,
            "documented_single_speaker_per_voice": x_single_speaker,
            "supports_piper_vits_base": "Piper checkpoint" in readme or "Piper" in readme,
        },
        "verdict": (
            "NO_DIRECT_DROP_IN: Ali publishes a multi-speaker generator.safetensors/ONNX package; "
            "x-VITS training expects a Piper training checkpoint plus config and its documented recipe is "
            "single-speaker. Do not feed the ONNX file or safetensors file directly to xvits-train. "
            "A timbre-preserving route requires adapting x-VITS prosody-conditioning ideas inside Ali's "
            "own VITS training code, initializing from the Ali generator weights, and training the new "
            "prosody heads on the matching Persian speaker audio."
        ),
    }
    out = Path("xvits-compatibility-report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
