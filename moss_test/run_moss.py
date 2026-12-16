#!/usr/bin/env python3
"""Run an isolated Persian direct-TTS test with official MOSS-TTS-v1.5.

No reference audio is loaded and no voice cloning is performed.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

MODEL_ID = "OpenMOSS-Team/MOSS-TTS-v1.5"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEXT = ROOT / "narration.txt"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs" / "moss-v1.5-fa.wav"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-file", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU loading despite the model's very high memory requirements.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.text is not None:
        text = args.text.strip()
    else:
        if not args.text_file.is_file():
            raise FileNotFoundError(f"Text file not found: {args.text_file}")
        text = args.text_file.read_text(encoding="utf-8-sig").strip()

    if not text:
        raise ValueError("Input text is empty.")
    if args.max_new_tokens < 64:
        raise ValueError("--max-new-tokens must be at least 64.")

    try:
        import torch
        import torchaudio
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:
        raise SystemExit(
            "Missing MOSS-TTS dependencies. Install the official OpenMOSS/MOSS-TTS "
            "package in a clean Python 3.12 environment; see moss_test/README.md."
        ) from exc

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit(
            "CUDA GPU not detected. This 8B BF16 checkpoint is not practical on a "
            "phone or ordinary CPU runner. Use a suitable CUDA machine, or pass "
            "--allow-cpu only if you knowingly have substantial system RAM."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    if device == "cuda":
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)

    if (
        device == "cuda"
        and importlib.util.find_spec("flash_attn") is not None
        and torch.cuda.get_device_capability()[0] >= 8
    ):
        attn_implementation = "flash_attention_2"
    else:
        attn_implementation = "sdpa" if device == "cuda" else "eager"

    print(f"[INFO] Model: {MODEL_ID}")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Attention: {attn_implementation}")
    print(f"[INFO] Input characters: {len(text)}")
    print("[INFO] Loading processor and 8B checkpoint; first run downloads model weights.")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
    )
    processor.audio_tokenizer = processor.audio_tokenizer.to(device)

    model = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        attn_implementation=attn_implementation,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    conversations = [[processor.build_user_message(text=text, language="Persian")]]
    batch = processor(conversations, mode="generation")
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=args.max_new_tokens,
        )

    decoded = processor.decode(outputs)
    if not decoded or not decoded[0].audio_codes_list:
        raise RuntimeError("MOSS-TTS returned no audio codes.")

    audio = decoded[0].audio_codes_list[0].detach().cpu()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(
        str(args.output),
        audio.unsqueeze(0),
        processor.model_config.sampling_rate,
    )

    if not args.output.is_file() or args.output.stat().st_size < 1024:
        raise RuntimeError("Output WAV is missing or unexpectedly small.")

    print(f"[OK] Saved WAV: {args.output}")
    print(f"[OK] Sample rate: {processor.model_config.sampling_rate} Hz")
    print(f"[OK] File size: {args.output.stat().st_size} bytes")
    print("[NEXT] Human listening review is required; file creation alone is not a quality pass.")


if __name__ == "__main__":
    main()
