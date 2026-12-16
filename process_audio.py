#!/usr/bin/env python3
"""Non-destructive post-processing for Persian narration audio.

The script does not clone, synthesize, or alter the source file. It applies
conservative cleanup, optional EQ, gentle compression, and loudness/peak
normalization to a separate output file.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

try:
    import pyloudnorm as pyln
except ImportError:
    pyln = None


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV/FLAC/OGG directly; decode other formats with ffmpeg."""
    try:
        audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
        return audio, int(sr)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(
                "Could not read this format. Install ffmpeg to process MP3/M4A."
            )
        with tempfile.TemporaryDirectory() as tmp:
            decoded = Path(tmp) / "decoded.wav"
            subprocess.run(
                [ffmpeg, "-y", "-i", str(path), "-vn", "-acodec", "pcm_f32le", str(decoded)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            audio, sr = sf.read(str(decoded), always_2d=True, dtype="float32")
        return audio, int(sr)


def highpass(audio: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    if cutoff <= 0:
        return audio
    sos = butter(2, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def gentle_presence(audio: np.ndarray, sr: int, amount_db: float) -> np.ndarray:
    """Very gentle presence lift; amount is capped to avoid harshness."""
    amount_db = float(np.clip(amount_db, -2.0, 2.0))
    if abs(amount_db) < 0.01:
        return audio
    # A broad band-pass contribution around speech presence, mixed subtly.
    sos = butter(2, [1800, min(5200, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    band = sosfiltfilt(sos, audio, axis=0)
    gain = 10 ** (amount_db / 20.0) - 1.0
    return (audio + gain * band).astype(np.float32)


def compressor(audio: np.ndarray, threshold_db: float, ratio: float) -> np.ndarray:
    """Simple linked-channel soft compressor with smoothed gain reduction."""
    ratio = max(1.0, float(ratio))
    if ratio <= 1.0:
        return audio
    eps = 1e-8
    peak = np.max(np.abs(audio), axis=1)
    level_db = 20 * np.log10(np.maximum(peak, eps))
    over = np.maximum(level_db - threshold_db, 0.0)
    reduction_db = over * (1.0 - 1.0 / ratio)
    # Smooth gain to avoid abrupt changes; ~15 ms attack / 120 ms release.
    attack = np.exp(-1.0 / max(1.0, 0.015 * 48000))
    release = np.exp(-1.0 / max(1.0, 0.120 * 48000))
    smoothed = np.empty_like(reduction_db)
    state = 0.0
    for i, target in enumerate(reduction_db):
        coeff = attack if target > state else release
        state = coeff * state + (1.0 - coeff) * target
        smoothed[i] = state
    gain = (10 ** (-smoothed / 20.0))[:, None]
    return (audio * gain).astype(np.float32)


def measure_loudness(audio: np.ndarray, sr: int) -> float | None:
    if pyln is None:
        return None
    try:
        meter = pyln.Meter(sr)
        return float(meter.integrated_loudness(audio))
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Polish a generated narration file.")
    parser.add_argument("input", type=Path, help="Source audio (WAV, FLAC, OGG, MP3, M4A)")
    parser.add_argument("-o", "--output", type=Path, default=Path("narration_polished.wav"))
    parser.add_argument("--highpass", type=float, default=70.0, help="Low-cut frequency in Hz; 0 disables")
    parser.add_argument("--presence-db", type=float, default=0.5, help="Gentle 1.8-5.2 kHz adjustment, -2..+2 dB")
    parser.add_argument("--compressor-threshold", type=float, default=-20.0, help="Compressor threshold in dBFS")
    parser.add_argument("--compressor-ratio", type=float, default=1.6, help="Compressor ratio; 1 disables")
    parser.add_argument("--target-lufs", type=float, default=-16.0, help="Integrated loudness target; set 0 to skip")
    parser.add_argument("--peak-db", type=float, default=-1.0, help="Maximum sample peak in dBFS")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input audio not found: {args.input}")

    audio, sr = load_audio(args.input)
    if audio.size == 0:
        raise ValueError("Input audio is empty.")
    audio = np.nan_to_num(audio, copy=False)
    audio = highpass(audio, sr, args.highpass)
    audio = gentle_presence(audio, sr, args.presence_db)
    audio = compressor(audio, args.compressor_threshold, args.compressor_ratio)

    before_lufs = measure_loudness(audio, sr)
    if args.target_lufs and before_lufs is not None and np.isfinite(before_lufs):
        gain_db = float(np.clip(args.target_lufs - before_lufs, -12.0, 12.0))
        audio *= 10 ** (gain_db / 20.0)

    peak = float(np.max(np.abs(audio)))
    ceiling = 10 ** (args.peak_db / 20.0)
    if peak > ceiling and peak > 0:
        audio *= ceiling / peak

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), np.clip(audio, -1.0, 1.0), sr, subtype="PCM_24")
    after_lufs = measure_loudness(audio, sr)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Sample rate: {sr} Hz | Channels: {audio.shape[1]} | Duration: {len(audio)/sr:.2f}s")
    print(f"Integrated loudness: {before_lufs if before_lufs is not None else 'n/a'} -> {after_lufs if after_lufs is not None else 'n/a'} LUFS")
    print(f"True-peak approximation (sample peak): {20*np.log10(max(float(np.max(np.abs(audio))), 1e-9)):.2f} dBFS")


if __name__ == "__main__":
    main()
