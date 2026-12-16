#!/usr/bin/env python3
"""Non-destructive post-processing for Persian narration audio."""
from __future__ import annotations
import argparse, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
try:
    import pyloudnorm as pyln
except ImportError:
    pyln = None

def load_audio(path: Path):
    try:
        audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
        return audio, int(sr)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Could not read this format. Install ffmpeg to process MP3/M4A.")
        with tempfile.TemporaryDirectory() as tmp:
            decoded = Path(tmp) / "decoded.wav"
            subprocess.run([ffmpeg, "-y", "-i", str(path), "-vn", "-acodec", "pcm_f32le", str(decoded)],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            audio, sr = sf.read(str(decoded), always_2d=True, dtype="float32")
        return audio, int(sr)

def highpass(audio, sr, cutoff):
    if cutoff <= 0: return audio
    return sosfiltfilt(butter(2, cutoff, btype="highpass", fs=sr, output="sos"), audio, axis=0).astype(np.float32)

def gentle_presence(audio, sr, amount_db):
    amount_db = float(np.clip(amount_db, -2.0, 2.0))
    upper = min(5200, sr * 0.45)
    if abs(amount_db) < 0.01 or upper <= 1800: return audio
    band = sosfiltfilt(butter(2, [1800, upper], btype="bandpass", fs=sr, output="sos"), audio, axis=0)
    return (audio + (10 ** (amount_db / 20.0) - 1.0) * band).astype(np.float32)

def compressor(audio, sr, threshold_db, ratio):
    ratio = max(1.0, float(ratio))
    if ratio <= 1.0: return audio
    peak = np.max(np.abs(audio), axis=1)
    level_db = 20 * np.log10(np.maximum(peak, 1e-8))
    over = np.maximum(level_db - threshold_db, 0.0)
    reduction_db = over * (1.0 - 1.0 / ratio)
    attack = np.exp(-1.0 / max(1.0, 0.015 * sr))
    release = np.exp(-1.0 / max(1.0, 0.120 * sr))
    smoothed = np.empty_like(reduction_db); state = 0.0
    for i, target in enumerate(reduction_db):
        coeff = attack if target > state else release
        state = coeff * state + (1.0 - coeff) * target
        smoothed[i] = state
    return (audio * (10 ** (-smoothed / 20.0))[:, None]).astype(np.float32)

def measure_loudness(audio, sr):
    if pyln is None: return None
    try: return float(pyln.Meter(sr).integrated_loudness(audio))
    except Exception: return None

def main():
    p = argparse.ArgumentParser(description="Polish a generated narration file.")
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("narration_polished.wav"))
    p.add_argument("--highpass", type=float, default=70.0)
    p.add_argument("--presence-db", type=float, default=0.5)
    p.add_argument("--compressor-threshold", type=float, default=-20.0)
    p.add_argument("--compressor-ratio", type=float, default=1.6)
    p.add_argument("--target-lufs", type=float, default=-16.0, help="Set 0 to skip")
    p.add_argument("--peak-db", type=float, default=-1.0)
    a = p.parse_args()
    if not a.input.is_file(): raise FileNotFoundError(f"Input audio not found: {a.input}")
    audio, sr = load_audio(a.input)
    if audio.size == 0: raise ValueError("Input audio is empty.")
    audio = np.nan_to_num(audio, copy=False)
    audio = highpass(audio, sr, a.highpass)
    audio = gentle_presence(audio, sr, a.presence_db)
    audio = compressor(audio, sr, a.compressor_threshold, a.compressor_ratio)
    before = measure_loudness(audio, sr)
    if a.target_lufs and before is not None and np.isfinite(before):
        audio *= 10 ** (float(np.clip(a.target_lufs - before, -12.0, 12.0)) / 20.0)
    peak = float(np.max(np.abs(audio))); ceiling = 10 ** (a.peak_db / 20.0)
    if peak > ceiling and peak > 0: audio *= ceiling / peak
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(a.output), np.clip(audio, -1.0, 1.0), sr, subtype="PCM_24")
    after = measure_loudness(audio, sr)
    print(f"Output: {a.output} | {sr} Hz | {audio.shape[1]} channel(s) | {len(audio)/sr:.2f}s")
    print(f"Integrated loudness: {before if before is not None else 'n/a'} -> {after if after is not None else 'n/a'} LUFS")
    print(f"Sample peak: {20*np.log10(max(float(np.max(np.abs(audio))), 1e-9)):.2f} dBFS")

if __name__ == "__main__":
    main()
