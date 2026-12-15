#!/usr/bin/env python3
"""Generate one MP3 comparing the four male speakers in Ali Fathi Persian VITS."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from piper_tts import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".cache" / "ali-vits" / "model.onnx"
OUTPUT = ROOT / "speaker-comparison.mp3"

# A short Persian passage chosen to expose several project pronunciation cases.
TEST_TEXT = (
    "رشدِ مرکب با قضاوتِ درست و انتخاب‌های کوچک شکل می‌گیرد. "
    "به‌محض اینکه موجودی صندوق به حد نصاب برسد، می‌توانی یک داراییِ کوچک و مولد بخری. "
    "این چرخه را با دقت ادامه بده. "
    "برای ادامه، روی گزینهٔ کلیک کن. "
    "مبلغ یک میلیون و دویست هزار تومان و بیست و هشت میلیون و نهصد هزار تومان است."
)

# These four IDs are the Persian-Speech-Dataset male speakers listed in the model config.
SPEAKERS = (
    (3, "psd_M04"),
    (4, "psd_M12"),
    (5, "psd_M27"),
    (6, "psd_M40"),
)


def synthesize_one(voice: PiperVoice, speaker_id: int, wav_path: Path) -> None:
    config = SynthesisConfig(
        speaker_id=speaker_id,
        length_scale=1.05,
        noise_scale=0.667,
        noise_w_scale=0.8,
        sentence_silence=0.45,
    )
    with wave.open(str(wav_path), "wb") as wav_file:
        voice.synthesize_wav(TEST_TEXT, wav_file, syn_config=config)


def combine_wavs(paths: list[Path], destination: Path) -> int:
    frames: list[bytes] = []
    reference = None

    for path in paths:
        with wave.open(str(path), "rb") as source:
            params = source.getparams()
            if reference is None:
                reference = params
            elif (
                params.nchannels != reference.nchannels
                or params.sampwidth != reference.sampwidth
                or params.framerate != reference.framerate
            ):
                raise RuntimeError("Speaker WAV formats do not match.")
            frames.append(source.readframes(source.getnframes()))

    if reference is None:
        raise RuntimeError("No speaker audio was generated.")

    silence_frames = int(reference.framerate * 1.1)
    silence = b"\x00" * silence_frames * reference.nchannels * reference.sampwidth

    with wave.open(str(destination), "wb") as output:
        output.setnchannels(reference.nchannels)
        output.setsampwidth(reference.sampwidth)
        output.setframerate(reference.framerate)
        for index, audio_frames in enumerate(frames):
            output.writeframes(audio_frames)
            if index < len(frames) - 1:
                output.writeframes(silence)

    return reference.framerate


def main() -> None:
    if not MODEL.is_file() or MODEL.stat().st_size < 10_000_000:
        raise FileNotFoundError(f"Ali VITS ONNX model is missing or incomplete: {MODEL}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to create the requested MP3.")

    print(f"Loading Ali Fathi Persian VITS: {MODEL.stat().st_size:,} bytes")
    voice = PiperVoice.load(str(MODEL))
    print("Model speakers:", voice.config.speaker_id_map)

    with tempfile.TemporaryDirectory(prefix="ali-vits-") as temp_dir:
        temp = Path(temp_dir)
        wav_paths: list[Path] = []
        for speaker_id, speaker_name in SPEAKERS:
            wav_path = temp / f"{speaker_name}.wav"
            print(f"Synthesizing speaker {speaker_id}: {speaker_name}")
            synthesize_one(voice, speaker_id, wav_path)
            if not wav_path.is_file() or wav_path.stat().st_size < 1000:
                raise RuntimeError(f"No valid WAV generated for {speaker_name}.")
            wav_paths.append(wav_path)

        combined_wav = temp / "speaker-comparison.wav"
        sample_rate = combine_wavs(wav_paths, combined_wav)

        attribution = (
            "Persian TTS model by Ali Fathi (CC BY 4.0); "
            "trained using commercially permitted datasets. "
            "Model: https://huggingface.co/alifthi/persian-TTS"
        )
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(combined_wav),
                "-codec:a", "libmp3lame", "-b:a", "160k",
                "-metadata", "artist=Ali Fathi",
                "-metadata", f"comment={attribution}",
                str(OUTPUT),
            ],
            check=True,
        )

    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("MP3 generation failed.")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"MP3 created: {OUTPUT.stat().st_size:,} bytes")
    print("Speaker order: " + ", ".join(name for _, name in SPEAKERS))


if __name__ == "__main__":
    main()
