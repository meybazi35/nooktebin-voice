#!/usr/bin/env python3
"""Create one MP3 comparing every speaker in Ali Fathi's Persian VITS model."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from piper_tts import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".cache" / "ali-vits" / "onnx" / "model.onnx"
OUTPUT = ROOT / "speaker-comparison.mp3"

TEST_TEXT = (
    "رشدِ مرکب با قضاوتِ درست و انتخاب‌های کوچک شکل می‌گیرد. "
    "به‌محض اینکه موجودی صندوق به حد نصاب برسد، می‌توانی یک داراییِ کوچک و مولد بخری. "
    "این چرخه را با دقت ادامه بده. "
    "برای ادامه، روی گزینهٔ کلیک کن. "
    "مبلغ یک میلیون و دویست هزار تومان و بیست و هشت میلیون و نهصد هزار تومان است."
)

FA_ORDINALS = ("اول", "دوم", "سوم", "چهارم", "پنجم", "ششم", "هفتم", "هشتم")


def get_speakers(voice: PiperVoice) -> list[tuple[int, str]]:
    """Read the actual speaker map; never assume IDs or genders."""
    speaker_map = dict(getattr(voice.config, "speaker_id_map", {}) or {})
    if speaker_map:
        return sorted(
            ((int(speaker_id), str(name)) for name, speaker_id in speaker_map.items()),
            key=lambda item: item[0],
        )

    count = int(getattr(voice.config, "num_speakers", 1) or 1)
    return [(speaker_id, f"speaker_{speaker_id}") for speaker_id in range(count)]


def synthesize_one(
    voice: PiperVoice, speaker_id: int, ordinal: str, wav_path: Path
) -> None:
    config = SynthesisConfig(
        speaker_id=speaker_id,
        length_scale=1.08,
        noise_scale=0.667,
        noise_w_scale=0.8,
        sentence_silence=0.35,
    )
    text = f"نمونهٔ شمارهٔ {ordinal}. {TEST_TEXT}"
    with wave.open(str(wav_path), "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=config)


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

    # Add a short pause between speaker samples.
    silence_frames = int(reference.framerate * 1.4)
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
    if not MODEL.with_name(MODEL.name + ".json").is_file():
        raise FileNotFoundError("The matching Piper ONNX JSON configuration is missing.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to create the requested MP3.")

    print(f"Ali VITS ONNX size: {MODEL.stat().st_size:,} bytes")
    voice = PiperVoice.load(str(MODEL))
    speakers = get_speakers(voice)
    if not speakers:
        raise RuntimeError("No speakers were found in the model configuration.")
    if len(speakers) > len(FA_ORDINALS):
        raise RuntimeError(f"Unexpected speaker count: {len(speakers)}")

    print(f"Sample rate: {voice.config.sample_rate} Hz")
    print(f"Detected {len(speakers)} speaker(s): {speakers}")

    with tempfile.TemporaryDirectory(prefix="ali-vits-") as temp_dir:
        temp = Path(temp_dir)
        wav_paths: list[Path] = []

        for index, (speaker_id, speaker_name) in enumerate(speakers):
            wav_path = temp / f"speaker-{speaker_id}.wav"
            print(f"Synthesizing speaker_id={speaker_id}, label={speaker_name}")
            synthesize_one(voice, speaker_id, FA_ORDINALS[index], wav_path)
            if not wav_path.is_file() or wav_path.stat().st_size < 1000:
                raise RuntimeError(f"No valid WAV generated for speaker {speaker_id}.")
            wav_paths.append(wav_path)

        combined_wav = temp / "speaker-comparison.wav"
        sample_rate = combine_wavs(wav_paths, combined_wav)

        attribution = (
            "Persian TTS by Ali Fathi; model weights CC BY 4.0. "
            "Attribution and dataset credits: see MODEL_ATTRIBUTION_ALI_VITS.md. "
            "https://huggingface.co/alifthi/persian-TTS"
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
    print("Speaker order:")
    for speaker_id, speaker_name in speakers:
        print(f"  {speaker_id}: {speaker_name}")


if __name__ == "__main__":
    main()
