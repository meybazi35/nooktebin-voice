# MOSS-TTS v1.5 isolated test

This folder is an isolated experiment for evaluating the official `OpenMOSS-Team/MOSS-TTS-v1.5` checkpoint on Persian narration. It does not replace or modify the existing Edge TTS pipeline.

## Scope

- Language tag: Persian (`fa` / `Persian` as used by the upstream processor).
- Direct TTS only. No reference audio or voice cloning is used in this experiment.
- Reads the existing `../narration.txt` by default.
- Writes WAV output under `outputs/` (never commit generated audio).
- Keeps the upstream model code enabled via `trust_remote_code=True`; review upstream code before running.

## Hardware reality

The official checkpoint is an 8B-parameter BF16 model (about 17 GB of model files). It is not available through a Hugging Face Inference Provider at the time this experiment was prepared. For this PyTorch runner, use a CUDA GPU with sufficient VRAM; 24 GB or more is a sensible starting point, not a guarantee. The upstream project also documents a separate quantized GGUF/llama.cpp route with low-memory and CPU-only configurations, but that is a different runner and has not yet been wired into this test. A CPU-only phone or ordinary GitHub-hosted runner is not a realistic inference target for this checkpoint.

## Install

Use a clean Python 3.12 environment. Follow the upstream install instructions because dependencies and CUDA wheel versions are maintained by OpenMOSS:

```bash
git clone https://github.com/OpenMOSS/MOSS-TTS.git
cd MOSS-TTS
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e ".[torch-runtime]"
cd ..
```

Then run this repository's test script from the `nooktebin-voice` root:

```bash
python moss_test/run_moss.py
```

Optional arguments:

```bash
python moss_test/run_moss.py --text-file moss_test/test_15s_fa.txt --duration-tokens 188 --output moss_test/outputs/persian-test.wav
python moss_test/run_moss.py --text "این یک آزمون کوتاه برای وضوح تلفظ فارسی است."
```

## Test protocol

Listen for these items separately and record the results before considering adoption:

1. Iranian Persian accent and naturalness.
2. Consonant clarity, especially پ، چ، ژ، گ، ق، خ، غ، ع، ح، ص، ض، ط، ظ.
3. Correct word reading and ezafe / short-vowel handling.
4. Sentence rhythm, punctuation and pauses.
5. Stable voice identity across repeated runs.
6. Prosody and emotional range. This direct-TTS test does not yet claim support for controllable laughter, rasp, happiness or confidence.

Do not infer success from successful model loading or a valid WAV file. Human listening review is required. Compare against the same source text and a fixed scoring sheet.

## Upstream references

- Model card: https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5
- Source repository: https://github.com/OpenMOSS/MOSS-TTS
- Model license shown on Hugging Face: Apache-2.0. Re-check the current model card and repository license before commercial deployment.

## Alternate runner: quantized v1.5 through CrispASR

For a more practical free-GPU test, use the separate notebook:

- [Open MOSS-TTS v1.5 Persian 15s — CrispASR Colab](https://colab.research.google.com/github/meybazi35/nooktebin-voice/blob/test/moss-tts-v1-5/moss_test/MOSS_TTS_15s_CrispASR_Colab.ipynb)

This uses CrispASR's `moss-tts` backend and a Q4 MOSS-TTS-v1.5 backbone with its codec companion. It is still the v1.5 model, but quantized; it is not the official BF16 PyTorch execution path. The documented first-run download is roughly 5 GB for the backbone plus 3.5 GB for the codec. A GPU around 14–16 GB VRAM is the intended test target; free GPU availability is not guaranteed. The notebook stops if the detected GPU is below 14 GB.

The test is direct Persian TTS (`-l fa`), without reference audio or voice cloning. It requests about 15 seconds using `--tokens 188`. Actual duration must be measured from the WAV, then the audio must be listened to and scored for Persian pronunciation, consonants, naturalness, rhythm and pauses. A successful WAV file alone does not mean the voice passed evaluation.

CrispASR and the converted weights are third-party components. Review their current licenses and provenance before any commercial deployment.
