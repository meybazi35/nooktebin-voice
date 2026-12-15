#!/usr/bin/env python3
"""Edge-inspired prosody and mastering experiment for Ali Fathi Persian VITS.

Edge's current project integration exposes voice and speech-rate controls. VITS
has no equivalent expressive SSML controls, so this experiment maps rate to
length_scale and applies conservative loudness/dynamics processing after render.
It deliberately avoids aggressive EQ/notches until the source resonance is measured.
"""
from __future__ import annotations
import hashlib, json, os, shutil, subprocess, sys, tempfile, unicodedata
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
# Running a script from /scripts puts that directory first on sys.path;
# add the repository root so shared pronunciation.py is importable.
sys.path.insert(0,str(ROOT))
MODEL=ROOT/".cache/ali-vits/onnx/model.onnx"
CONFIG=ROOT/".cache/ali-vits/onnx/model.onnx.json"
DICT=ROOT/"pronunciation_dictionary.json"
OUT=ROOT/"ali-vits-edge-prosody-test.mp3"
TEXT="با دقت تصمیم بگیر؛ قدم اول را محکم بردار. برای آینده، آگاهانه و با اعتمادبه‌نفس حرکت کن."
SPEAKERS=[("psd_M04",3),("psd_M40",6)]
# Edge integration uses +27% in its workflow; for this first transfer use a
# restrained +12% to avoid making the already harsh VITS timbre sound rushed.
EDGE_RATE_PERCENT=12.0
EDGE_LENGTH_SCALE=1.0/(1.0+EDGE_RATE_PERCENT/100.0)
BASE_LENGTH_SCALE=1.0
NOISE_SCALE=0.667
UNUSED_SCALE=0.8
PAUSE_SECONDS=0.55
GAP_SECONDS=0.45
CHAR_MAP=str.maketrans({"ي":"ی","ى":"ی","ك":"ک","ۀ":"ه","ة":"ه","ـ":""})

def normalize(s):
    return " ".join(unicodedata.normalize("NFC",s).translate(CHAR_MAP).replace("\u200c","\u200c").split()).strip()

def main():
    if not MODEL.is_file() or not CONFIG.is_file(): raise FileNotFoundError("ONNX model/config missing")
    if not shutil.which("ffmpeg"): raise RuntimeError("ffmpeg missing")
    cfg=json.loads(CONFIG.read_text(encoding="utf-8"))
    _,encode=__import__("persian_tts.text",fromlist=["get_frontend"]).get_frontend(cfg.get("text_frontend","phonemes"))
    from pronunciation import apply_pronunciation_dictionary,load_pronunciation_dictionary
    text=apply_pronunciation_dictionary(normalize(TEXT),load_pronunciation_dictionary(DICT))
    ids=np.asarray([encode(text)],dtype=np.int64)
    if ids.shape[1]==0: raise RuntimeError("No phoneme IDs")
    sr=int(cfg["audio"]["sample_rate"])
    configured={int(v) for v in cfg.get("speaker_id_map",{}).values()}
    if any(sid not in configured for _,sid in SPEAKERS): raise RuntimeError("Speaker ID absent from model config")
    session=ort.InferenceSession(str(MODEL),providers=["CPUExecutionProvider"])
    silence=np.zeros(int(sr*GAP_SECONDS),dtype=np.float32)
    parts=[]
    total=0
    print(f"Model SHA256: {hashlib.sha256(MODEL.read_bytes()).hexdigest()}")
    print(f"Edge-inspired rate: +{EDGE_RATE_PERCENT:.0f}% -> VITS length_scale={EDGE_LENGTH_SCALE:.3f}")
    for name,sid in SPEAKERS:
        for mode,length in [("neutral",BASE_LENGTH_SCALE),("edge_rate_dynamics",EDGE_LENGTH_SCALE)]:
            scales=np.asarray([NOISE_SCALE,length,UNUSED_SCALE],dtype=np.float32)
            out=session.run(None,{"input":ids,"input_lengths":np.asarray([ids.shape[1]],dtype=np.int64),"scales":scales,"sid":np.asarray([sid],dtype=np.int64)})
            audio=np.asarray(out[0])
            audio=audio[0,0] if audio.ndim==3 else audio[0] if audio.ndim==2 else audio
            if audio.size<sr//2 or not np.isfinite(audio).all(): raise RuntimeError(f"Bad audio: {name}/{mode}")
            audio=audio.astype(np.float32,copy=False)
            if mode=="edge_rate_dynamics":
                # Gentle dynamics control: retain transients while reducing level swings.
                with tempfile.TemporaryDirectory(prefix="ali-edge-prosody-") as td:
                    wav=Path(td)/"in.wav"; proc=Path(td)/"out.wav"
                    sf.write(wav,audio,sr,subtype="PCM_16")
                    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(wav),
                      "-af","highpass=f=65,lowpass=f=10000,acompressor=threshold=0.14:ratio=1.35:attack=18:release=140:makeup=1.0",
                      "-ar",str(sr),"-ac","1",str(proc)],check=True)
                    audio,_=sf.read(proc,dtype="float32")
            parts.append(audio); total+=len(audio)
            print(f"{name} | {mode} | {len(audio)/sr:.2f}s")
            parts.append(silence); total+=len(silence)
    combined=np.concatenate(parts)
    with tempfile.TemporaryDirectory(prefix="ali-edge-final-") as td:
        wav=Path(td)/"joined.wav"; sf.write(wav,combined,sr,subtype="PCM_16")
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(wav),
          "-codec:a","libmp3lame","-b:a","192k","-metadata","artist=Ali Fathi",
          "-metadata","comment=Edge-inspired rate mapping and gentle dynamics; no aggressive EQ",
          str(OUT)],check=True)
    print(f"Duration: {total/sr:.2f}s")
    print(f"MP3 bytes: {OUT.stat().st_size}")

if __name__=="__main__": main()
