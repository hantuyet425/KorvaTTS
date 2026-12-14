"""Create an MP3 from workflow input using the official, pinned KorvaTTS model."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

from korvatts import TTS

MODEL_REPO = "dogenthq/KorvaTTS"
MODEL_REVISION = "e5c8c218e93c1d8daa53bfe0e62b8fbc5a5e991d"
MODEL_FILES = [
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
    "voice_styles/ngoc_huyen.json",
]


def model_assets():
    dest = Path(".korva-model").resolve()
    info = HfApi().model_info(
        MODEL_REPO, revision=MODEL_REVISION, files_metadata=True, token=False
    )
    metadata = {entry.rfilename: entry for entry in info.siblings}
    manifest = []
    for name in MODEL_FILES:
        print(f"Model: {name}", flush=True)
        path = Path(hf_hub_download(
            MODEL_REPO, name, revision=MODEL_REVISION, local_dir=dest, token=False
        ))
        entry = metadata[name]
        if path.stat().st_size != entry.size:
            raise RuntimeError(f"Model size mismatch: {name}")
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = getattr(entry.lfs, "sha256", None) if entry.lfs else None
        if expected and sha != expected:
            raise RuntimeError(f"Model checksum mismatch: {name}")
        manifest.append({"file": name, "bytes": path.stat().st_size, "sha256": sha})
    return dest, manifest


def spoken_paragraph(text):
    # Say the chapter number in Vietnamese; retain the original text in the output.
    def number(match):
        value = int(match.group(1))
        if value == 201:
            return "Chương hai trăm linh một:"
        return match.group(0)
    return re.sub(r"^Chương\s+(\d+)\s*:", number, text, count=1, flags=re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.event.read_text(encoding="utf-8"))
    inputs = payload["inputs"]
    text = inputs["text"].replace("\r\n", "\n").strip()
    speed = float(inputs.get("speed", "1.25"))
    voice = inputs.get("voice", "ngoc_huyen")
    if not text or len(text) > 60000:
        raise ValueError("Nội dung phải có từ 1 đến 60.000 ký tự")
    if voice != "ngoc_huyen" or speed not in (1.0, 1.25):
        raise ValueError("Unsupported voice or speed")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required")

    paragraphs = [part.strip() for part in re.split(r"\n+", text) if part.strip()]
    print(f"Input: {len(text)} chars, {len(paragraphs)} paragraphs; {voice}, {speed}x", flush=True)
    assets, manifest = model_assets()
    tts = TTS(assets_dir=assets, auto_download=False, device="cpu", num_threads=2)
    pause = np.zeros(round(0.38 * tts.sample_rate), dtype=np.float32)
    audio_parts = []
    reports = []
    began = time.monotonic()
    for index, paragraph in enumerate(paragraphs, 1):
        started = time.monotonic()
        print(f"Rendering paragraph {index}/{len(paragraphs)}", flush=True)
        spoken_text = spoken_paragraph(paragraph)
        audio, _ = tts.synthesize(
            spoken_text, voice=voice, lang="vi", total_steps=32,
            speed=speed, silence_between_chunks=0.3, seed=201 + index,
        )
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise RuntimeError(f"Invalid audio for paragraph {index}")
        if audio_parts:
            audio_parts.append(pause)
        audio_parts.append(audio)
        reports.append({
            "paragraph": index, "text": paragraph, "spoken_text": spoken_text,
            "audio_seconds": len(audio) / tts.sample_rate,
            "processing_seconds": time.monotonic() - started,
        })
        print(f"Done {index}/{len(paragraphs)}: {reports[-1]['audio_seconds']:.2f}s audio", flush=True)

    result = np.concatenate(audio_parts)
    peak = float(np.max(np.abs(result)))
    gain = min(1.0, 0.95 / peak) if peak else 1.0
    args.output.mkdir(parents=True, exist_ok=True)
    wav = args.output / "audio.wav"
    mp3 = args.output / "audio.mp3"
    sf.write(wav, result * gain, tts.sample_rate, subtype="PCM_16")
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav),
        "-codec:a", "libmp3lame", "-q:a", "2", str(mp3),
    ], check=True)
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(mp3), "-f", "null", "-",
    ], check=True)
    (args.output / "noi-dung.txt").write_text(text + "\n", encoding="utf-8")
    report = {
        "engine": "KorvaTTS", "version": importlib.metadata.version("korvatts"),
        "model_repo": MODEL_REPO, "model_revision": MODEL_REVISION,
        "voice": voice, "speed": speed, "steps": 32, "sample_rate": tts.sample_rate,
        "paragraph_pause_seconds": 0.38, "duration_seconds": len(result) / tts.sample_rate,
        "generation_seconds": time.monotonic() - began,
        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "global_gain": gain, "mp3_decode_verified": True,
        "listening_quality_verified": False, "paragraphs": reports, "model_files": manifest,
    }
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = (
        f"KorvaTTS · {voice} · {speed}x\n\n"
        f"Created {len(paragraphs)} paragraphs, {report['duration_seconds']:.1f} seconds.\n\n"
        "Download the audio artifact for audio.mp3, WAV, source text and report.\n\n"
        "File decoding verified. Voice quality requires listening.\n"
    )
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
