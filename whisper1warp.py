#!/usr/bin/env python3
# ============================================================
# WHISPER MONOLITH TRANSCRIBER
# ------------------------------------------------------------
# Features:
#   - Single file OR batch folder transcription
#   - CUDA GPU support (RTX 2060 etc.)
#   - Automatic TXT output
#   - Recursive folder scanning
#   - Skips already-transcribed files
#   - Supports:
#       .mp3 .wav .m4a .flac .ogg .aac
#
# INSTALL:
#
#   pip install openai-whisper torch
#
# FFmpeg REQUIRED:
#
#   https://www.gyan.dev/ffmpeg/builds/
#
# EXAMPLES:
#
#   python whisper_monolith.py "file.mp3"
#
#   python whisper_monolith.py "C:\AudioFolder"
#
# OPTIONAL:
#
#   python whisper_monolith.py "audio.mp3" large
#
# MODELS:
#
#   tiny, base, small, medium, large
#
# ============================================================

import os
import sys
import time
from pathlib import Path

import torch
import whisper


# ============================================================
# CONFIG
# ============================================================

DEFAULT_MODEL = "large-v3-turbo"

SUPPORTED_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac",
}

# ============================================================
# GPU / DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("WHISPER MONOLITH TRANSCRIBER")
print("=" * 60)
print(f"Device : {DEVICE}")

if DEVICE == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}")

print("=" * 60)


# ============================================================
# ARGUMENTS
# ============================================================

if len(sys.argv) < 2:
    print("\nUsage:")
    print('  python whisper_monolith.py "file_or_folder"')
    print('  python whisper_monolith.py "file_or_folder" medium')
    sys.exit(1)

TARGET = Path(sys.argv[1])

MODEL_NAME = (
    sys.argv[2]
    if len(sys.argv) >= 3
    else DEFAULT_MODEL
)

# ============================================================
# LOAD MODEL
# ============================================================

print(f"\nLoading model: {MODEL_NAME}")
model = whisper.load_model(MODEL_NAME, device=DEVICE)

print("Model loaded.\n")


# ============================================================
# TRANSCRIBE FUNCTION
# ============================================================

def transcribe_file(audio_path: Path):

    output_txt = audio_path.with_suffix(".txt")

    # Skip existing
    if output_txt.exists():
        print(f"[SKIP] {audio_path.name}")
        return

    print(f"\n{'='*60}")
    print(f"TRANSCRIBING:")
    print(audio_path)
    print(f"{'='*60}")

    start_time = time.time()

    try:

        result = model.transcribe(
            str(audio_path),
            verbose=False,
            fp16=(DEVICE == "cuda"),
        )

        text = result["text"].strip()

        with open(output_txt, "w", encoding="utf-8") as f:
            f.write(text)

        elapsed = time.time() - start_time

        print(f"[DONE] {audio_path.name}")
        print(f"Saved : {output_txt.name}")
        print(f"Time  : {elapsed:.2f} sec")

    except Exception as e:

        print(f"[ERROR] {audio_path.name}")
        print(str(e))


# ============================================================
# SINGLE FILE
# ============================================================

if TARGET.is_file():

    if TARGET.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(f"Unsupported file type: {TARGET.suffix}")
        sys.exit(1)

    transcribe_file(TARGET)

# ============================================================
# DIRECTORY MODE
# ============================================================

elif TARGET.is_dir():

    files = []

    for ext in SUPPORTED_EXTENSIONS:
        files.extend(TARGET.rglob(f"*{ext}"))

    files = sorted(files)

    if not files:
        print("No audio files found.")
        sys.exit(1)

    print(f"Found {len(files)} audio files.\n")

    for i, file in enumerate(files, start=1):

        print(f"\n[{i}/{len(files)}]")
        transcribe_file(file)

    print("\nBatch complete.")

# ============================================================
# INVALID PATH
# ============================================================

else:

    print(f"Path not found: {TARGET}")
    sys.exit(1)

print("\nFinished.")