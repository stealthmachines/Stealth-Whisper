#!/usr/bin/env python3
# ============================================================
# WHISPER HOTT MONOLITH (LOCAL DIR STRUCTURE + RESUME + BATCH)
# ============================================================

import os
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import requests
from bs4 import BeautifulSoup
import torch
import whisper


# ============================================================
# PATHS (ALL LOCAL TO WORKING DIRECTORY)
# ============================================================

BASE_URL = "https://zchg.org/hott/HOTT/"

WORKDIR = Path(".").resolve()

DOWNLOAD_DIR = WORKDIR / "downloads"
TRANSCRIPT_DIR = WORKDIR / "transcripts"
MANIFEST_FILE = WORKDIR / "manifest.json"

DOWNLOAD_DIR.mkdir(exist_ok=True)
TRANSCRIPT_DIR.mkdir(exist_ok=True)

SUPPORTED_EXTENSIONS = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac")


# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "large-v3-turbo"
BATCH_SIZE = 10
DOWNLOAD_WORKERS = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# STATUS
# ============================================================

print("=" * 70)
print("WHISPER HOTT MONOLITH PIPELINE")
print("=" * 70)
print("Working dir:", WORKDIR)
print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading Whisper model...")
model = whisper.load_model(MODEL_NAME, device=DEVICE)
print("Model loaded.")


# ============================================================
# RESUME STATE
# ============================================================

if MANIFEST_FILE.exists():
    manifest = json.loads(MANIFEST_FILE.read_text())
else:
    manifest = {}

def save_manifest():
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2))


# ============================================================
# SCRAPE DIRECTORY
# ============================================================

print("\nScraping HOTT directory...")

html = requests.get(BASE_URL, timeout=30).text
soup = BeautifulSoup(html, "html.parser")

urls = []

for a in soup.find_all("a"):
    href = a.get("href")
    if not href:
        continue

    if href.lower().endswith(SUPPORTED_EXTENSIONS):
        if href.startswith("http"):
            urls.append(href)
        else:
            urls.append(BASE_URL + href)

urls = sorted(set(urls))

print(f"Found {len(urls)} audio files")


# ============================================================
# DOWNLOAD FUNCTION
# ============================================================

def download_file(url: str) -> Path:
    filename = url.split("/")[-1]
    path = DOWNLOAD_DIR / filename

    if path.exists():
        return path

    print(f"[DOWNLOAD] {filename}")

    r = requests.get(url, stream=True, timeout=60)

    with open(path, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            if chunk:
                f.write(chunk)

    return path


# ============================================================
# PARALLEL DOWNLOAD BATCH
# ============================================================

def download_batch(batch_urls):
    results = []

    def worker(u):
        return download_file(u)

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        futures = [ex.submit(worker, u) for u in batch_urls]
        for f in futures:
            results.append(f.result())

    return results


# ============================================================
# TRANSCRIBE BATCH
# ============================================================

def transcribe_batch(batch_files):

    print("\n" + "=" * 70)
    print(f"TRANSCRIBING BATCH ({len(batch_files)} files)")
    print("=" * 70)

    start = time.time()

    for path in batch_files:

        name = path.name

        out_file = TRANSCRIPT_DIR / f"{path.stem}.txt"

        # resume skip
        if manifest.get(name) == "done" or out_file.exists():
            manifest[name] = "done"
            continue

        print(f"[GPU] {name}")

        try:
            result = model.transcribe(
                str(path),
                fp16=(DEVICE == "cuda"),
                verbose=False
            )

            text = result["text"].strip()

            out_file.write_text(text, encoding="utf-8")

            manifest[name] = "done"
            save_manifest()

        except Exception as e:
            manifest[name] = f"error: {str(e)}"
            save_manifest()
            print(f"[ERROR] {name}: {e}")

    print(f"Batch complete in {time.time() - start:.2f}s")


# ============================================================
# BUILD WORKLIST
# ============================================================

todo = []

for url in urls:
    name = url.split("/")[-1]

    if manifest.get(name) == "done":
        continue

    todo.append(url)

print(f"Pending files: {len(todo)}")


# ============================================================
# MAIN LOOP (10-FILE PIPELINE)
# ============================================================

for i in range(0, len(todo), BATCH_SIZE):

    batch_urls = todo[i:i + BATCH_SIZE]

    print("\n" + "#" * 70)
    print(f"BATCH {i//BATCH_SIZE + 1}")
    print("#" * 70)

    # 1. download in parallel
    batch_files = download_batch(batch_urls)

    # 2. GPU transcribe sequential batch
    transcribe_batch(batch_files)

print("\nALL DONE")