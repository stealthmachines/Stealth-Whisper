#!/usr/bin/env python3
# ============================================================
# WHISPER YOUTUBE MONOLITH
# ============================================================
#
# FEATURES
# --------
# - Downloads audio from YouTube videos/channels/playlists
# - Extracts best audio automatically
# - GPU Whisper transcription
# - Resume support
# - Parallel downloads
# - Saves metadata + transcripts
#
# REQUIREMENTS
# ------------
# pip install -U openai-whisper yt-dlp torch requests
#
# OPTIONAL (FASTER / BETTER AUDIO)
# --------------------------------
# Install ffmpeg and ensure it's in PATH
#
# WINDOWS:
#   winget install Gyan.FFmpeg
#
# LINUX:
#   sudo apt install ffmpeg
#
# ============================================================

import os
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch
import whisper
from yt_dlp import YoutubeDL


# ============================================================
# CONFIG
# ============================================================

# Put videos, channels, or playlists here
YOUTUBE_URLS = [
    # single video
    "https://www.youtube.com/watch?v=vHbjKtttajI",

    # playlist
    # "https://www.youtube.com/playlist?list=PLAYLIST_ID",

    # channel
    # "https://www.youtube.com/@CHANNEL/videos",
]

MODEL_NAME = "large-v3-turbo"

BATCH_SIZE = 5
DOWNLOAD_WORKERS = 4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# PATHS
# ============================================================

WORKDIR = Path(".").resolve()

DOWNLOAD_DIR = WORKDIR / "downloads"
TRANSCRIPT_DIR = WORKDIR / "transcripts"
META_DIR = WORKDIR / "metadata"

MANIFEST_FILE = WORKDIR / "manifest.json"

DOWNLOAD_DIR.mkdir(exist_ok=True)
TRANSCRIPT_DIR.mkdir(exist_ok=True)
META_DIR.mkdir(exist_ok=True)


# ============================================================
# STATUS
# ============================================================

print("=" * 70)
print("WHISPER YOUTUBE MONOLITH")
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
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
else:
    manifest = {}


def save_manifest():
    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )


# ============================================================
# YTDLP OPTIONS
# ============================================================

YDL_OPTS = {
    "format": "bestaudio/best",
    "quiet": True,
    "noplaylist": False,
    "extract_flat": False,

    # output template
    "outtmpl": str(DOWNLOAD_DIR / "%(id)s.%(ext)s"),

    # extract audio
    "postprocessors": [{
        "key": "FFmpegExtractAudio",
        "preferredcodec": "mp3",
        "preferredquality": "192",
    }],

    # avoid redownloading
    "overwrites": False,
}


# ============================================================
# DISCOVER VIDEOS
# ============================================================

print("\nDiscovering YouTube videos...")

video_entries = []

with YoutubeDL({"quiet": True, "extract_flat": False}) as ydl:

    for url in YOUTUBE_URLS:

        try:
            info = ydl.extract_info(url, download=False)

            if "entries" in info:
                for e in info["entries"]:
                    if e:
                        video_entries.append(e)
            else:
                video_entries.append(info)

        except Exception as e:
            print(f"[DISCOVERY ERROR] {url}: {e}")

# dedupe
seen = set()
videos = []

for v in video_entries:

    vid = v.get("id")

    if not vid:
        continue

    if vid in seen:
        continue

    seen.add(vid)
    videos.append(v)

print(f"Found {len(videos)} videos")


# ============================================================
# DOWNLOAD FUNCTION
# ============================================================

def download_video(video):

    vid = video["id"]
    title = video.get("title", vid)

    out_mp3 = DOWNLOAD_DIR / f"{vid}.mp3"

    if out_mp3.exists():
        return out_mp3, video

    print(f"[DOWNLOAD] {title}")

    try:
        with YoutubeDL(YDL_OPTS) as ydl:
            ydl.download([video["webpage_url"]])

    except Exception as e:
        print(f"[DOWNLOAD ERROR] {title}: {e}")
        raise

    return out_mp3, video


# ============================================================
# PARALLEL DOWNLOAD BATCH
# ============================================================

def download_batch(batch):

    results = []

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:

        futures = [
            ex.submit(download_video, v)
            for v in batch
        ]

        for f in futures:
            try:
                results.append(f.result())
            except Exception as e:
                print(f"[BATCH DOWNLOAD ERROR] {e}")

    return results


# ============================================================
# TRANSCRIBE BATCH
# ============================================================

def transcribe_batch(batch_items):

    print("\n" + "=" * 70)
    print(f"TRANSCRIBING BATCH ({len(batch_items)} videos)")
    print("=" * 70)

    start = time.time()

    for audio_path, video in batch_items:

        vid = video["id"]
        title = video.get("title", vid)

        out_txt = TRANSCRIPT_DIR / f"{vid}.txt"
        meta_json = META_DIR / f"{vid}.json"

        # resume skip
        if manifest.get(vid) == "done" or out_txt.exists():
            manifest[vid] = "done"
            continue

        print(f"[GPU] {title}")

        try:

            result = model.transcribe(
                str(audio_path),
                fp16=(DEVICE == "cuda"),
                verbose=False,

                # better for YouTube speech
                condition_on_previous_text=True,
                temperature=0.0,

                # helps with rambling videos
                compression_ratio_threshold=2.4,
                logprob_threshold=-1.0,
                no_speech_threshold=0.5,
            )

            text = result["text"].strip()

            # save transcript
            out_txt.write_text(
                text,
                encoding="utf-8"
            )

            # save metadata
            metadata = {
                "id": vid,
                "title": title,
                "channel": video.get("uploader"),
                "upload_date": video.get("upload_date"),
                "duration": video.get("duration"),
                "webpage_url": video.get("webpage_url"),
            }

            meta_json.write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8"
            )

            manifest[vid] = "done"
            save_manifest()

        except Exception as e:

            manifest[vid] = f"error: {str(e)}"
            save_manifest()

            print(f"[ERROR] {title}: {e}")

    print(f"Batch complete in {time.time() - start:.2f}s")


# ============================================================
# BUILD WORKLIST
# ============================================================

todo = []

for video in videos:

    vid = video["id"]

    if manifest.get(vid) == "done":
        continue

    todo.append(video)

print(f"Pending videos: {len(todo)}")


# ============================================================
# MAIN LOOP
# ============================================================

for i in range(0, len(todo), BATCH_SIZE):

    batch = todo[i:i + BATCH_SIZE]

    print("\n" + "#" * 70)
    print(f"BATCH {i // BATCH_SIZE + 1}")
    print("#" * 70)

    # 1. parallel download
    batch_items = download_batch(batch)

    # 2. GPU transcription
    transcribe_batch(batch_items)

print("\nALL DONE")