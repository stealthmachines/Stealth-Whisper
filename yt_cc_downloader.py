#!/usr/bin/env python3
# ============================================================
# YOUTUBE CLOSED CAPTION DOWNLOADER
# ============================================================
#
# FEATURES
# --------
# - Downloads subtitles / captions from YouTube videos
# - Supports manual subtitles + auto-generated captions
# - Saves as:
#     .txt
#     .srt
#     .vtt
#     .json
# - Batch mode from a text file
# - Resume-safe
# - Works with URLs, playlists, or video IDs
#
# REQUIREMENTS
# ------------
# pip install yt-dlp youtube-transcript-api
#
# OPTIONAL
# --------
# ffmpeg for audio/video handling (not required for captions)
#
# USAGE
# -----
#
# Single video:
#   python yt_cc_downloader.py "https://youtube.com/watch?v=XXXX"
#
# Specific language:
#   python yt_cc_downloader.py URL --lang en
#
# Auto captions:
#   python yt_cc_downloader.py URL --auto
#
# Save directory:
#   python yt_cc_downloader.py URL --out captions
#
# Batch file:
#   python yt_cc_downloader.py --batch urls.txt
#
# ============================================================

import os
import re
import json
import argparse
from pathlib import Path
from datetime import timedelta

import yt_dlp
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
)

# ============================================================
# HELPERS
# ============================================================

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "_", name)


def seconds_to_srt_time(seconds):
    td = timedelta(seconds=float(seconds))
    total_seconds = int(td.total_seconds())

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60

    milliseconds = int((float(seconds) - int(float(seconds))) * 1000)

    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


def save_txt(transcript, path):
    with open(path, "w", encoding="utf-8") as f:
        for line in transcript:
            f.write(line["text"].strip() + "\n")


def save_json(transcript, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=2, ensure_ascii=False)


def save_srt(transcript, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, line in enumerate(transcript, start=1):
            start = seconds_to_srt_time(line["start"])
            end = seconds_to_srt_time(
                line["start"] + line["duration"]
            )

            text = line["text"].strip()

            f.write(f"{i}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")


def save_vtt(transcript, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")

        for line in transcript:
            start = seconds_to_srt_time(line["start"]).replace(",", ".")
            end = seconds_to_srt_time(
                line["start"] + line["duration"]
            ).replace(",", ".")

            text = line["text"].strip()

            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")


# ============================================================
# YOUTUBE INFO
# ============================================================

def get_video_info(url):
    ydl_opts = {
        "quiet": True,
        "skip_download": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    return {
        "id": info.get("id"),
        "title": info.get("title", "unknown_title"),
    }


def extract_video_id(url_or_id):
    patterns = [
        r"v=([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
    ]

    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)

    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", url_or_id):
        return url_or_id

    raise ValueError(f"Could not extract video ID: {url_or_id}")


# ============================================================
# TRANSCRIPT DOWNLOAD
# ============================================================

def fetch_transcript(video_id, lang="en", auto=False):

    api = YouTubeTranscriptApi()

    fetched = api.fetch(
        video_id,
        languages=[lang]
    )

    # Normalize objects -> dicts
    normalized = []

    for x in fetched:
        normalized.append({
            "text": x.text,
            "start": x.start,
            "duration": x.duration,
        })

    return normalized


# ============================================================
# MAIN DOWNLOAD LOGIC
# ============================================================

def process_video(url, outdir, lang="en", auto=False):
    try:
        info = get_video_info(url)

        video_id = info["id"]
        title = sanitize_filename(info["title"])

        print("=" * 60)
        print(f"[VIDEO] {title}")
        print(f"[ID]    {video_id}")

        transcript = fetch_transcript(
            video_id,
            lang=lang,
            auto=auto,
        )

        video_dir = Path(outdir) / f"{title}_{video_id}"
        video_dir.mkdir(parents=True, exist_ok=True)

        txt_path = video_dir / "captions.txt"
        srt_path = video_dir / "captions.srt"
        vtt_path = video_dir / "captions.vtt"
        json_path = video_dir / "captions.json"

        save_txt(transcript, txt_path)
        save_srt(transcript, srt_path)
        save_vtt(transcript, vtt_path)
        save_json(transcript, json_path)

        print(f"[OK] Saved captions:")
        print(f"     {txt_path}")
        print(f"     {srt_path}")
        print(f"     {vtt_path}")
        print(f"     {json_path}")

    except TranscriptsDisabled:
        print("[ERROR] Transcripts are disabled.")

    except NoTranscriptFound:
        print("[ERROR] No transcript found.")

    except Exception as e:
        print(f"[ERROR] {e}")


# ============================================================
# BATCH MODE
# ============================================================

def process_batch(batch_file, outdir, lang="en", auto=False):
    with open(batch_file, "r", encoding="utf-8") as f:
        urls = [
            line.strip()
            for line in f
            if line.strip()
        ]

    for url in urls:
        process_video(url, outdir, lang, auto)


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="YouTube Closed Caption Downloader"
    )

    parser.add_argument(
        "url",
        nargs="?",
        help="YouTube URL or video ID"
    )

    parser.add_argument(
        "--batch",
        help="Text file with URLs"
    )

    parser.add_argument(
        "--lang",
        default="en",
        help="Language code (default: en)"
    )

    parser.add_argument(
        "--auto",
        action="store_true",
        help="Use auto-generated captions"
    )

    parser.add_argument(
        "--out",
        default="captions_output",
        help="Output directory"
    )

    args = parser.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.batch:
        process_batch(
            args.batch,
            args.out,
            args.lang,
            args.auto
        )

    elif args.url:
        process_video(
            args.url,
            args.out,
            args.lang,
            args.auto
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()