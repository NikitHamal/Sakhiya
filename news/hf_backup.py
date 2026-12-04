#!/usr/bin/env python3
"""NEBians News — Hugging Face backup daemon (every 15 minutes, NEVER faster: HF answers 429 below that).

  setsid nohup python3 news/hf_backup.py news/projects/ep02 nebians_news_ep02 > /work/logs/hf_backup.log 2>&1 < /dev/null &

Uploads small, valuable state to  NikitHamal/sakhiya-v1-train/<folder>/ : script, manifests, timeline, reports, subtitles, chapters, credits,
a 160 kbps MP3 of the programme audio (not the 200 MB WAVs), finished video segments and the final MP4 when present.
Token: /tmp/hf_token (never in git).   --once uploads one time and exits.
"""
import os, subprocess, sys, time
from huggingface_hub import HfApi
REPO = "NikitHamal/sakhiya-v1-train"


def push(proj, folder, api):
    B = proj + "/build"
    if os.path.exists(B + "/mix.wav"):
        mp3 = B + "/programme.mp3"
        if not os.path.exists(mp3) or os.path.getmtime(mp3) < os.path.getmtime(B + "/mix.wav"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", B + "/mix.wav", "-c:a", "libmp3lame", "-b:a", "160k", mp3])
    pats = ["script.json", "media.json", "assets.json", "SOURCES.md", "build/timeline.json", "build/audio_report.json", "build/subtitles.srt", "build/chapters.txt",
            "build/credits*.json", "build/sources.json", "build/programme.mp3", "build/segs30/*.mp4", "out/*.mp4", "out/*.srt", "out/*.jpg", "preview_sheet.jpg"]
    api.upload_folder(folder_path=proj, repo_id=REPO, path_in_repo=folder, allow_patterns=pats, commit_message=f"{folder} backup {time.strftime('%H:%M:%S')}")
    print(time.strftime("%H:%M:%S"), "uploaded", folder, flush=True)


if __name__ == "__main__":
    proj, folder = os.path.abspath(sys.argv[1]), sys.argv[2]
    api = HfApi(token=open("/tmp/hf_token").read().strip())
    while True:
        try: push(proj, folder, api)
        except Exception as e: print("backup error", str(e)[:200], flush=True)
        if "--once" in sys.argv: break
        time.sleep(900)
