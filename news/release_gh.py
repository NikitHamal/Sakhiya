#!/usr/bin/env python3
"""Cross-platform NEBians News GitHub Release uploader using `gh` CLI.

  python news/release_gh.py ep02 [--publish] [--tag news-ep02]
"""
import argparse, glob, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p and "namida" not in p.lower():
        return p
    for pat in [
        r"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe",
        r"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe",
    ]:
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    return p or "ffmpeg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ep", help="e.g. ep02")
    ap.add_argument("--publish", action="store_true", help="Publish release (default: draft unless updating published tag)")
    ap.add_argument("--tag", help="Override tag name (default: news-<ep>)")
    ap.add_argument("--repo", default="NikitHamal/Sakhiya")
    a = ap.parse_args()

    ep = a.ep
    num = int(ep.lstrip("ep"))
    P = os.path.join(HERE, "projects", ep)
    B = os.path.join(P, "build")
    O = os.path.join(P, "out")
    tag = a.tag or f"news-{ep}"
    ff = find_ffmpeg()

    mp4 = os.path.join(O, f"nebians-news-{ep}.mp4")
    assert os.path.exists(mp4), f"Missing {mp4}"
    sz = os.path.getsize(mp4)
    assert sz <= 80_000_000, f"{mp4} is {sz/1e6:.1f} MB (> 80 MB limit)"

    mp3 = os.path.join(O, "sakhiya-voice-only.mp3")
    poster = os.path.join(O, "poster.jpg")
    subprocess.check_call([ff, "-y", "-loglevel", "error", "-i", os.path.join(B, "mix.wav"), "-c:a", "libmp3lame", "-b:a", "160k", mp3])
    subprocess.check_call([ff, "-y", "-loglevel", "error", "-ss", "4.5", "-i", mp4, "-frames:v", "1", "-q:v", "2", poster])

    srt = os.path.join(O, f"nebians-news-{ep}.srt")
    chap = os.path.join(O, "chapters.txt")
    cred = os.path.join(O, "credits_full.json")
    scr = os.path.join(O, "script.json")
    shutil.copyfile(os.path.join(B, "subtitles.srt"), srt)
    shutil.copyfile(os.path.join(B, "chapters.txt"), chap)
    cred_src = os.path.join(B, "credits_full.json")
    if not os.path.exists(cred_src):
        cred_src = os.path.join(B, "credits.json")
    if os.path.exists(cred_src):
        shutil.copyfile(cred_src, cred)
    shutil.copyfile(os.path.join(P, "script.json"), scr)

    tl = json.load(open(os.path.join(B, "timeline.json"), encoding="utf-8"))
    dur_s = float(tl["total"])
    dur_str = f"{int(dur_s // 60)}:{int(dur_s % 60):02d}"
    notes = (
        f"NEBians News, Episode {num} (Friday weekly recap — Material 3 Expressive overhaul). "
        f"Runtime {dur_str} (1080p30, {sz/1e6:.1f} MB H.264 High), clear Sakhiya New v2b FP16 voice (-15.5 LUFS), "
        f"synced bilingual captions, official company/model logos and real photos."
    )
    if not a.publish:
        notes += " DRAFT: not published."

    assets = [mp4, srt, chap, mp3, poster, cred, scr]
    # Check if tag/release already exists
    chk = subprocess.run(["gh", "release", "view", tag, "-R", a.repo], capture_output=True, text=True)
    if chk.returncode == 0:
        subprocess.run(["gh", "release", "delete", tag, "-R", a.repo, "--yes", "--cleanup-tag"], check=False)

    cmd = ["gh", "release", "create", tag, *assets, "-R", a.repo, "-t", f"NEBians News Ep.{num}" + ("" if a.publish else " (draft)"), "-n", notes]
    if not a.publish:
        cmd.append("--draft")
    subprocess.check_call(cmd)
    print("Released", tag, f"({sz/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
