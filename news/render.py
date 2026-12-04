#!/usr/bin/env python3
"""NEBians News renderer — deterministic canvas frames in headless Chrome, Windows + Linux compatible.

  python news/render.py PROJECT --preview 5,40,90 [--out sheet.jpg]
  python news/render.py PROJECT [--fps 30] [--workers 8] [--name nebians-news-ep02.mp4] [--target-mb 65]
"""
import base64, glob, json, math, os, shutil, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_fonts():
    for d in [
        os.environ.get("STUDIO_FONTS", ""),
        os.path.join(HERE, "build", "fonts", "node_modules", "@fontsource"),
        "/work/video/fonts/node_modules/@fontsource",
        "/tmp/studio_fonts/node_modules/@fontsource",
    ]:
        if d and os.path.isdir(d):
            return d
    return ""


def _find_ffmpeg():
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


FONTS = _find_fonts()
FFMPEG = _find_ffmpeg()
PROJ = B = WEB = OUT = None
SEG_S = 20
VW, VH = 1920, 1080


def prep():
    shutil.rmtree(WEB, ignore_errors=True)
    os.makedirs(WEB + "/fonts", exist_ok=True)
    for f in os.listdir(HERE + "/web"):
        shutil.copy(f"{HERE}/web/{f}", WEB + "/" + f)
    shutil.move(WEB + "/scenes.js", WEB + "/project.js")
    for pkg in ("poppins", "noto-sans-devanagari"):
        d = f"{FONTS}/{pkg}/files"
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith("-normal.woff2") and any(f"-{w}-" in f for w in (400, 500, 600, 700)) and (f.startswith("poppins-latin-") or f.startswith("noto-sans-devanagari-devanagari-")):
                shutil.copy(f"{d}/{f}", WEB + "/fonts/" + f)
    dst_assets = WEB + "/assets"
    try:
        os.symlink(B + "/assets", dst_assets)
    except OSError:
        shutil.copytree(B + "/assets", dst_assets, dirs_exist_ok=True)
    assets = json.load(open(PROJ + "/assets.json", encoding="utf-8")) if os.path.exists(PROJ + "/assets.json") else {}
    open(WEB + "/data.js", "w", encoding="utf-8").write(
        "window.TL=" + open(B + "/timeline.json", encoding="utf-8").read() + ";window.ASSETS=" + json.dumps(assets, ensure_ascii=False) + ";"
    )


def _launch_browser(p):
    args = ["--allow-file-access-from-files", "--disable-gpu", "--font-render-hinting=none"]
    for kw in (dict(args=args), dict(channel="chrome", args=args), dict(channel="msedge", args=args)):
        try:
            return p.chromium.launch(**kw)
        except Exception:
            continue
    return p.chromium.launch(args=args)


def work(args):
    frames, dst, q, web_dir, vw, vh = args
    from playwright.sync_api import sync_playwright
    errs = []
    url = "file:///" + web_dir.replace("\\", "/").lstrip("/") + "/index.html"
    with sync_playwright() as p:
        br = _launch_browser(p)
        pg = br.new_page(viewport={"width": vw, "height": vh})
        pg.set_default_timeout(300000)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.goto(url)
        pg.evaluate("window.ready")
        for b0 in range(0, len(frames), 6):
            batch = frames[b0:b0 + 6]
            urls = pg.evaluate(
                "async ([ts,q]) => { const cv = document.getElementById('cv'), out = []; for (const t of ts) { await window.prefetch(t); window.render(t); out.push(cv.toDataURL('image/jpeg', q)); } return out; }",
                [[t for _, t in batch], q],
            )
            for (n, _), u in zip(batch, urls):
                open(f"{dst}/{n:05d}.jpg", "wb").write(base64.b64decode(u.split(",", 1)[1]))
        br.close()
    return list(dict.fromkeys(e[:200] for e in errs))[:3]


def encode_delivery(master_mp4, mix_wav, out_mp4, dur, target_mb=64, abr_k=128):
    target_bytes = int(target_mb * 1_000_000)
    vbr_k = max(350, int((target_bytes * 8 / dur / 1000 * 0.96) - abr_k))
    vf = "scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p"
    ct = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    tmp = os.path.dirname(out_mp4)
    passlog = os.path.join(tmp, ".x264pass")
    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    base_cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", master_mp4, "-an", "-vf", vf, "-r", "30", "-c:v", "libx264", "-preset", "slow", "-tune", "animation", "-profile:v", "high", "-b:v", f"{vbr_k}k", "-maxrate", f"{int(vbr_k*1.45)}k", "-bufsize", f"{int(vbr_k*2)}k", "-g", "240"] + ct
    print(f"2-pass H.264 encode: dur={dur:.1f}s target={target_mb}MB vbr={vbr_k}k abr={abr_k}k", flush=True)
    subprocess.check_call(base_cmd + ["-pass", "1", "-passlogfile", passlog, "-f", "null", null_sink])
    v_only = out_mp4 + ".vtmp.mp4"
    subprocess.check_call(base_cmd + ["-pass", "2", "-passlogfile", passlog, v_only])
    subprocess.check_call([FFMPEG, "-y", "-loglevel", "error", "-i", v_only, "-i", mix_wav, "-c:v", "copy", "-c:a", "aac", "-b:a", f"{abr_k}k", "-ar", "48000", "-ac", "2", "-shortest", "-movflags", "+faststart", out_mp4])
    for p in glob.glob(passlog + "*") + [v_only]:
        if os.path.exists(p):
            os.remove(p)


def main():
    global PROJ, B, WEB, OUT, VW, VH
    a = sys.argv[1:]
    arg = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    PROJ = os.path.abspath(a[0])
    B = PROJ + "/build"
    WEB = B + "/web"
    OUT = PROJ + "/out"
    FPS = int(arg("--fps", 30))
    wk = int(arg("--workers", 8 if os.name == "nt" else 12))
    target_mb = float(arg("--target-mb", 64))
    prep()
    tl = json.load(open(B + "/timeline.json", encoding="utf-8"))
    VW, VH = tl.get("w", 1920), tl.get("h", 1080)

    if "--preview" in a:
        ts = [float(x) for x in arg("--preview").split(",")]
        d = B + "/prev"
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        with Pool(min(len(ts), wk)) as p:
            errs = p.map(work, [([(i, t)], d, .93, WEB, VW, VH) for i, t in enumerate(ts)])
        print("errors:", [e for e in errs if e][:3])
        from PIL import Image
        cols = 2 if len(ts) <= 4 else 3
        w, h = (960, 540) if cols == 2 else (640, 360)
        rows = math.ceil(len(ts) / cols)
        sh = Image.new("RGB", (cols * w, rows * h))
        for i in range(len(ts)):
            sh.paste(Image.open(f"{d}/{i:05d}.jpg").resize((w, h)), ((i % cols) * w, (i // cols) * h))
        sh.save(arg("--out", B + "/preview.jpg"), quality=86)
        return

    SEG = SEG_S * FPS
    n = int(tl["total"] * FPS)
    S = B + f"/segs{FPS}"
    os.makedirs(S, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    name = arg("--name", "nebians-news-ep02.mp4")
    nice = [] if os.name == "nt" else ["nice", "-n", arg("--nice", "10")]

    for s in range(math.ceil(n / SEG)):
        path = f"{S}/seg_{s:03d}.mp4"
        if os.path.exists(path) and os.path.getsize(path) > 5000:
            continue
        fr = B + "/frames"
        shutil.rmtree(fr, ignore_errors=True)
        os.makedirs(fr)
        a0, a1 = s * SEG, min(n, (s + 1) * SEG)
        errs = []
        for attempt in range(4):
            todo = [(i - a0, round(i / FPS, 4)) for i in range(a0, a1) if not os.path.exists(f"{fr}/{i - a0:05d}.jpg")]
            if not todo:
                break
            chunks = [c_ for c_ in (todo[k::wk] for k in range(wk)) if c_]
            with Pool(len(chunks)) as p:
                errs = p.map(work, [(c_, fr, .95, WEB, VW, VH) for c_ in chunks])
        assert len(os.listdir(fr)) == a1 - a0, f"segment {s}: missing frames"
        tmp_p = path + ".tmp.mp4"
        if os.path.exists(tmp_p):
            os.remove(tmp_p)
        cmd = nice + [FFMPEG, "-y", "-loglevel", "warning", "-framerate", str(FPS), "-i", fr + "/%05d.jpg", "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p", "-g", str(FPS * 2), "-r", str(FPS), "-threads", "4", tmp_p]
        try:
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError:
            time.sleep(1.5)
            subprocess.check_call(cmd)
        os.replace(tmp_p, path)
        print("seg", s + 1, "/", math.ceil(n / SEG), round(time.time() - t0), "s errors:", [e for e in errs if e][:1], flush=True)

    open(S + "/list.txt", "w", encoding="utf-8").write("".join(f"file '{S}/seg_{s:03d}.mp4'\n".replace("\\", "/") for s in range(math.ceil(n / SEG))))
    master_mp4 = OUT + "/master-" + name
    subprocess.check_call([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", S + "/list.txt", "-c:v", "copy", master_mp4])
    out_mp4 = OUT + "/" + name
    encode_delivery(master_mp4, B + "/mix.wav", out_mp4, float(tl["total"]), target_mb=target_mb, abr_k=128)
    print("done", name, round(os.path.getsize(out_mp4) / 1e6, 2), "MB in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
