#!/usr/bin/env python3
"""NEBians News — real-media preparation (logos & real event/entity photos).

  python3 news/prep_media.py news/projects/ep02

media.json:
  {"commons": {"key": "File:Name.svg" | {"file": "File:Name.jpg", "logo": true}},
   "wiki":    {"key": ["Wikipedia title", "fallback title"]},
   "photo":   {"key": {"url": "...", "credit": "..."}},
   "og":      {"key": {"page": "https://article", "credit": "..."}},
   "audio":   {"key": {"commons": "File:Name.oga", "a": 0, "b": 4}}}
"""
import json, os, re, shutil, subprocess, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "NEBiansNewsBot/2.0 (https://github.com/NikitHamal/Sakhiya; sakhiya@example.com)"}
OK_LIC = ("cc0", "public domain", "pd", "cc by", "cc-by", "cc by-sa", "cc-by-sa", "attribution", "us government", "nasa", "esa", "pexels", "gfdl", "free art", "trademarked")
BUA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Referer": "https://commons.wikimedia.org/"}


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p and "namida" not in p.lower():
        return p
    import glob
    for pat in [
        r"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe",
        r"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe",
    ]:
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    return p or "ffmpeg"


FFMPEG = find_ffmpeg()


def http(url, timeout=60, ua=None):
    import time
    for k in range(6):
        try:
            time.sleep(0.6)
            return urllib.request.urlopen(urllib.request.Request(url, headers=ua or UA), timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code not in (403, 429, 503) or k == 5:
                raise
            time.sleep(3 + 4 * k)


def jget(url):
    return json.loads(http(url))


def commons_image(title, force_logo=None):
    r = jget("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(
        action="query", titles=title, prop="imageinfo", iiprop="url|extmetadata", iiurlwidth=1600, format="json", redirects=1
    )))
    pg = next(iter(r["query"]["pages"].values()))
    if "imageinfo" not in pg:
        return None
    ii = pg["imageinfo"][0]
    meta = ii.get("extmetadata", {})
    lic = re.sub("<[^>]+>", "", meta.get("LicenseShortName", {}).get("value", "")).strip()
    art = re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()[:40]
    is_svg = title.lower().endswith(".svg")
    is_logo = force_logo if force_logo is not None else is_svg
    if not is_logo and lic and not any(k in lic.lower() for k in OK_LIC):
        return None
    url = ii.get("thumburl") if is_svg else (ii.get("thumburl") or ii.get("url"))
    if is_logo:
        credit = f"Logo: Wikimedia Commons"
    else:
        credit = f"Image: {art or 'Wikimedia Commons'} / Wikimedia Commons ({lic or 'free licence'})"
    return url, credit, is_svg or is_logo


def wiki_image(titles):
    for t in titles:
        try:
            r = jget("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(dict(
                action="query", prop="pageimages", titles=t, pithumbsize=1920, piprop="thumbnail|name", format="json", redirects=1
            )))
            pg = next(iter(r["query"]["pages"].values()))
            th = pg.get("thumbnail")
            name = pg.get("pageimage")
            if not th:
                continue
            info = jget("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(
                action="query", titles="File:" + name, prop="imageinfo", iiprop="extmetadata", format="json"
            )))
            meta = next(iter(info["query"]["pages"].values()))["imageinfo"][0]["extmetadata"]
            lic = re.sub("<[^>]+>", "", meta.get("LicenseShortName", {}).get("value", ""))
            art = re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()[:40]
            if lic and not any(k in lic.lower() for k in OK_LIC):
                continue
            return th["source"], f"Image: {art or 'Wikimedia Commons'} / Wikimedia Commons ({lic or 'free licence'})", name.lower().endswith(".svg")
        except Exception as e:
            print("wiki fail", t, str(e)[:80])
    return None


def commons_audio(title):
    r = jget("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(
        action="query", titles=title, prop="imageinfo", iiprop="url|extmetadata", format="json"
    )))
    ii = next(iter(r["query"]["pages"].values()))["imageinfo"][0]
    meta = ii["extmetadata"]
    lic = re.sub("<[^>]+>", "", meta.get("LicenseShortName", {}).get("value", ""))
    art = re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()[:40]
    assert (not lic) or any(k in lic.lower() for k in OK_LIC), "licence not allowed: " + lic
    return ii["url"], f"Audio: {art or 'Wikimedia Commons'} / Wikimedia Commons ({lic})"


def fetch_still(key, url, B, a, keep_png=False):
    ext = "png" if keep_png else "jpg"
    d = f"{B}/assets/{key}.{ext}"
    raw = f"{B}/assets/{key}.raw"
    open(raw, "wb").write(http(url, 90, BUA))
    if keep_png:
        subprocess.check_call([FFMPEG, "-y", "-loglevel", "error", "-i", raw, "-vf", "scale='min(1600,iw)':-2:flags=lanczos", d])
    else:
        subprocess.check_call([FFMPEG, "-y", "-loglevel", "error", "-i", raw, "-vf", "scale='min(1920,iw)':-2:flags=lanczos", "-q:v", "2", d])
    os.remove(raw)
    return {"url": f"assets/{key}.{ext}"} | a


def og_image(page):
    html = http(page, 40, BUA).decode("utf-8", "ignore")
    m = re.search(r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)', html) or re.search(r'content=["\']([^"\']+)["\'][^>]+property=["\']og:image', html)
    return m.group(1).replace("&amp;", "&") if m else None


def main(proj):
    B = proj + "/build"
    os.makedirs(B + "/assets", exist_ok=True)
    M = json.load(open(proj + "/media.json", encoding="utf-8"))
    assets = {"neb": {"url": "neb-logo.png"}}
    sources = {}
    credits = {}
    fails = []

    def job(kind, key, spec):
        cj = f"{B}/assets/{key}.meta.json"
        if os.path.exists(cj):
            m = json.load(open(cj, encoding="utf-8"))
            if os.path.exists(f"{B}/{m['a']['url']}"):
                return key, m["a"], m["credit"]
        r_ = job_(kind, key, spec)
        if r_[1]:
            json.dump({"a": r_[1], "credit": r_[2]}, open(cj, "w", encoding="utf-8"), ensure_ascii=False)
        return r_

    def job_(kind, key, spec):
        try:
            if kind == "commons":
                title = spec["file"] if isinstance(spec, dict) else spec
                force_logo = spec.get("logo") if isinstance(spec, dict) else None
                r = commons_image(title, force_logo=force_logo)
                if not r:
                    raise RuntimeError("commons missing/disallowed")
                url, credit, is_logo = r
                a = fetch_still(key, url, B, {"credit": credit, "seed": len(key), **({"logo": True} if is_logo else {})}, keep_png=is_logo)
                return key, a, credit
            if kind == "wiki":
                r = wiki_image(spec if isinstance(spec, list) else [spec])
                if not r:
                    raise RuntimeError("no free image")
                url, credit, logo = r
                a = fetch_still(key, url, B, {"credit": credit, "seed": len(key), **({"logo": True} if logo else {})}, keep_png=logo)
                return key, a, credit
            if kind == "photo":
                is_logo = bool(spec.get("logo"))
                a = fetch_still(key, spec["url"], B, {"credit": spec["credit"], "seed": len(key), **({"logo": True} if is_logo else {})}, keep_png=is_logo)
                return key, a, spec["credit"]
            if kind == "og":
                u = og_image(spec["page"])
                assert u, "no og:image"
                a = fetch_still(key, u, B, {"credit": spec["credit"], "seed": len(key)})
                return key, a, spec["credit"]
        except Exception as e:
            fails.append((kind, key, str(e)[:120]))
            return key, None, None

    jobs = [(k, key, spec) for k in ("commons", "wiki", "photo", "og") for key, spec in M.get(k, {}).items()]
    with ThreadPoolExecutor(int(os.environ.get("PREP_THREADS", 1))) as ex:
        for key, a, credit in ex.map(lambda j: job(*j), jobs):
            if a:
                assets[key] = a
                credits[credit] = 1
                print("ok", key, flush=True)

    for key, spec in M.get("audio", {}).items():
        try:
            url, credit = commons_audio(spec["commons"])
            raw = f"{B}/assets/{key}.src"
            open(raw, "wb").write(http(url, 90, BUA))
            wav = f"{B}/assets/{key}.wav"
            subprocess.check_call([FFMPEG, "-y", "-loglevel", "error", "-i", raw, "-ac", "1", "-ar", "48000", wav])
            os.remove(raw)
            sources[key] = {"file": f"assets/{key}.wav", "a": spec.get("a", 0), **({"b": spec["b"]} if "b" in spec else {})}
            credits[credit] = 1
            print("ok audio", key)
        except Exception as e:
            fails.append(("audio", key, str(e)[:120]))

    json.dump(assets, open(proj + "/assets.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(sources, open(B + "/sources.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(sorted(credits), open(B + "/credits_full.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    groups = {}
    for cr in credits:
        m = re.match(r"^(Image|Audio|Video|Photo|Logo): (.*?)(?: / (Wikimedia Commons|Pexels|NASA|ESA))?(?: \((.*)\))?$", cr)
        if not m:
            groups.setdefault("Sources", set()).add(cr)
            continue
        name = re.sub(r"\(.*?\)", "", m.group(2).split("|")[0]).strip(" ,;/") or "contributor"
        grp = (m.group(3) or m.group(1)) + (" (audio)" if m.group(1) == "Audio" else "")
        groups.setdefault(grp, set()).add(name[:34])
    json.dump([f"{k}: " + ", ".join(sorted(v)) for k, v in sorted(groups.items())], open(B + "/credits.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("assets:", len(assets), "| audio:", len(sources), "| FAILED:", fails)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
