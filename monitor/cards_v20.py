"""v20 MoLab live cards (CPU box): recovered bilingual 9.7M + Nepali-only 250 KB / 100 KB students, evidence, plan.
Every card re-renders on the 20 s refresh, embeds playable audio (mp3 data-URIs cached by path+mtime+size), is read-only and never raises."""
import base64, glob, hashlib, html, json, os, subprocess, time

W = "/work"
V20 = f"{W}/v20"
V18 = f"{W}/v18"
LOGS = f"{W}/tts/logs"
_CACHE = {}

CSS = """<style>
.k20{font-family:system-ui,-apple-system,sans-serif;font-size:14px;color:#1f2937}
.k20 h3{margin:.2em 0 .5em;font-size:17px}
.k20 table{border-collapse:collapse;width:100%}
.k20 td,.k20 th{border-bottom:1px solid #e5e7eb;padding:5px 8px;text-align:left;vertical-align:middle}
.k20 th{background:#f9fafb;font-weight:600}
.k20 .mut{color:#6b7280;font-size:13px}
.k20 .pill{display:inline-block;padding:2px 8px;border-radius:999px;background:#f3f4f6;margin-right:5px;font-size:12px}
.k20 .run{background:#dcfce7;color:#065f46;font-weight:600}
.k20 .good{color:#047857;font-weight:600}.k20 .bad{color:#b91c1c;font-weight:600}
.k20 audio{height:30px;width:210px}
.k20 pre{background:#f9fafb;padding:8px;border-radius:6px;font-size:12px;overflow:auto;max-height:220px}
</style>"""


def _j(p, d=None):
    try:
        return json.load(open(p, encoding="utf8"))
    except Exception:
        return d if d is not None else {}


def _sh(c, t=6):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception:
        return ""


def _audio(path):
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
        if key not in _CACHE:
            _CACHE[key] = base64.b64encode(open(path, "rb").read()).decode()
        return f"<audio controls preload='none' src='data:audio/mpeg;base64,{_CACHE[key]}'></audio>"
    except Exception:
        return "<span class='mut'>n/a</span>"


def header():
    up = _sh("cut -d' ' -f1 /proc/uptime")
    mem = _sh("free -g | awk '/Mem/{print $3\"/\"$2\" GB\"}'")
    load = _sh("cut -d' ' -f1-3 /proc/loadavg")
    try:
        hb = time.time() - os.path.getmtime(f"{LOGS}/heartbeat.txt")
    except Exception:
        hb = -1
    trainers = _sh("pgrep -af 'train_|distill|kd_' | grep -v pgrep | wc -l")
    return CSS + (f"<div class='k20'><h3>Sakhiya v20 · live board</h3>"
                  f"<span class='pill run'>CPU box alive</span><span class='pill'>RAM {html.escape(mem)}</span><span class='pill'>load {html.escape(load)}</span>"
                  f"<span class='pill'>uptime {float(up or 0) / 3600:.2f} h</span>"
                  f"<span class='pill {'run' if 0 <= hb < 120 else ''}'>idle-guard heartbeat {int(hb) if hb >= 0 else '-'} s ago</span>"
                  f"<span class='pill'>training procs {html.escape(trainers or '0')}</span>"
                  f"<span class='pill'>{time.strftime('%H:%M:%S')}</span></div>")


def card_models():
    rep = _j(f"{V20}/report.json")
    M = rep.get("models", {})
    wer = rep.get("wer", {})
    rows = ""
    spec = [("bi", "Sakhiya-Bi (EN+NE, one voice)", "9,710,987", "81 symbols (NE 61 + EN 18), voices Rasa-F / Sagar / Sakhiya"),
            ("n250", "Sakhiya-250KB (Nepali only)", "152,038", "NE 61 symbols, 3 voices, distilled online from the teacher"),
            ("f100", "Sakhiya-100KB (Nepali only)", "38,158", "NE 61 symbols, 3 voices, distilled online from the teacher")]
    for k, name, params, note in spec:
        m = M.get(k, {})
        b = m.get("bytes", 0)
        lim = {"n250": 250000, "f100": 100000}.get(k)
        okb = (f"<span class='good'>{b:,} B &lt; {lim:,}</span>" if lim and b and b < lim else f"{b:,} B")
        rows += f"<tr><td><b>{html.escape(name)}</b></td><td>{params}</td><td>{okb}</td><td>{m.get('rtf_1thread_incl_postproc', '-')}</td><td>{html.escape(note)}</td></tr>"
    wrows = "".join(f"<tr><td>{html.escape({'2': 'Sakhiya', '1': 'Sagar', '0': 'Rasa-F'}.get(k, k))}</td><td><b>{v['en_wer'] * 100:.1f}%</b></td><td>{v['n']}</td><td class='mut'>{html.escape(v['example'][1])}</td></tr>" for k, v in sorted(wer.items(), reverse=True))
    return CSS + f"""<div class='k20'><h3>Models (INT8 ONNX, exactly what browsers / phones run)</h3>
<table><tr><th>Model</th><th>Params</th><th>Size</th><th>RTF (1 thread, incl. post)</th><th>Notes</th></tr>{rows}</table>
<h3 style='margin-top:14px'>English intelligibility of the INT8 bilingual graph (Whisper-small.en, raw output)</h3>
<table><tr><th>Voice</th><th>English WER</th><th>sentences</th><th>sample transcript</th></tr>{wrows}</table>
<div class='mut'>Report: {html.escape(rep.get('time', 'pending'))} · source: GitHub release <code>v18-ckpt</code> (NikitHamal/tts) · tests/bench: <code>scripts/v20_bench.py</code></div></div>"""


def card_identity():
    d = _j(f"{V18}/spk_sim_t13_final.json")
    rows = ""
    for k, v in sorted(d.get("voices", {}).items()):
        rows += (f"<tr><td>{html.escape(k)}</td><td><b>{v.get('own_cos')}</b></td><td>{v.get('best_other_cos')}</td>"
                 f"<td><span class='{'bad' if v.get('margin', 0) < 0 else 'good'}'>{v.get('margin', 0):+}</span></td><td>{html.escape(str(v.get('nearest_other')))}</td></tr>")
    return CSS + f"""<div class='k20'><h3>Same voice in English and Nepali? (WavLM x-vector vs real-voice centroids, release v18-ckpt)</h3>
<table><tr><th>Voice : kind</th><th>own cos</th><th>best other</th><th>margin</th><th>nearest other</th></tr>{rows}</table>
<div class='mut'>Real Sakhiya vs Rasa-F centroids are cos 0.988 (near twins), so a small positive margin is the honest ceiling. Gate: own cos &gt;= 0.90.</div></div>"""


def card_listen():
    rep = _j(f"{V20}/report.json")
    clips = rep.get("clips", [])
    names = {2: "Sakhiya", 1: "Sagar", 0: "Rasa-F"}
    out = ""
    for key, title in (("bi", "Sakhiya-Bi · English + Nepali + code-switching"), ("n250", "Sakhiya-250KB · Nepali"), ("f100", "Sakhiya-100KB · Nepali")):
        rows = ""
        sel = [c for c in clips if c["model"] == key and (key == "bi" or c["voice"] in (2, 1))]
        if key == "bi":
            sel = [c for c in sel if c["voice"] == 2 or c["set"] != "ne"]
        for c in sel[:14]:
            mp3 = V20 + "/mp3/" + c["id"] + ".mp3"
            rows += (f"<tr><td>{names.get(c['voice'])}</td><td>{html.escape(c['set'])}</td><td>{html.escape(c['text'][:86])}</td>"
                     f"<td>{_audio(mp3)}</td><td>{c['sec']} s</td></tr>")
        out += f"<h3 style='margin-top:12px'>{html.escape(title)}</h3><table><tr><th>Voice</th><th>Set</th><th>Text</th><th>Audio</th><th>Len</th></tr>{rows}</table>"
    return CSS + f"<div class='k20'>{out or '<span class=mut>bench not finished yet</span>'}</div>"


def card_jobs():
    rows = ""
    for f in sorted(glob.glob(f"{LOGS}/*.log"), key=os.path.getmtime, reverse=True)[:6]:
        tail = _sh(f"tail -n 4 '{f}' | cut -c1-220", 3)
        age = int(time.time() - os.path.getmtime(f))
        rows += f"<tr><td><code>{html.escape(os.path.basename(f))}</code><br><span class='mut'>{age}s ago</span></td><td><pre>{html.escape(tail)}</pre></td></tr>"
    return CSS + f"<div class='k20'><h3>Jobs &amp; logs (live)</h3><table><tr><th>Log</th><th>Tail</th></tr>{rows}</table></div>"


PLAN = [
    ("DONE", "Recovered from release v18-ckpt: bilingual 9.7M teacher (INT8 10.1 MB), 250 KB and 100 KB Nepali students; shipped in docs/tiers.json; browser bilingual G2P = Python (10/10 parity)."),
    ("NEXT-GPU", "English-only 9.7M: fine-tune the bilingual teacher on English data only with the speaker-identity guard on, then compare to bilingual; Nepali-only 9.7M = v2b (already shipped)."),
    ("NEXT-GPU", "Nepali-only 250 KB / 100 KB: continue distillation to 40k+ steps from the *final* teacher with hard-sibilant / air losses; re-gate by ear."),
    ("NEXT-GPU", "Code-switch quality: add 5-10k mined English-inside-Nepali sentences, per-token language embedding, prosody carry-over across the switch."),
    ("NEXT-CPU", "Hold-out ear evals (UTMOS, CER via Whisper-ne), onnx size sweeps, Pareto of (bytes, quality) for 250 KB / 100 KB."),
]


def card_plan():
    rows = "".join(f"<tr><td><span class='pill {'run' if s == 'DONE' else ''}'>{s}</span></td><td>{html.escape(t)}</td></tr>" for s, t in PLAN)
    return CSS + f"<div class='k20'><h3>Roadmap</h3><table>{rows}</table></div>"


CELLS = {
    "tts_v20_head": '''
import sys as _sys, importlib.util as _iu, marimo as _mo
_s = _iu.spec_from_file_location("cards_v20", "/work/tts/repo/monitor/cards_v20.py"); k20 = _iu.module_from_spec(_s); _sys.modules["cards_v20"] = k20; _s.loader.exec_module(k20)
k20_refresh = _mo.ui.refresh(default_interval="20s", label="live (20 s)")
_mo.vstack([k20_refresh, _mo.Html(k20.header())])
''',
    "tts_v20_models": '''
import marimo as _mo
k20_refresh.value
_mo.Html(k20.card_models())
''',
    "tts_v20_identity": '''
import marimo as _mo
k20_refresh.value
_mo.Html(k20.card_identity())
''',
    "tts_v20_listen": '''
import marimo as _mo
k20_refresh.value
_mo.Html(k20.card_listen())
''',
    "tts_v20_jobs": '''
import marimo as _mo
k20_refresh.value
_mo.Html(k20.card_jobs())
''',
    "tts_v20_plan": '''
import marimo as _mo
_mo.Html(k20.card_plan())
''',
}


async def install():
    import marimo._code_mode as cm
    async with cm.get_context(skip_staleness_check=True) as ctx:
        by = {c.name: c.id for c in ctx.cells.values()}
        for c in list(ctx.cells.values()):
            if c.name not in CELLS:
                ctx.delete_cell(c.id)
        ids = {}
        for name, src in CELLS.items():
            if name in by:
                ids[name] = by[name]
                ctx.edit_cell(ids[name], src.strip(), hide_code=True)
            else:
                ids[name] = ctx.create_cell(src.strip(), name=name, hide_code=True)
        for name in CELLS:
            ctx.run_cell(ids[name])
        print("INSTALLED_V20_CARDS", len(CELLS))
