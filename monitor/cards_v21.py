"""v21 MoLab live cards (CPU box). Re-renders every 20 s, embeds playable audio (mp3 data-URIs), read-only, never raises.

Adds to the v20 board: English-only 9.7M training progress (step / loss / s per step / ETA), per-snapshot ear-test clips
(rendered by scripts/v21_snapshot_render.py), the pipeline phase, and the honest status of every requested deliverable.
"""
import glob
import html
import importlib.util
import json
import os
import re
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_p = os.path.join(_HERE, "cards_v20.py")
_s = importlib.util.spec_from_file_location("cards_v20", _p)
k20 = importlib.util.module_from_spec(_s)
sys.modules["cards_v20"] = k20
_s.loader.exec_module(k20)

CSS = k20.CSS.replace(".k20", ".k21")
LOGS = k20.LOGS
RUNS = {
    "en9m": dict(name="Sakhiya-En (English-only 9.7M)", dir="/work/tts/s4/checkpoints/voca_en9m", log=f"{LOGS}/v21_en.log"),
}
STEP_RE = re.compile(r"step\s*[=:]?\s*(\d+)\s*/\s*(\d+)", re.I)


def _tail(path, n=60):
    try:
        return k20._sh(f"tail -n {n} '{path}'", 4)
    except Exception:
        return ""


def _progress(log, total_default):
    txt = _tail(log, 80)
    steps = re.findall(r'"step": (\d+)', txt)
    its = re.findall(r'"it_s": ([\d.]+)', txt)
    step = int(steps[-1]) if steps else None
    sp = round(1.0 / float(its[-1]), 1) if its and float(its[-1]) > 0 else None
    ms = re.findall(r"--steps\s+(\d+)", k20._sh("ps -eo args | grep '[t]rain_sakhiya_voca_gpu' | head -1", 3))
    total = int(ms[0]) if ms else total_default
    return step, total, sp, txt


def header():
    h = k20.header().replace("k20", "k21").replace("Sakhiya v20 · live board", "Sakhiya v21 · live board (English-only 9.7M · 250 KB / 100 KB · voices)")
    return CSS + h


def card_progress():
    rows = ""
    for key, r in RUNS.items():
        step, total, sp, txt = _progress(r["log"], 1500)
        phase = ""
        for line in reversed(txt.splitlines()):
            if line.startswith("[v21"):
                phase = line
                break
        pct = (100.0 * step / total) if step and total else 0
        eta = f"{(total - step) * sp / 3600:.1f} h" if step and sp else "-"
        bar = f"<div style='background:#e5e7eb;border-radius:6px;height:10px;width:220px'><div style='background:#059669;height:10px;border-radius:6px;width:{pct:.0f}%'></div></div>"
        rows += (f"<tr><td><b>{html.escape(r['name'])}</b><br><span class='mut'>{html.escape(phase)}</span></td><td>{step or '-'} / {total}</td>"
                 f"<td>{bar}<span class='mut'>{pct:.1f}%</span></td><td>{sp or '-'}</td><td>{eta}</td></tr>")
        rows += f"<tr><td colspan='5'><pre>{html.escape(chr(10).join(txt.splitlines()[-6:])[:1400])}</pre></td></tr>"
    return CSS + f"<div class='k21'><h3>Training progress (CPU, resumable)</h3><table><tr><th>Run</th><th>Step</th><th>Done</th><th>s/step</th><th>ETA</th></tr>{rows}</table></div>"


def card_snapshots():
    out = ""
    for tag in ("en9m",):
        dirs = sorted(glob.glob(f"/work/v21/{tag}/step*") + glob.glob(f"/work/v21/{tag}/latest"),
                      key=lambda d: int(re.sub(r"\D", "", os.path.basename(d)) or 10 ** 9))
        for d in dirs[-2:]:
            idx = k20._j(os.path.join(d, "index.json"))
            rows = ""
            for c in idx.get("clips", []):
                rows += (f"<tr><td>{html.escape(c['voice'])}</td><td>{html.escape(c['kind'])}</td><td>{html.escape(c['text'][:80])}</td>"
                         f"<td>{k20._audio(os.path.join(d, c['id'] + '.mp3'))}</td><td>{c['sec']} s</td></tr>")
            out += (f"<h3 style='margin-top:12px'>{html.escape(tag)} · {html.escape(os.path.basename(d))} <span class='mut'>({html.escape(str(idx.get('time', '')))})</span></h3>"
                    f"<table><tr><th>Voice</th><th>Set</th><th>Text</th><th>Audio</th><th>Len</th></tr>{rows}</table>")
    return CSS + f"<div class='k21'>{out or '<span class=mut>no snapshot rendered yet - first one appears at step 250</span>'}</div>"


STATUS = [
    ("DONE", "Sakhiya-Bi 9.7M: Nepali + English + code-switching, same Sakhiya voice (own-cos EN 0.987). Shipped in v20."),
    ("DONE", "Nepali-only 9.7M = v2b (shipped). 250 KB (247,662 B) and 100 KB (98,624 B) Nepali students shipped (20k-step snapshots)."),
    ("RUNNING", "English-only 9.7M: bilingual teacher fine-tuned on English only with the WavLM identity guard (this CPU box; snapshots + ear clips below)."),
    ("NEXT-GPU", "Students +20k steps from the final teacher; Rasa-F / Sagar overhaul (anchor to Sakhiya subspace, `--overhaul-speakers`); ear verdicts."),
    ("NOT-CLAIMED", "No listening verdict on 250 KB / 100 KB or on English-only yet; numbers on the cards are measured, quality claims wait for the ear."),
]


def card_plan():
    rows = "".join(f"<tr><td><span class='pill {'run' if s in ('DONE', 'RUNNING') else ''}'>{s}</span></td><td>{html.escape(t)}</td></tr>" for s, t in STATUS)
    return CSS + f"<div class='k21'><h3>Deliverables - honest status</h3><table>{rows}</table></div>"


CELLS = {
    "tts_v21_head": '''
import sys as _sys, importlib.util as _iu, marimo as _mo
_s = _iu.spec_from_file_location("cards_v21", "/work/tts/repo/monitor/cards_v21.py"); k21 = _iu.module_from_spec(_s); _sys.modules["cards_v21"] = k21; _s.loader.exec_module(k21)
k21_refresh = _mo.ui.refresh(default_interval="20s", label="live (20 s)")
_mo.vstack([k21_refresh, _mo.Html(k21.header())])
''',
    "tts_v21_progress": '''
import marimo as _mo
k21_refresh.value
_mo.Html(k21.card_progress())
''',
    "tts_v21_snapshots": '''
import marimo as _mo
k21_refresh.value
_mo.Html(k21.card_snapshots())
''',
    "tts_v21_models": '''
import marimo as _mo
k21_refresh.value
_mo.Html(k21.k20.card_models())
''',
    "tts_v21_listen": '''
import marimo as _mo
k21_refresh.value
_mo.Html(k21.k20.card_listen())
''',
    "tts_v21_jobs": '''
import marimo as _mo
k21_refresh.value
_mo.Html(k21.k20.card_jobs())
''',
    "tts_v21_plan": '''
import marimo as _mo
_mo.Html(k21.card_plan())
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
        print("INSTALLED_V21_CARDS", len(CELLS))
