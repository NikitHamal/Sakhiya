"""v22 MoLab live cards (GPU box): pipeline phase + data counts, 3 concurrent training runs (step / s per step / ETA / GPU), per-snapshot
ear-test clips with playable audio (news numbers, tech words, conversation, every <tag>), backups, honest status. Refreshes every 20 s."""
import glob, html, importlib.util, json, os, random, re, subprocess, sys, time

_HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("cards_v20", os.path.join(_HERE, "cards_v20.py")); k20 = importlib.util.module_from_spec(_s); sys.modules["cards_v20"] = k20; _s.loader.exec_module(k20)
CSS = k20.CSS.replace(".k20", ".k22"); LOGS = "/work/tts/logs"; V = "/work/sn/v22"
RUNS = {
    "teacher": dict(name="Sakhiya-New v22 · 9.7M teacher (tags, general text, humanness)", dir="/work/tts/s4/checkpoints/voca_v22_t", log=f"{LOGS}/voca_v22_t.log", total=32000),
    "nano250": dict(name="Sakhiya-250KB v22 (student)", dir="/work/tts/s4/checkpoints/voca_v22_nano250", log=f"{LOGS}/voca_v22_nano250.log", total=30000),
    "femto100": dict(name="Sakhiya-100KB v22 (student)", dir="/work/tts/s4/checkpoints/voca_v22_femto100", log=f"{LOGS}/voca_v22_femto100.log", total=30000),
}


def _tail(path, n=60):
    try: return k20._sh(f"tail -n {n} '{path}'", 4)
    except Exception: return ""


def _cnt(pat):
    try: return sum(1 for f in glob.glob(pat) for _ in open(f, encoding="utf8"))
    except Exception: return 0


def header():
    return CSS + k20.header().replace("k20", "k22").replace("Sakhiya v20 · live board", "Sakhiya v22 · live board (expressive 9.7M · 250 KB · 100 KB)")


def card_progress():
    rows = ""
    for key, r in RUNS.items():
        txt = _tail(r["log"], 80); steps = re.findall(r'"step": (\d+)', txt); its = re.findall(r'"it_s": ([\d.]+)', txt)
        step = int(steps[-1]) if steps else None; sp = round(1.0 / float(its[-1]), 2) if its and float(its[-1]) > 0 else None
        total = r["total"]; pct = 100.0 * step / total if step else 0; eta = f"{(total - step) * sp / 3600:.1f} h" if step and sp else "-"
        bar = f"<div style='background:#e5e7eb;border-radius:6px;height:10px;width:220px'><div style='background:#059669;height:10px;border-radius:6px;width:{pct:.0f}%'></div></div>"
        snaps = ", ".join(sorted(os.path.basename(p).replace("inference_ema_", "").replace(".pt", "") for p in glob.glob(r["dir"] + "/inference_ema*.pt")))[-120:]
        rows += (f"<tr><td><b>{html.escape(r['name'])}</b><br><span class='mut'>snapshots: {html.escape(snaps) or '-'}</span></td><td>{step or '-'} / {total}</td>"
                 f"<td>{bar}<span class='mut'>{pct:.1f}%</span></td><td>{sp or '-'}</td><td>{eta}</td></tr>"
                 f"<tr><td colspan='5'><pre>{html.escape(chr(10).join(txt.splitlines()[-4:])[:900])}</pre></td></tr>")
    phase = "".join(l + "\n" for l in _tail(f"{LOGS}/v22_pipeline.log", 4).splitlines()[-3:])
    gpu = k20._sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader", 4)
    data = (f"rendered speech clips <b>{_cnt(V + '/speech/manifest_*.jsonl')}</b> · tag bank clips <b>{_cnt(V + '/bank/manifest_*.jsonl')}</b> · "
            f"aligned: " + ", ".join(f"{n} {(json.load(open(f'{V}/data_{n}/summary.json')).get('total_aligned_utterances') if os.path.exists(f'{V}/data_{n}/summary.json') else '-')}" for n in ("wiki", "numtech", "conv", "longold", "shortold"))
            + f" · tag items {(json.load(open(V + '/data_tags/summary.json')).get('total') if os.path.exists(V + '/data_tags/summary.json') else '-')}")
    return CSS + (f"<div class='k22'><h3>Training (3 runs share one RTX PRO 6000)</h3><p class='mut'>GPU: {html.escape(gpu)}</p><p>{data}</p><pre>{html.escape(phase)}</pre>"
                  f"<table><tr><th>Run</th><th>Step</th><th>Done</th><th>s/step</th><th>ETA</th></tr>{rows}</table></div>")


def card_snapshots():
    out = ""
    for tag in ("teacher", "nano250", "femto100"):
        dirs = sorted(glob.glob(f"/work/v22/{tag}/step*") + glob.glob(f"/work/v22/{tag}/latest"), key=lambda d: int(re.sub(r"\D", "", os.path.basename(d)) or 10 ** 9))
        for d in dirs[-1:]:
            idx = k20._j(os.path.join(d, "index.json")); rows = ""
            for c in idx.get("clips", []):
                rows += (f"<tr><td>{html.escape(c['kind'])}</td><td>{html.escape(c['text'][:90])}</td><td>{k20._audio(os.path.join(d, c['id'] + '.mp3'))}</td><td>{c['sec']} s</td></tr>")
            out += (f"<h3 style='margin-top:12px'>{html.escape(tag)} · {html.escape(os.path.basename(d))} <span class='mut'>({html.escape(str(idx.get('time', '')))})</span></h3>"
                    f"<table><tr><th>Set</th><th>Text</th><th>Audio (Sakhiya)</th><th>Len</th></tr>{rows}</table>")
    return CSS + f"<div class='k22'>{out or '<span class=mut>first ear-test clips appear after the first training snapshot (step 2000)</span>'}</div>"


TCLIPS = "/work/v22/teacher_clips"


def _mp3(wav, tag):
    os.makedirs(TCLIPS, exist_ok=True); out = os.path.join(TCLIPS, tag + ".mp3")
    if not os.path.exists(out):
        try: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-ac", "1", "-b:a", "56k", out], timeout=30, check=True)
        except Exception: return None
    return out


_PICK = {}


def _pick(kind_filter, n, seed):
    rows = []
    for f in sorted(glob.glob(V + "/speech/manifest_*.jsonl") + glob.glob(V + "/bank/manifest_*.jsonl")):
        for l in open(f, encoding="utf8"):
            try: r = json.loads(l)
            except Exception: continue
            if kind_filter(r) and 0.8 <= r.get("dur", 0) <= 9 and os.path.exists(r["wav"]): rows.append(r)
    rows.sort(key=lambda r: r["id"]); rnd = random.Random(seed); rnd.shuffle(rows)
    return rows[:n]


def card_teacher():
    """Clips of the OmniVoice-Sakhiya TEACHER (what the 9.7M student learns from): speech sets + the non-verbal bank behind every <tag>."""
    sets = [("Numbers / dates / tech words", lambda r: r.get("kind") == "numtech", 4), ("Conversation", lambda r: r.get("kind") == "conv", 4), ("Wikipedia (general text)", lambda r: r.get("kind") == "wiki", 3)]
    for t in ("<laugh>", "<chuckle>", "<sigh>", "<hmm>", "<uhhuh>", "<surprise>", "<huh>"):
        sets.append((f"Teacher non-verbal {t}", (lambda t: lambda r: r.get("tag") == t and r.get("kind") == "tagbank")(t), 3))
    out = ""
    for title, flt, n in sets:
        if title not in _PICK: _PICK[title] = _pick(flt, n, 7)
        rows = ""
        for r in _PICK[title]:
            m = _mp3(r["wav"], r["id"])
            rows += f"<tr><td>{html.escape(r['text'][:100])}</td><td>{k20._audio(m) if m else 'n/a'}</td><td>{r.get('dur')} s</td></tr>"
        out += f"<h3 style='margin-top:12px'>{html.escape(title)}</h3><table><tr><th>Text / teacher prompt</th><th>Teacher audio</th><th>Len</th></tr>{rows or '<tr><td colspan=3 class=mut>rendering</td></tr>'}</table>"
    return CSS + f"<div class='k22'><p class='mut'>These are the OmniVoice-Sakhiya <b>teacher</b> renders the 9.7M model is trained on (not the 9.7M model itself). Laughter / sighs are teacher-synthesised.</p>{out}</div>"


def card_backup():
    log = _tail(f"{LOGS}/hf_backup_v22.log", 8)
    return CSS + f"<div class='k22'><h3>Backups (HF NikitHamal/sakhiya-v1-train v22/ · GitHub release v22-ckpt)</h3><pre>{html.escape(log[-1200:])}</pre></div>"


STATUS = [
    ("RUNNING", "9.7M teacher: warm start from Sakhiya-New v2 (16k), 7 new tag tokens, +9k wiki / +5k number-date-tech / +800 conversational teacher clips at ~10 % faster pace, humanness losses (modulation / ending diversity / tempo contrast)."),
    ("RUNNING", "250 KB and 100 KB students: warm start from the shipped students, distilled online from the new 9.7M snapshot, Sakhiya-only data."),
    ("TAGS", "<laugh> <chuckle> <sigh> <hmm> <uhhuh> <surprise> <huh> (teacher: OmniVoice-Sakhiya [laughter] etc., spliced into aligned speech)."),
    ("NOT-CLAIMED", "No claim of 'natural' until you listen: every number here is training progress, quality claims wait for the ear + gates."),
]


def card_plan():
    rows = "".join(f"<tr><td><span class='pill {'run' if s in ('DONE', 'RUNNING') else ''}'>{s}</span></td><td>{html.escape(t)}</td></tr>" for s, t in STATUS)
    return CSS + f"<div class='k22'><h3>Deliverables</h3><table>{rows}</table></div>"


CELLS = {
    "tts_v22_head": '''
import sys as _sys, importlib.util as _iu, marimo as _mo
_s = _iu.spec_from_file_location("cards_v22", "/work/tts/repo/monitor/cards_v22.py"); k22 = _iu.module_from_spec(_s); _sys.modules["cards_v22"] = k22; _s.loader.exec_module(k22)
k22_refresh = _mo.ui.refresh(default_interval="20s", label="live (20 s)")
_mo.vstack([k22_refresh, _mo.Html(k22.header())])
''',
    "tts_v22_progress": 'import marimo as _mo\nk22_refresh.value\n_mo.Html(k22.card_progress())\n',
    "tts_v22_snapshots": 'import marimo as _mo\nk22_refresh.value\n_mo.Html(k22.card_snapshots())\n',
    "tts_v22_teacher": 'import marimo as _mo\nk22_refresh.value\n_mo.Html(k22.card_teacher())\n',
    "tts_v22_backup": 'import marimo as _mo\nk22_refresh.value\n_mo.Html(k22.card_backup())\n',
    "tts_v22_listen": 'import marimo as _mo\nk22_refresh.value\n_mo.Html(k22.k20.card_listen())\n',
    "tts_v22_plan": 'import marimo as _mo\n_mo.Html(k22.card_plan())\n',
}


async def install():
    import marimo._code_mode as cm
    async with cm.get_context(skip_staleness_check=True) as ctx:
        by = {c.name: c.id for c in ctx.cells.values()}
        for c in list(ctx.cells.values()):
            if c.name not in CELLS: ctx.delete_cell(c.id)
        ids = {}
        for name, src in CELLS.items():
            if name in by: ids[name] = by[name]; ctx.edit_cell(ids[name], src.strip(), hide_code=True)
            else: ids[name] = ctx.create_cell(src.strip(), name=name, hide_code=True)
        for name in CELLS: ctx.run_cell(ids[name])
        print("INSTALLED_V22_CARDS", len(CELLS))
