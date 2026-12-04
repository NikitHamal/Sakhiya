"""v22 MoLab live cards (GPU box): pipeline phase + data counts, 3 concurrent training runs (step / s per step / ETA / GPU), per-snapshot
ear-test clips with playable audio (news numbers, tech words, conversation, every <tag>), backups, honest status. Refreshes every 20 s."""
import glob, html, importlib.util, json, os, random, re, subprocess, sys, time

_HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("cards_v20", os.path.join(_HERE, "cards_v20.py")); k20 = importlib.util.module_from_spec(_s); sys.modules["cards_v20"] = k20; _s.loader.exec_module(k20)
CSS = k20.CSS.replace(".k20", ".k23"); LOGS = "/work/tts/logs"; V = "/work/sn/v22"
RUNS = {
    "teacher": dict(name="v23_t · Sakhiya-New 9.7M (clean tag bank) · init: v22 teacher EMA, tag rows reset", dir="/work/tts/s4/checkpoints/voca_v23_t", log=f"{LOGS}/voca_v23_t.log", total=26000),
    "nano250": dict(name="v22_nano250 · Sakhiya-250KB student (KD: v22 teacher step 4000)", dir="/work/tts/s4/checkpoints/voca_v22_nano250", log=f"{LOGS}/voca_v22_nano250.log", total=30000),
    "femto100": dict(name="v22_femto100 · Sakhiya-100KB student (KD: v22 teacher step 4000)", dir="/work/tts/s4/checkpoints/voca_v22_femto100", log=f"{LOGS}/voca_v22_femto100.log", total=30000),
}
RUNS.update({
    "teacher2": dict(name="v23b_t · phase 2: v23_t continued 26000 -> 32000 (starts when v23_t ends)", dir="/work/tts/s4/checkpoints/voca_v23b_t", log=f"{LOGS}/voca_v23b_t.log", total=32000),
    "nano2": dict(name="v23_nano250 · phase 2 250KB student (KD: best v23_t snapshot; starts when stage 1 ends)", dir="/work/tts/s4/checkpoints/voca_v23_nano250", log=f"{LOGS}/voca_v23_nano250.log", total=10000),
    "femto2": dict(name="v23_femto100 · phase 2 100KB student (KD: best v23_t snapshot; starts when stage 1 ends)", dir="/work/tts/s4/checkpoints/voca_v23_femto100", log=f"{LOGS}/voca_v23_femto100.log", total=10000),
})
V3 = "/work/sn/v23"


def _tail(path, n=60):
    try: return k20._sh(f"tail -n {n} '{path}'", 4)
    except Exception: return ""


def _cnt(pat):
    try: return sum(1 for f in glob.glob(pat) for _ in open(f, encoding="utf8"))
    except Exception: return 0


def header():
    return CSS + k20.header().replace("k20", "k23").replace("Sakhiya v20 · live board", "Sakhiya v23 · live board (clean tag bank · expressive 9.7M · 250 KB · 100 KB)")


def _card_progress_base():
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
    phase = "".join(l + "\n" for l in _tail(f"{LOGS}/v23_run.log", 6).splitlines()[-5:])
    gpu = k20._sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader", 4)
    data = (f"rendered speech clips <b>{_cnt(V + '/speech/manifest_*.jsonl')}</b> · tag bank clips <b>{_cnt(V + '/bank/manifest_*.jsonl')}</b> · "
            f"aligned: " + ", ".join(f"{n} {(json.load(open(f'{V}/data_{n}/summary.json')).get('total_aligned_utterances') if os.path.exists(f'{V}/data_{n}/summary.json') else '-')}" for n in ("wiki", "numtech", "conv", "longold", "shortold"))
            + f" · tag items {(json.load(open(V + '/data_tags/summary.json')).get('total') if os.path.exists(V + '/data_tags/summary.json') else '-')}")
    return CSS + (f"<div class='k23'><h3>Training (3 runs share one RTX PRO 6000)</h3><p class='mut'>GPU: {html.escape(gpu)}</p><p>{data}</p><pre>{html.escape(phase)}</pre>"
                  f"<table><tr><th>Run</th><th>Step</th><th>Done</th><th>s/step</th><th>ETA</th></tr>{rows}</table></div>")


def card_snapshots():
    out = ""
    for tag in ("teacher", "nano250", "femto100"):
        base = "/work/v23" if tag == "teacher" else "/work/v22"
        dirs = sorted(glob.glob(f"{base}/{tag}/step*") + glob.glob(f"{base}/{tag}/latest"), key=lambda d: int(re.sub(r"\D", "", os.path.basename(d)) or 10 ** 9))
        for d in dirs[-2:]:
            idx = k20._j(os.path.join(d, "index.json")); rows = ""
            for c in idx.get("clips", []):
                rows += (f"<tr><td>{html.escape(c['kind'])}</td><td>{html.escape(c['text'][:90])}</td><td>{k20._audio(os.path.join(d, c['id'] + '.mp3'))}</td><td>{c['sec']} s</td></tr>")
            out += (f"<h3 style='margin-top:12px'>{html.escape(tag)} · {html.escape(os.path.basename(d))} <span class='mut'>({html.escape(str(idx.get('time', '')))})</span></h3>"
                    f"<table><tr><th>Set</th><th>Text</th><th>Audio (Sakhiya)</th><th>Len</th></tr>{rows}</table>")
    return CSS + f"<div class='k23'>{out or '<span class=mut>first ear-test clips appear after the first training snapshot (step 2000)</span>'}</div>"


TCLIPS = "/work/v23/teacher_clips"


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
    out = ""
    for title, flt, n in sets:
        if title not in _PICK: _PICK[title] = _pick(flt, n, 7)
        rows = ""
        for r in _PICK[title]:
            m = _mp3(r["wav"], r["id"])
            rows += f"<tr><td>{html.escape(r['text'][:100])}</td><td>{k20._audio(m) if m else 'n/a'}</td><td>{r.get('dur')} s</td></tr>"
        out += f"<h3 style='margin-top:12px'>{html.escape(title)}</h3><table><tr><th>Text / teacher prompt</th><th>Teacher audio</th><th>Len</th></tr>{rows or '<tr><td colspan=3 class=mut>rendering</td></tr>'}</table>"
    return CSS + f"<div class='k23'><p class='mut'>These are the OmniVoice-Sakhiya <b>teacher</b> renders the 9.7M model is trained on (not the 9.7M model itself). </p>{out}</div>"


def card_backup():
    log = _tail(f"{LOGS}/hf_backup_v22.log", 8)
    return CSS + f"<div class='k23'><h3>Backups (HF NikitHamal/sakhiya-v1-train v22/ · GitHub release v22-ckpt)</h3><pre>{html.escape(log[-1200:])}</pre></div>"


STATUS = [
    ("FIXED", "Audit of the v22 tag data (your ears + acoustics): <sigh> clips from OmniVoice [sigh] were laughs / tones (spectral centroid 1.25 kHz, 83 % of energy in 1-4 kHz, real sighs: 0.58 kHz, 85 % below 1 kHz). Most other tags sounded alike. The v22 teacher's tag rows were reset and its tag data discarded."),
    ("FIXED", "<laugh> / <chuckle>: back to the ORIGINAL OmniVoice-Sakhiya [laughter] bank that you confirmed as correct (the VocalSound / design-mode laughs of the first v23 attempt are dropped). <chuckle> = its short clips."),
    ("FIXED", "<sigh>: parametric breathy sigh (scripts/v23/v23_sigh_dsp.py: optional soft inhale, falling-F0 breathy 'haaah' exhale, drifting open-vowel formants, /h/ onset, exponential decay); its centroid / band split / envelope statistics match real sighs. AudioSet-AST cannot classify synthetic breath (scores ~0), so this is checked by statistics + spectrograms, not by a classifier: your ears decide."),
    ("FIXED", "<hmm> / <uhhuh> / <surprise> / <huh>: OmniVoice-Sakhiya interjections in her timbre chosen by acoustic rules (duration, F0 slope, syllable peaks, voicing) so the four are distinct; leave-one-out separability is logged on the Tag bank card."),
    ("RUNNING", "v23_t: 9.7M teacher, warm start from the v22 teacher (general text / numbers / humanness already learned), 26,000 steps on the corrected tag cache. 250 KB / 100 KB students (v22_ runs) are Nepali-only, tag-free, KD from the v22 teacher."),
    ("AUTO", "Autonomous plan (scripts/v23/v23_finalize.sh + v23_phase2.sh, no human needed): ~02:00 UTC stage-1 students end -> stage-2 students re-distilled from the v23 teacher; ~02:30 v23_t ends -> gated v23 ship (GitHub Pages) + Kaggle + HF / GitHub-release backups -> teacher continues to 32,000 (v23b_t); 04:35 UTC hard deadline -> gated v23b ship (tiers *_v23b, docs/v23b.html) + Kaggle. v23 stays the default; v23b is for A/B. Backups every 5 min to HF NikitHamal/sakhiya-v1-train and GitHub release v22-ckpt."),
    ("NOT-CLAIMED", "Nothing is claimed natural until you listen: numbers here are training progress and bank statistics, not a MOS."),
]


def card_plan():
    rows = "".join(f"<tr><td><span class='pill {'run' if s in ('DONE', 'RUNNING') else ''}'>{s}</span></td><td>{html.escape(t)}</td></tr>" for s, t in STATUS)
    return CSS + f"<div class='k23'><h3>Deliverables</h3><table>{rows}</table></div>"


CELLS = {
    "tts_v23_head": '''
import sys as _sys, importlib.util as _iu, marimo as _mo
_s = _iu.spec_from_file_location("cards_v23", "/work/tts/repo/monitor/cards_v23.py"); k23 = _iu.module_from_spec(_s); _sys.modules["cards_v23"] = k23; _s.loader.exec_module(k23)
k23_refresh = _mo.ui.refresh(default_interval="20s", label="live (20 s)")
_mo.vstack([k23_refresh, _mo.Html(k23.header())])
''',
    "tts_v23_progress": 'import marimo as _mo\nk23_refresh.value\n_mo.Html(k23.card_progress())\n',
    "tts_v23_snapshots": 'import marimo as _mo\nk23_refresh.value\n_mo.Html(k23.card_snapshots())\n',
    "tts_v23_teacher": 'import marimo as _mo\nk23_refresh.value\n_mo.Html(k23.card_teacher())\n',
    "tts_v23_backup": 'import marimo as _mo\nk23_refresh.value\n_mo.Html(k23.card_backup())\n',
    "tts_v23_listen": 'import marimo as _mo\nk23_refresh.value\n_mo.Html(k23.k20.card_listen())\n',
    "tts_v23_plan": 'import marimo as _mo\n_mo.Html(k23.card_plan())\n',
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


def card_progress():
    base = _card_progress_base()
    n = {}
    try:
        for l in open(V3 + "/bank_sel/manifest_sel.jsonl", encoding="utf8"):
            r = json.loads(l); k = (r["tag"], r.get("src", "?")); n[k] = n.get(k, 0) + 1
    except Exception: pass
    bank = " · ".join(f"{t} {src}:{c}" for (t, src), c in sorted(n.items())) or "building"
    ts = V3 + "/data_tags/summary.json"; tags = json.load(open(ts)).get("counts") if os.path.exists(ts) else None
    return base + f"<div class='k23'><p><b>v23 clean bank</b>: {html.escape(bank)}</p><p><b>v23 tag cache</b>: {html.escape(str(tags) if tags else 'pending')}</p></div>"


def card_tagbank():
    """Ear check of the v23b tag bank: 4 random source clips per tag with their source and AudioSet-AST scores."""
    rows_all = []
    try: rows_all = [json.loads(l) for l in open(V3 + "/bank_sel/manifest_sel.jsonl", encoding="utf8")]
    except Exception: pass
    sel = _tail(f"{LOGS}/v23_select.log", 40)
    sep = "\n".join(l for l in sel.splitlines() if l.startswith(("[sel] tag sep", "[sel] FINAL", "[sel] design", "[sel] real", "    <")))
    out = f"<pre>{html.escape(sep[-1800:])}</pre>"
    def clip(r, label):
        m = _mp3(r["wav"], "v23_" + r["id"])
        a = r.get("ast", {}) or {}
        return f"<tr><td>{html.escape(label)}</td><td>{html.escape(str(r.get('src', '')))}</td><td>{k20._audio(m) if m else 'n/a'}</td><td>{r.get('dur')} s</td><td class='mut'>laugh {a.get('laugh', 0):.2f} · sigh {a.get('sigh', 0):.2f} · speech {a.get('speech', 0):.2f}</td></tr>"
    for tag in ("<laugh>", "<chuckle>", "<sigh>", "<hmm>", "<uhhuh>", "<surprise>", "<huh>"):
        rs = [r for r in rows_all if r["tag"] == tag]; rnd = random.Random(5); rnd.shuffle(rs)
        key = (lambda r: -(r.get("ast", {}) or {}).get("laugh", 0)) if tag in ("<laugh>", "<chuckle>") else None
        body = "".join(clip(r, tag) for r in rs[:4])
        out += f"<h3 style='margin-top:12px'>{html.escape(tag)} <span class='mut'>({sum(1 for r in rows_all if r['tag'] == tag)} clips in the bank)</span></h3><table><tr><th>Tag</th><th>Source</th><th>Audio</th><th>Len</th><th>AST</th></tr>{body or '<tr><td colspan=5 class=mut>building</td></tr>'}</table>"
    return CSS + f"<div class='k23'><p class='mut'>These are the SOURCE clips (before the 9.7M model learns them), as they enter the training cache (loudness is matched to the speech around them there). The model output for each tag is in the snapshot cards.</p>{out}</div>"


def _last_step(log):
    st = re.findall(r'"step": (\d+)', _tail(log, 120)); return int(st[-1]) if st else None


def card_lineage():
    v22t = _last_step(f"{LOGS}/voca_v22_t.log"); v23t = _last_step(RUNS["teacher"]["log"]); n = _last_step(RUNS["nano250"]["log"]); f = _last_step(RUNS["femto100"]["log"])
    rows = [
        ("sakhiya_new2 step 16000", "Sakhiya v2 breakthrough (9.7M)", "-", "reference, stays in tiers.json for A/B", "done"),
        ("v22_t (retired)", "9.7M teacher, wiki/numbers/conversation + v22 tags", "new2 step 16000", "tag bank wrong (sighs = laughs / tones). Stopped at step " + str(v22t), "retired"),
        ("v23_t", "9.7M teacher, same text data + corrected tag cache (old laugh, DSP sigh, selected interjections)", "v22_t last EMA, tag rows reset", "step " + str(v23t), "running"),
        ("v22_nano250", "250 KB student (152K params)", "v20 student (release v18-ckpt)", "KD from v22_t step 4000; step " + str(n), "running"),
        ("v22_femto100", "100 KB student (38K params)", "v20 student (release v18-ckpt)", "KD from v22_t step 4000; step " + str(f), "running"),
        ("v23b_t", "9.7M teacher continued: +6,000 steps, same data, lower LR", "v23_t final EMA (step 26000, copy kept as t26k_ema.pt)", "step " + str(_last_step(RUNS["teacher2"]["log"])), "queued"),
        ("v23_nano250 / v23_femto100", "stage-2 students, 10,000 steps", "v22_nano250 / v22_femto100 final", "KD from the best v23_t snapshot; steps " + str(_last_step(RUNS["nano2"]["log"])) + " / " + str(_last_step(RUNS["femto2"]["log"])), "queued"),
    ]
    body = "".join(f"<tr><td><b>{html.escape(a)}</b></td><td>{html.escape(b)}</td><td>{html.escape(c)}</td><td>{html.escape(d)}</td><td>{e}</td></tr>" for a, b, c, d, e in rows)
    return CSS + f"<div class='k23'><h3>Which step is which model</h3><table><tr><th>Run</th><th>What</th><th>Initialised from</th><th>Notes / current step</th><th>State</th></tr>{body}</table></div>"


CELLS["tts_v23_tagbank"] = 'import marimo as _mo\nk23_refresh.value\n_mo.Html(k23.card_tagbank())\n'
CELLS["tts_v23_lineage"] = 'import marimo as _mo\nk23_refresh.value\n_mo.Html(k23.card_lineage())\n'
