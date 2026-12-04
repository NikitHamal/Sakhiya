# NEBians News — production guidelines (read this first, every Friday)

NEBians News is a **weekly Friday recap** voiced by **Sakhiya** (our own on-device Nepali TTS). Episode 1 shipped 27 Nov 2026 (`NikitHamal/tts` → `video/`), Episode 2 shipped 4 Dec 2026 with the v2 pipeline in this folder (`news/`). Episode N+1 = copy `projects/ep02` → `projects/epNN`, change the content, run the checklist below. **Do not rebuild the tooling; improve it.**

## 0. Weekly timeline (aim to finish before Friday evening NPT)

| When | What |
|---|---|
| Mon–Thu | Keep a running list of stories (window = last Saturday 00:00 → Friday morning, **NPT**). |
| Fri 02:00 | Final research sweep (section 1), lock the story list. |
| Fri 03:00 | Write `script.json` + `media.json`, `qa.py lint`. |
| Fri 04:00 | `prep_media.py` → `audio.py` → `qa.py audio` → `render.py --preview` (look at the sheet!). |
| Fri 05:00 | Full render, `qa.py video`, release **draft**, HF backup, push. |

Box etiquette (Ep.2 lesson: a full render with 14–18 Chromium workers froze the box's HTTP API for ~15 min and killed a session — use `--workers 10`, poll the log with short calls, never poll the API in a tight loop): the MoLab box is shared (other agents run tokenizer / ASR jobs in the same kernel). Never `pkill -f` by pattern, never touch `/work/tok`, `/work/consicatok`, Box B. Launch long jobs detached (`setsid nohup … &`), poll the log, and keep `--workers` ≤ 14 on the 20-core box.

## 1. Research protocol (this is what "cover everything" means)

1. **Window**: from the previous episode's Saturday to this Friday. Anything older is *context only* ("सम्झना:" / "a reminder").
2. **Sweep these beats, every week, in this order** — do not skip one without writing why in `STATUS.md`:
   AI labs (OpenAI, Anthropic, Google/DeepMind, Meta, Microsoft, Amazon, xAI/SpaceX, DeepSeek/Qwen/Kimi) · chips & cloud (Nvidia, AMD, TSMC, AWS/Azure/GCP events) · security & policy (NSA/CISA, White House, EU, UK) · devices & mobility (Apple, Samsung, Tesla, robotaxi) · space & science (NASA, ESA, ISRO, SpaceX, big data releases) · **Nepal tech** (Nepal Telecom, NTA, MoCIT, digital services, startups, budget IT items) · **Nepal education** (MoEST, NEB, TU/KU/PU, Teacher Service Commission, bills, exams, results, protests) · Nepal briefing (national headlines, infrastructure, markets).
3. Tool: `web_search` (depth 1–2) per beat, then verify every number with a second source or the primary page (`web_fetch`). Prefer primary (ESA, NASA, company blog, White House statement, Nepal Telecom/NTA) → wire (Reuters/Bloomberg/BBC/CNBC) → Nepali outlets (Nepal News, Kathmandu Post, Ratopati, My Republica) → aggregators (only to *find* things).
4. **Never state a rumour as fact.** Use "रिपोर्टहरूका अनुसार", "गार्डियनका अनुसार", "अपेक्षा गरिएको छ", "अझै पुष्टि भएको छैन", "सम्झौतामा अझै हस्ताक्षर भएको छैन". Put a "Not yet confirmed" beat in the story (Ep.2 `c2`).
5. **Dates are weekday-exact.** Convert once to NPT and write the Nepali weekday ("बुधबार", not "३ डिसेम्बर" alone). Re-check weekday ↔ date (2 Dec 2026 = Wednesday).
6. Keep a `projects/epNN/SOURCES.md` (story → URLs → access time). It is the audit trail if a number is questioned.
7. Sensitive items (disasters, deaths, politics, allegations): neutral wording, no adjectives, name the source, no images of victims. Skip rather than speculate.
8. Length: 10–12 stories, 3–6 lines each, ≈ 11–12 min at rate 1.10. Cut *stories*, not accuracy, if the episode would pass 13 min. Every episode has: opening → AI/tech stories → space/science → Nepal tech → Nepal education → Nepal briefing → "numbers of the week" → sign-off.

## 2. Script rules (`script.json`)

* **Opening: no re-introduction.** Just *"नमस्ते, म सखिया।"* then the date and the headline rundown (4 lines max). Never re-explain what Sakhiya is, how big she is, or what the show is (that was Ep.1 only). Sign-off names the next date.
* **Standard, spoken Nepali — not Sanskritised, not literal.** Short sentences (≤ 25 words, hard limit 34). One idea per sentence. Past tense for events ("गर्‍यो", "भयो"), "छ/छन्" for states, no "गरिएको थियो" chains.
* **Tech words stay English, written in Devanagari the way people say them**: एआई, चिप, मोडल, ओपन वेट, एजेन्ट, टोकन, इन्क्रिप्सन, क्वान्टम, डेटा सेन्टर, क्लाउड, एप, सर्भर, रोबोट्याक्सी, स्मार्ट ग्लास, सफ्टवेयर, प्यारामिटर, ब्ल्याक होल. **Never** coin Nepali words for them (कृत्रिम बुद्धिमत्ता, अन्तर्जाल, अर्धचालक, गुप्तिकरण …). `qa.py lint` has the ban-list; extend `BANNED` when you see a new offender.
* Company / product names: Devanagari transliteration used in Nepali press (एन्भिडिया, ओपनएआई, एन्थ्रोपिक, गुगल, माइक्रोसफ्ट, अमेजन, एप्पल, सामसङ, टेस्ला, स्पेसएक्स, डिपसिक). Model names: spell versions as words when ambiguous (`tts` field: "जेमिनाइ फोर लाइभ", "केथ्री पोइन्ट वन").
* **Numbers**: `ne` shows Devanagari/Latin digits for the eye; give a spelled-out `tts` field whenever a number has a decimal, a currency, a percent sign you are unsure about, or more than 4 digits (the G2P reads plain integers well, not "३.१", "$५२,३८०", "−१२%"). Currency: "बाउन्न हजार डलर", "११८ अर्ब रुपैयाँ".
* `en` = the on-screen English caption; **same number of sentences as `ne`** (the caption pill pages per sentence; `qa.py lint` warns on mismatch). Never put a full stop inside an English abbreviation followed by a space ("US", not "U.S.").
* Every `story` line needs `media` (list of fallbacks, first one that exists is shown), `big` (≤ 3 words/numbers shown as a pill on the picture) and `label` (≤ 4 words in the recap rail).
* **Pronunciation fixes** live in `script.json → pron` (string replace before TTS). When a word is mispronounced, fix it *here* first; only touch `sakhiya/g2p.py` for systematic patterns.

## 3. Media rules (real materials, always credited)

* Use **real** pictures, footage and sounds. Order of preference per line: (1) Wikipedia/Commons lead image of the entity (free licence, auto-credited), (2) publisher/press image only with an on-screen credit, (3) Pexels stock photo/video (credited), (4) never an icon-only slide.
* `prep_media.py` records licence + author for every Wikipedia/Commons image and refuses non-free licences. Every asset appears in the on-screen credit chip *and* in the outro credits panel.
* **Wikimedia downloads**: API calls use the bot UA; **file downloads need a browser UA** (the bot UA with a URL in it gets "Please honor our robot policy" 403 on originals). Already handled; keep it. Back off on 403/429, ≤ 3 threads.
* Stock footage must not be passed off as event footage: it is labelled "Video: <creator> / Pexels" and used as illustrative b-roll only. Real footage of the event (agency/primary source) wins when licensed.
* Video clips: ≤ 14 s, 30 fps, 1280 px frame sequence, ping-pong looped by the engine (no loop jump).
* **Real audio**: only as a *beat* in a scene's silent `pre` window (e.g. the Cell Broadcast alert tone in the Nepal-alert story, a rocket-launch rumble in the space story, keyboard typing in the OpenAI story). Max 2.6 s, −26 LUFS, faded in/out, hard-gated to 0.0 while Sakhiya speaks (`audio.py` asserts zero leak).
* Never: music beds, risers, whooshes, room tone, applause tracks, anything under speech.

## 4. Audio rules (voice-only, noise-free)

* Voice = **Sakhiya New v2b** via `VocaRenderer` (`docs/models_sakhiya_new2b`, FP16 ONNX, CPU). Default `rate 1.10`, `gap_sentence 0.40`, pitch range 1.14. Override the model for A/B with `SAKHIYA_MODEL_DIR=/path/to/model_dir`. The `cand_b_v2` build (HF `NikitHamal/sakhiya-v1-train/sakhiya_cand_b_v2/onnx`) is a drop-in candidate **only after** it is loaded through the same renderer and A/B-listened.
* Chain per sentence: prosody plan → de-esser/air polish → de-shutter ×2 → de-click → warm EQ → −16 LUFS. Programme master: gentle compressor → gain → **brick-wall limiter** (never "scale down to fit the peak": that silently drops loudness, Ep.2's first pass came out −17.5 LUFS).
* Gates (`qa.py audio`): programme −16 ±0.6 LUFS, peak ≤ −1.5 dBFS, **noise floor in non-speech gaps < −60 dBFS**, beat→speech leak = 0, pacing 1.3–3.8 words/s per line, subtitle blocks == lines.
* Listen anyway. Spot-listen at least: every number line, every acronym line, the first and last line, and the two slowest lines in `audio_report.json`.

## 5. Visual rules (M3 Expressive, real media first)

* Canvas engine (`web/core.js`, `theme.js`, `parts.js`, `engine.js`) + `web/scenes.js`: hello · story · numbers · outro. Tonal palette per scene hue; shape-wipe transitions; waveform/halo avatar reacts to the *real* audio peaks.
* Story layout: left = chips, kinetic English headline, Nepali sub-headline, recap rail (fills as points are read), sources line; right = **media frame** (cross-fades per line, Ken-Burns on stills, live frames for video), stat pill, credit chip. Bilingual caption pill at the bottom (y 936–1036): nothing else may enter that band.
* No CSS shadows/gradients, no emoji, Poppins + Noto Sans Devanagari only (Chromium/HarfBuzz shaping). The only canvas gradient is the dark scrim under the stat pill on the photo.
* **Always run `render.py --preview t1,t2,…` (≥ 9 frames: one per scene kind and a transition) and read the sheet before the full render.** Check: no text clipped, Devanagari conjuncts intact, media present (not the grey fallback box), credit chip readable.

## 6. Commands

```bash
# on the MoLab box (python = /tmp/uv-venv/bin/python; needs pyloudnorm soundfile; fonts: /work/video/fonts via `npm i @fontsource/poppins @fontsource/noto-sans-devanagari`)
cd /work/Sakhiya && git pull --rebase origin main
export TTS_ROOT=/work/tts                      # private repo: python package `sakhiya/` + docs/models_sakhiya_new2b
P=news/projects/epNN
python3 news/qa.py lint $P
python3 news/prep_media.py $P                  # assets + credits (re-runnable, cached per asset)
python3 news/audio.py $P                       # timeline.json, mix.wav (-16 LUFS), subtitles.srt, chapters.txt
python3 news/qa.py audio $P
python3 news/render.py $P --preview 3,25,60,120,200,300,420,560,690 --out /tmp/prev.jpg
python3 news/render.py $P --fps 30 --workers 12 --name nebians-news-epNN.mp4
python3 news/qa.py video $P $P/out/nebians-news-epNN.mp4
bash news/release.sh epNN                      # DRAFT GitHub release + HF upload (tokens come from the GIT_ASKPASS helper / /tmp/hf_token, never from git)
```

Secrets: never write tokens into tracked files, logs, reports or commit messages. `GIT_ASKPASS=/tmp/gitenv.sh` (git) and `/tmp/hf_token` (HF) live only in `/tmp` on the box.

## 7. Release

* Draft only. Title "NEBians News Ep.N (draft)". Assets: `.mp4`, `.srt` (bilingual), `chapters.txt`, `voice-only .mp3`, `poster.jpg`, `credits_full.json`, `script.json`.
* Back up to HF `NikitHamal/sakhiya-v1-train/nebians_news_epNN/` (final) and every 15 min while rendering (never 5 min: HF 429).
* Social copy: update `SOCIAL_CAPTIONS.md` (no links; Sakhiya is not open source).

## 7b. File size — HARD RULE: every release video < 50 MB (owner's order after Ep.2 shipped at 641 MB)

* `render.py` writes the **master** (CRF 15 JPEG-frame encode, ~7 Mbps, 600+ MB). The master is an intermediate: name it `master-epNN.mp4`, never upload it.
* `bash news/compress.sh <master> <outdir> nebians-news-epNN` makes the delivery files from the master: **AV1** (SVT-AV1 preset 4, main `nebians-news-epNN.mp4`) and **H.264** (`…-h264-compat.mp4`, x264 veryslow, tune animation, 2-pass). Both 1080p30, no downscale, no fps change, voice AAC 96 k stereo (the source is dual-mono, so no information is lost), colour converted once to limited-range BT.709 and tagged. Budget = `TARGET_BYTES` 48 MB → ≈ 430 kb/s video for 12 min.
* Why AV1 first: on a 40 s Ep.2 clip at 440 kb/s, PSNR vs master was x264 36.1 dB · x264+animation 37.0 · x265 38.2 · **SVT-AV1 40.5**. News graphics are flat vectors + slow Ken-Burns photos, ideal for AV1. Keep the H.264 file for old phones / editors.
* `qa.py video` fails any non-master file ≥ 50 MB, and `release.sh` aborts the same way. Ep.3+: if you add more footage and the quality drops, cut the length or lower `ABR` — do **not** raise `TARGET_BYTES` past 49 MB.
* Compression takes ≈ 40 min (4 cores) for AV1 + ≈ 15 min for H.264; launch detached. If the box is gone (Ep.2's box died with its renders), the release asset is the only copy of the master, so **never delete the master release asset before the replacement is verified**.

## 8. What Episode 2 taught us (do not repeat)

1. Wikimedia `upload.wikimedia.org` blocks the bot UA on originals → browser UA for downloads (fixed).
2. `-1 dBFS scale-to-fit` = −17.5 LUFS. Use compressor + limiter + measured gain (fixed).
3. Sentences with decimals/currency need an explicit `tts` string.
4. The renderer must `await prefetch(T)` before drawing (video frames are async-decoded); never preload every frame (OOM across 12+ workers).
5. Caption pages need equal Nepali/English sentence counts, otherwise the English line is not split with the audio.
6. 63 lines ≈ 11:50 at rate 1.10. Aim for ≤ 12:30; viewers drop after ~10 min, so put the biggest stories first and the "numbers" recap last.
7. Keep a per-episode `SOURCES.md` and note every claim that is a report rather than a fact.
8. Loudness must be measured on the **stereo** master (`lufs(mx)`, not `mx.mean(1)`): the mono-downmix reading is 3 LU lower than what players/`ffmpeg ebur128` see. `qa.py video` measures the muxed file; trust that one.
9. `render.py` is resumable (finished 20 s segments are kept): after a crash just rerun the same command.
10. `release.sh` makes a DRAFT by default; `PUBLISH=1 bash news/release.sh epNN` publishes when the owner asks for a release. Verify the release API lists all 7 assets afterwards.
11. Still missing for Ep.3: an ear check of numbers/English-derived words, event-specific licensed footage, and an A/B of `cand_b_v2` through `VocaRenderer`.
12. **Ep.2 shipped 641 MB** (render master uploaded as-is). Fixed in session 3: `compress.sh` + size gates (section 7b).
13. The MoLab box expires (HTTP 410 from `/api/sessions`). Release assets + this repo are the durable store; HF `sakhiya-v1-train` was full. Push renders/fixes to GitHub as soon as they exist.
