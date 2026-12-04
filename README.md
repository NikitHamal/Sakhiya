# Sakhiya

Live demo: https://nikithamal.github.io/Sakhiya/

On-device Nepali + Sanskrit text-to-speech. Everything on the page runs in the browser (onnxruntime-web, single thread, no upload).

## What you can listen to / use

* **Studio** – pick any build, then a voice (Sakhiya, Sagar, Rasa Female on the v2b / 1M builds), type text, Speak. Roman input works.
* **Compare** – pick any two builds and hear the same sentences, level-matched (558 pre-rendered clips, all present).
* **Bench / Clip library** – pronunciation bench and sample clips.

Builds shipped in `docs/tiers.json`: Sakhiya-Bi (EN+NE), Sakhiya-250KB, Sakhiya-100KB (v20, verified through the real `tts.js` path in Node + ONNX; not yet in a Chromium run), Sakhiya-New v2b (default), v2c, v2, New, Micro v2b, Micro-1M A / A2, Pico-1M B, Sakhiya-One (Vocos), V1.

## NEBians News (weekly Friday video, voiced by Sakhiya)

Pipeline, guidelines and episode sources live in [`news/`](news/): read [`news/GUIDELINES.md`](news/GUIDELINES.md) first, status in [`news/STATUS.md`](news/STATUS.md). Episode 2 (4 Dec 2026) is `news/projects/ep02`.

## v20: one Sakhiya voice in Nepali **and** English, plus 250 KB / 100 KB Nepali models

Added to `docs/tiers.json` (and to the Studio / `v20.html` listening page):

| Build | Params | INT8 size | Notes |
|---|---|---|---|
| **Sakhiya-Bi** | 9.71 M | 10.11 MB | Nepali + English + code-switching, same three voices (Sakhiya / Sagar / Rasa-F); English WER (Whisper-small.en, INT8 graph) Sakhiya 1.9 %, WavLM own-cos of Sakhiya's English 0.987 |
| **Sakhiya-250KB** | 152 K | 247,662 B | Nepali only, 3 voices |
| **Sakhiya-100KB** | 38 K | 98,624 B | Nepali only, 3 voices |

These were **recovered, not retrained**: the bilingual teacher and both students live in the private research repo (`NikitHamal/tts`, GitHub release `v18-ckpt`). The previous note here that they were unrecoverable was wrong. Evidence, gaps and the next GPU plan: [`docs/V20_PLAN.md`](docs/V20_PLAN.md). English-only 9M is **not** trained yet.

Tooling in this repo: `scripts/molab_exec.py` (run code on a MoLab box over REST), `scripts/molab_keepalive.py` (idle-timeout guard), `scripts/molab_install_v20.py` + `monitor/cards_v20.py` (live refreshing cards with playable audio), `scripts/v20_bench.py`, `scripts/js_parity_dump.js` + `scripts/v20_parity.py` (browser vs Python G2P parity), `scripts/node_say_test.js` (real `tts.js` path in Node).

## v21 (in progress): English-only 9.7M on the CPU box

* Status of every ask, with evidence and gaps: [`docs/V21_PLAN.md`](docs/V21_PLAN.md).
* English-only 9.7M: warm-start from the bilingual teacher, English data only, WavLM identity guard so Sakhiya stays Sakhiya. Running on the MoLab CPU box (`scripts/v21_en_pipeline.sh`, ~8 s/step, 1,500 steps); promotion gates in `scripts/v21_en_gate.sh` (G1 air/sibilance, English WER, speaker identity). **Not in `docs/tiers.json` until it passes the gates and an ear check.**
* Not done and not claimed: 250 KB / 100 KB ear verdicts and longer distillation, Rasa-F / Sagar overhaul (both need a GPU session, recipe in the plan).
* Live cards: `monitor/cards_v21.py` + `scripts/molab_install_v21.py` (training progress, per-snapshot audio, jobs). Idle guard: `scripts/molab_keepalive.py`.

## v22 (running on a 96 GB GPU box): expressive Sakhiya, `<laugh>` and friends, 250 KB / 100 KB refresh

Scope (bilingual and the Rasa-F / Sagar polish are dropped): make the 9.7M Nepali Sakhiya **more human, more natural, better on general text and numbers**, add **non-verbal tags**, and refresh the **250 KB** and **100 KB** students.

* **Tags** (Studio shows tag chips when the selected build has them; inline in any text): `<laugh>` `<chuckle>` `<sigh>` `<hmm>` `<uhhuh>` `<surprise>` `<huh>`. Example: `तिमीले त मलाई हँसाइहाल्यौ <laugh> ल अब काममा लागौं।` The tag tokens are new symbols (ids 61-67) in the 9.7M model; the browser renders speech and tag items separately and stitches them (`tts.js: sayTags`), the Python frontend (`sakhiya.voca.frontend.phonemize_with_tags`) builds the joint token sequence exactly like the training composites.
* **How the laugh is learned** (no real laughter exists in her voice): the OmniVoice-Sakhiya teacher (`[laughter]`, `[sigh]`, `[dissatisfaction-hnn]`, `[confirmation-en]`, `[surprise-*]`, `[question-*]`) renders banks of non-verbal clips in her timbre; `scripts/v22/v22_tags.py` splices them between aligned Sakhiya speech (A tag B / A tag / tag B / tag) with exact token / duration / mel / F0 bookkeeping. This is teacher-synthesised laughter: how natural it sounds is for your ears to judge, not claimed here.
* **General text and pronunciation**: +9k Wikipedia sentences, +2.5k number / date / money / unit / transliterated-tech sentences (जीपीटी, क्यूआर कोड, मेगावाट, ४५० ...), +800 conversational / question / exclamation lines, all rendered ~10 % faster than v2 (the "too slow" audit), then alignment-filtered by wav2vec2 posteriors (the filter is the ASR check).
* **Humanness losses** from v2c stay on (F0/energy modulation, ending-slope diversity, tempo contrast); a +3.2 dB cepstral air shelf is folded into the vocoder at packaging for the "rolled-off top end" note.
* **Students**: 250 KB and 100 KB warm-started from the v20 students (release `v18-ckpt`), +20k steps, online KD from the new 9.7M snapshot, Sakhiya-only data.
* **Publishing is gated and automatic** (`scripts/v22/v22_ship.sh`): a tier is only added to `docs/tiers.json` if its output gate passes (finite, non-silent, plausible durations, tags 0.3-4.5 s). v2b / v2c / v2 stay in `tiers.json` for A/B. Results land on `docs/v22.html`.
* Live cards, backups (HF `NikitHamal/sakhiya-v1-train/v22/` and GitHub release `v22-ckpt` of the private research repo) and every script are in the private repo under `scripts/v22/` and `monitor/cards_v22.py`.

### v22 run status (GPU box, 11 h session)

* **What runs now**: the 9.7M teacher (`voca_v22_t`, 32,000 steps, batch 32, LR half-life 12k) and both students (`voca_v22_nano250`, `voca_v22_femto100`, 30,000 steps each, online KD from the new 9.7M snapshot) train **concurrently on one RTX PRO 6000**. Alone the teacher ran at ~4 it/s and left the GPU 94 % idle (single-core bound), so the three-at-once schedule is the efficient one; with all three the GPU is saturated (~1.4 it/s each) and speeds up as runs finish. The first plan (16k steps) was extended because the session had far more time than it needed.
* **Gated, automatic publishing** (`scripts/v22_finalize.sh`): an interim gated ship when the teacher passes step 12,000, a final one when all three runs end, then Kaggle backup and a flush of the HF / GitHub-release daemon. A build that fails its output gate is not published; v2b / v2c / v2 / v20 builds stay in `tiers.json` for A/B.
* **Backups**: Hugging Face `NikitHamal/sakhiya-v1-train/v22/` and GitHub release `v22-ckpt` (private research repo) every 5 min while training; private Kaggle dataset `iamnikithamal/sakhiya-v22-ckpt` (`scripts/v22_kaggle.py`) at interim and final.
* **Teacher clips**: the live board has a *Teacher clips* card (OmniVoice-Sakhiya renders of numbers, conversation, Wikipedia text and the laugh / sigh / hmm / uhhuh / surprise / huh banks) so the sources the 9.7M model learns from can be heard next to the student snapshots.
* **Hugging Face clean-up**: nothing was deleted. Uploads are succeeding, no quota error occurred, and every remaining repo is either a research backup, a training corpus, or another project's checkpoint (Shrota). Deleting those is irreversible and was not needed to fit v22.
* `scripts/v22_students.sh` starts the two students (the pipeline's built-in student launcher had a shell-quoting bug in the checkpoint download, and the two students must not write `gates.json` in the same second).

## v23 (running): corrected tag bank, then an unattended phase 2

* **What was wrong in v22**: the `<sigh>` clips came from OmniVoice `[sigh]` and were laughs / tones (spectral centroid 1.25 kHz vs 0.58 kHz for real sighs), most other tags sounded alike. v23 resets the tag rows and retrains on a corrected bank: `<laugh>` / `<chuckle>` from the original OmniVoice-Sakhiya `[laughter]` bank, `<sigh>` from a parametric breathy sigh (`scripts/v23/v23_sigh_dsp.py`), `<hmm>` `<uhhuh>` `<surprise>` `<huh>` chosen by acoustic rules so they differ. Not claimed natural until it is listened to.
* **Which step is which model**: v22_t (retired, wrong tags) -> v23_t (9.7M, 26,000 steps) -> v23b_t (+6,000 steps). Students: v22_nano250 / v22_femto100 (stage 1, KD from a v22 step-4000 teacher) -> v23_nano250 / v23_femto100 (stage 2, 10,000 steps, KD from the best v23_t snapshot). The live MoLab "lineage" card shows this with current steps.
* **Unattended plan** (`scripts/v23/v23_finalize.sh`, `scripts/v23/v23_phase2.sh`): gated `v23` ship when the runs end, then phase 2, then a gated `v23b` ship at the latest by 04:35 UTC (`docs/v23b.html`, tiers `*_v23b`). `v23` stays the default; `v23b` is for A/B. A tier that fails its output gate is not published. Checkpoints are backed up every 5 min (HF, GitHub release `v22-ckpt` of the private research repo) and to Kaggle at each ship.

## Honest status after the GPU box expired (read this before trusting any claim above)

* **Laugh / tags are NOT working.** The shipped v23 `tag_eval` (`docs/models_sakhiya_v23/size.json`) scores a standalone `<laugh>` at laugh=0.001 / sigh=0.245 / gasp=0.228 with an audio classifier, i.e. it is not laughter. `<chuckle>`, `<sigh>`, `<hmm>`, `<uhhuh>`, `<surprise>`, `<huh>` are also weak or indistinguishable. The ship gate only checked "finite, non-silent, plausible duration", so it let these through. Treat tags as experimental. A real fix needs a real laughter/sigh source (the earlier OmniVoice teacher bank was the only one that sounded right, per listening), a per-tag classifier gate that must pass before publishing, and a new GPU session.
* **250 KB / 100 KB sizes are real.** Measured from the files in this repo: `model.int8.onnx` is 247,662 B (152,134 params) and 98,624 B (38,222 params); each is a single graph that outputs the waveform, with no extra vocoder file. Re-rendered through the real `docs/tts.js` path in Node + onnxruntime-web: 4.5 s of speech from the 100 KB model, finite, non-silent (rms 0.14), RTF well under real time.
* **"Clean" is not measured.** `tiers.json` has `utmos`/`ne_pcer` = null for these tiers. No MOS, intelligibility or listening-test number exists for them, and I cannot listen to audio. Whether the voice is clean is your ear's call.
* **"Beat other tiny TTS" is NOT established.** No head-to-head with any other small TTS was run, so no such claim is supported. The only defensible statement is the size/speed above. A fair comparison needs the same sentences, a Nepali ASR round-trip CER for each model, and blinded listening.
