# Sakhiya v20 — status, evidence and plan

## What changed in this release (all measured on the MoLab CPU box, INT8 ONNX, `scripts/v20_bench.py`)

| Build | Params | Size | Languages | Voices |
|---|---|---|---|---|
| **Sakhiya-Bi** (`docs/models_sakhiya_bi/`) | 9.71 M | 10.11 MB | Nepali + English + code-switching in one sentence | Sakhiya, Sagar, Rasa-F |
| **Sakhiya-250KB** (`docs/models_sakhiya_nano250/`) | 152 K | 247,662 B | Nepali only | Sakhiya, Sagar, Rasa-F |
| **Sakhiya-100KB** (`docs/models_sakhiya_femto100/`) | 38 K | 98,624 B | Nepali only | Sakhiya, Sagar, Rasa-F |
| Sakhiya-New v2b (existing) | 9.71 M | 10.5 MB | Nepali only (the "Nepali-only 9M") | same |

* The bilingual teacher and both students were **not lost**: they are in the private repo `NikitHamal/tts`, GitHub release `v18-ckpt` (the earlier README note was wrong). They were recovered, benchmarked and shipped here.
* **One voice for both languages**: Sakhiya English own-cos (WavLM x-vector) 0.987, margin +0.011 (`docs/v20/spk_sim.json`); English WER of the shipped INT8 graph (Whisper-small.en, 12 sentences, raw): Sakhiya 1.9 %, Rasa-F 5.7 %, Sagar 6.6 %.
* Browser = Python: `scripts/js_parity_dump.js` + `scripts/v20_parity.py` → 10/10 identical token+stress sequences for Nepali, English and mixed text (numerals, acronyms, English LTS).
* Browser wiring: `docs/tts.js::sayBi` (bilingual graphs use their own 79-symbol table from `config.json`, neutral per-token controls, v2b long-form renderer for pause hierarchy / breath / room tone), `docs/app.js::setLangs` (English chip only on bilingual builds).
* The v2b audit fixes (tempo, function-word compression, pause hierarchy, breath + room tone, held tails, de-esser + air shelf) are unchanged and apply to all three new builds through `prosody.js::sayLong`.

## Honest gaps (not claimed as done)

1. **English-only 9M** is not trained yet. Plan: start from the bilingual teacher, fine-tune on English only with `SpeakerIdentityGuard` on (Sakhiya timbre must stay at own-cos ≥ 0.95 × her Nepali) — needs a GPU session (~12k steps, ~2.5 h on an RTX-class card).
2. **250 KB / 100 KB students** are the 20k-step snapshots. They pass the raw G1 air/sibilance gate (`docs/v20/report.json`, release `g1_render_*`) but nobody has listened to them yet; continue distillation to 40k+ steps from the final teacher.
3. **Code-switch quality** is measured only through English-word recall (≈ 76 %); more mined code-switch text and a language-embedding input are the next lever.
4. The teacher shipped here is the release `v18-ckpt` weights; the later cepstral-air-shelf calibration (`calibrate_voca_teacher.py`, git `432f292`) is not in any release. Re-running it needs the bilingual caches (HF `NikitHamal/sakhiya-v1-train`).

## Next GPU session (order)
1. `scripts/rebuild_s17.sh` bootstrap on the new box → pull `v18-ckpt` weights as warm start (do **not** retrain from scratch).
2. English-only fine-tune → ear test vs bilingual (same text, same voice).
3. Students: resume nano/femto from `inference_ema.pt` for +20k steps, one trainer at a time, back up with `scripts/hf_backup_deep.py` after the first snapshot.
4. Re-gate (G1 air/sibilance, WavLM identity, Whisper WER/CER) then promote in `docs/tiers.json`.
