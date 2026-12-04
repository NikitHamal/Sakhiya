# NEBians News — status

## Episode 2 Overhaul (Fri 4 Dec 2026) — window Sat 28 Nov – Fri 4 Dec 2026
* **Runtime & Pacing**: 10 scenes (cold open + 7 stories + 6 numbers + sign-off), 31 bilingual 2-sentence lines (balanced 10–14 word clauses separated by crisp sentence pauses, `"म सखिया, र ..."`), **465.0 s (7:45)** at 1080p30 — safely under the 8-minute ceiling.
* **Voice & Audio**: Sakhiya New v2b (`models_sakhiya_new2b/model.fp16.onnx`, FP16, rate 1.07, pitch_shift −0.02, pitch_range 1.12, gap_sentence 0.40s) with gentle broadcast vocal compression (`acompressor`), consonant presence EQ (`+1.8 dB @ 2.4 kHz`, `+1.0 dB @ 3.6 kHz`), and brick-wall peak limiting — zero synthetic noise injection.
  * Programme **−15.55 LUFS** (muxed **−15.5 LUFS**), true-peak **−2.1 dBFS**, gap noise floor **−240.0 dBFS**, 2 real-sound beats (`launch`, `alert`) gated cleanly (`0.0` leak).
* **Visuals & Media (Ep.1 Material 3 Expressive Style)**: Light pastel M3 Expressive scenes (`theme.js`, `parts.js`, `scenes.js`) with morphing tonal shapes, wavy M3 progress track, **Poppins** typography across all headings/chips/pills/stats (Nepali text strictly inside the bottom synced subtitle pill), portrait head-crop framing, and cached real photos + official company/model logos (`33` media assets, zero video footage).
* **Delivery Size & CI/CD**: 2-pass `libx264 -preset slow -tune animation` targeting 64 MB -> **61.1 MB** (`1920x1080`, `30 fps`, `QA LINT/AUDIO/VIDEO PASSED`), uploaded via `gh release` (`news-ep02`) + `.github/workflows/news-render.yml`.
