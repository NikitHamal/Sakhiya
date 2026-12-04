# NEBians News — status

## Episode 2 Overhaul (Fri 4 Dec 2026) — window Sat 28 Nov – Fri 4 Dec 2026
* **Runtime & Pacing**: 10 scenes (cold open + 7 stories + 6 numbers + sign-off), 31 cohesive lines (17–29 words each, zero short-utterance chop), **396.19 s (6:36)**, 1080p30 — well under the 8-minute cap.
* **Voice & Audio**: Sakhiya New v2b (`models_sakhiya_new2b/model.fp16.onnx`, FP16, rate 1.10, pitch_shift −0.02, pitch_range 1.12) using the **clean GitHub Pages chain** (55 Hz DC/rumble HPF only — removed synthetic `_fill_air` noise injection, double `deshutter`, muffled 3.45 kHz cut, and dynamic `acompressor`).
  * G2P & loanword fixes (`script.json → pron` + `tts`) verified across every line via `phonemize_with_words` (e.g., `बिट्कोइन`, `डिप्सिक`, `साइबर्क्याब`, `स्याम्सुङ`, `वाशिंगटन`, `ब्रोड्कास्ट`, `चित्वन्`, `खेल्कुद`, `डट्स्`, `स्पेसेक्स्`).
  * Programme −15.92 LUFS, peak −2.90 dBFS, gap noise floor −240.0 dBFS, 2 real-sound beats (`launch`, `alert`) gated to 0.0 during speech.
* **Visuals & Media**: Redesigned Broadcast Editorial M3 Expressive layout (`news/web/scenes.js`, `parts.js`): clean studio header bar, alternating left/right story rhythm, inline key-stat spotlight card (no longer blocking footage), pure-white studio plates for official SVG/PNG company & model logos (zero HQ building stand-ins), Ken-Burns on real photos, and auto-fitted non-overflowing bilingual captions.
* **Delivery Size & CI/CD**: Direct 2-pass `libx264 -preset slow -tune animation` delivery encode targeting ~64 MB (`50–80 MB` max, no downscale, no fps drop) + `news/release_gh.py` (`gh release`) + `.github/workflows/news-render.yml` for GitHub CI rendering & releasing.
