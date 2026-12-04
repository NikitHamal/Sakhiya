# Sakhiya v21 — what is running, what is measured, what is next

## Deliverables vs reality (no claim without a measurement)

| Ask | State | Evidence / where |
|---|---|---|
| Bilingual 9.7M, **same voice** in Nepali and English, switch mid-sentence | **Shipped (v20)** `Sakhiya-Bi` | WavLM own-cos of Sakhiya's English 0.987 (`docs/v20/spk_sim.json`); English WER 1.9 % |
| Nepali-only 9.7M | **Shipped** (`Sakhiya-New v2b`) | `docs/tiers.json` |
| English-only 9.7M | **Training on the CPU box (v21)**, not shipped | `scripts/v21_en_pipeline.sh`, live cards, snapshots every 250 steps |
| 250 KB Nepali-only | **Shipped (v20)**: 247,662 B INT8, 152 K params | `docs/models_sakhiya_nano250/`; 20k-step snapshot, no ear verdict yet |
| 100 KB Nepali-only | **Shipped (v20)**: 98,624 B INT8, 38 K params | `docs/models_sakhiya_femto100/`; same caveat |
| Overhaul Rasa-F / Sagar | **Not done.** Recipe exists (`--overhaul-speakers`: anchor both voices to Sakhiya's subspace), needs the 18 GB Rasa Nepali cache + a GPU | see "Next GPU session" |

## v21 English-only run (CPU, resumable)

* Start: bilingual teacher `voca_t13_bi81` (release `v18-ckpt`), 4 voice rows. Data: a 2,400-clip LJSpeech subset aligned with wav2vec2-espeak, English only.
* Identity: `SpeakerIdentityGuard` (weight 6) re-decodes LJ items as voice 2 and pulls them to the **real Sakhiya centroid** (900 aligned clips of her teacher corpus), so the English-only model keeps her timbre. Same mechanism that took her English own-cos from 0.846 to 0.987 in v18.
* Budget: 1,500 steps (measured ~8 s/step on 20 CPU cores, ~3.5 h), batch 8, lr 1.2e-4 (a fine-tune, not a from-scratch run). Snapshots every 250 steps: `inference_ema_step250/500/...`; `scripts/v21_snapshot_render.py --watch` renders ear-test clips (Sakhiya / Sagar / Rasa-F English, one Nepali, one code-switch) into the live MoLab cards.
* Promotion gate (all must hold before it enters `docs/tiers.json`): English WER (Whisper-small.en) ≤ the bilingual model's on the same 12 sentences; Sakhiya English own-cos ≥ 0.95 × her Nepali; raw G1 air/sibilance PASS (`scripts/g1_probe.py`); ONNX INT8 export parity; and an ear check. If the fine-tune does not beat the bilingual model, the honest outcome is "bilingual is the English model" and the run is discarded.

## Why the heavy items wait for a GPU

* 250 KB / 100 KB: distillation uses the online 9.7M teacher at every step plus a GAN and WavLM losses; on 20 CPU cores that is several seconds per step. 20k more steps ≈ a day. On a GPU box it is ~2 h with `scripts/rebuild_s17.sh` phase 5 (`--resume` from the shipped `inference_ema.pt`).
* Rasa voices: need the 18 GB `ai4bharat/Rasa` Nepali download and ~hours of wav2vec2 alignment.

## Next GPU session (ordered)
1. `scripts/rebuild_s17.sh` skips finished phases; bootstrap, then `bash scripts/v21_en_pipeline.sh` with `STEPS=12000 BS=16 LJ_N=13100 SAK_N=2214` for the full English-only run.
2. Students +20k steps from the final teacher (`--resume`), one trainer at a time.
3. `--overhaul-speakers` Rasa-F / Sagar fine-tune; compare against Sakhiya with the same G1 + identity gates; leave them as is if they do not clear the gates.
4. Re-gate, ear-test, promote in `docs/tiers.json`.

## Tooling added in v21
`scripts/v21_en_pipeline.sh` · `scripts/v21_snapshot_render.py` · `monitor/cards_v21.py` + `scripts/molab_install_v21.py` (live cards, audio embedded, `molab_check_cells.py` → `BAD: 0`) · `scripts/molab_keepalive.py` (idle guard, running).
