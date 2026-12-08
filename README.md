# Sakhiya · सखिया

Small Nepali text-to-speech models that run right in your browser. No server, no API key, and nothing gets uploaded.

**Sakhiya Laya is the default voice:** clean, expressive Nepali in 4.7 MB, running entirely in the browser on CPU. The other voices go from 55 KB to 10.5 MB. A page also fetches the engine and its text rules once, about 1.3 MB compressed.

**Try it:** https://nikithamal.github.io/Sakhiya/ · **Compare voices:** https://nikithamal.github.io/Sakhiya/compare.html · **Integrate it:** [INTEGRATION.md](INTEGRATION.md) · **Download:** [Hugging Face](https://huggingface.co/NikitHamal)

## Models

| Model | ID | GGUF | ONNX | Parameters | Closed-loop WER / CER | Notes |
|---|---|---|---|---|---|---|
| **Sakhiya Laya** (default) | `sakhiya-laya` | 4.7 MB | 5.1 MB | 4.5 M | 11.11% / 2.81% | The clearest on long text with names, numbers and English words. |
| **Sakhiya Laya v2** | `sakhiya-laya-v2` | 4.8 MB | 5.2 MB | 4.5 M | 12.44% / 2.66% | A later training of Laya with its own phrasing. Newer, not more accurate. |
| **Sakhiya Laya EN** | `sakhiya-laya-en` | 4.8 MB | 5.2 MB | 4.5 M | not measured | English only. |
| **Sakhiya Laya Bilingual** | `sakhiya-laya-bi` | 4.8 MB | 5.2 MB | 4.5 M | 14.67% / 3.99% | One voice for Nepali, English, and mixed sentences. |
| **Sakhiya 2 Lite** | `sakhiya-2-lite` | 1.1 MB | 1.1 MB | 991 K | 10.22% / 2.29% | A small Nepali download that stays close to Laya. |
| **Sakhiya 2 Lite Bilingual** | `sakhiya-2-lite-bi` | 1.1 MB | 1.2 MB | 997 K | 18.22% / 5.10% | Nepali and English in a small download. |
| **Sakhiya 2** | `sakhiya-2` | 10.5 MB | 10.1 MB | 9.7 M | 15.56% / 3.25% | Larger voice from the earlier generation, and the only one that follows `pitch`. |
| **Sakhiya 2 Nano** | `sakhiya-2-nano` | 211 KB | 237 KB | 178 K | 11.56% / 2.73% | For slow connections. |
| **Sakhiya 2 Femto** | `sakhiya-2-femto` | 55 KB | 57 KB | 36 K | 21.33% / 5.32% | The smallest option. |

All nine run at 24 kHz on CPU with no server calls (six Nepali voices, one English voice, and two bilingual Nepali and English voices, `sakhiya-laya-bi` and `sakhiya-2-lite-bi`). Closed-loop WER and CER come from a speech recognizer listening to 32 Nepali prompts, measured on December 26, 2026 with the files that websites run. The [guide](INTEGRATION.md#models) also has a test on long text with names, numbers and English words, where Sakhiya Laya does best. Smaller models trade naturalness for download speed. Names, abbreviations and unusual numbers can still trip them up, so double-check anything important.

*(Older IDs like `"v2b"` and `"micro-am2"` still work as aliases for backward compatibility.)*

## Use it in a website

```html
<script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
<script>
  document.querySelector("button").onclick = async () => {
    const voice = await Sakhiya.load({ model: "sakhiya-laya" });
    voice.play("नमस्ते, म सखिया हुँ।");
  };
</script>
```

Synthesis runs in a Web Worker so the page stays smooth, and long text streams sentence by sentence so audio starts fast. `voice.stream()` hands you those sentences as sound for your own audio graph, and `play` takes an equalizer or analyser of yours as `destination`. See [INTEGRATION.md](INTEGRATION.md) for self-hosting, mobile tips, and Node.js.

## Use it in NVDA

`nvda/` holds an add-on that brings Sakhiya Laya Bilingual and Sakhiya 2 Lite to the [NVDA](https://www.nvaccess.org/) screen reader, offline and fast enough for everyday use. It is a beta: see [nvda/README.md](nvda/README.md).

## Repository

| Path | What |
|---|---|
| `docs/` | The website (GitHub Pages), the SDK (`sakhiya.js`, `sakhiya-worker.js`), the engine, and the models in `docs/models/` |
| `examples/node_say.js` | Synthesise WAV files from Node.js |
| `nvda/` | The NVDA add-on and its native speech engine |
| `INTEGRATION.md` | Integration guide (also published as `docs/integrate.html`) |
| `LICENSE` | MIT, for the code outside `nvda/` |
| `nvda/LICENSE` | GPL version 2, for the NVDA add-on (version 2 or later) |
| `LICENSE-MODELS.md` | Sakhiya Preview Model License, for the weights (noncommercial use only) |

## License

Code is MIT, except the NVDA add-on in `nvda/`, which is GPL version 2 or later as NVDA requires. Model weights are under the [Sakhiya Preview Model License](LICENSE-MODELS.md): free for noncommercial use only (personal, educational and research), credit "Voice by Sakhiya" with a link, no redistribution of modified weights, no training other models on them, no impersonation.

## Credits

Roman-to-Devanagari input uses the transliteration models in `docs/translit/`. Inference uses [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), loaded from jsDelivr.

Questions and bug reports: https://github.com/NikitHamal/Sakhiya/issues
