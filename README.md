# Sakhiya · सखिया

Small Nepali text-to-speech models that run right in your browser. No server, no API key, and nothing gets uploaded.

**Sakhiya Laya is the default voice:** clean, expressive Nepali in 5.1 MB, running entirely in the browser on CPU. The other voices go from 57 KB to 10.5 MB.

**Try it:** https://nikithamal.github.io/Sakhiya/ · **Compare voices:** https://nikithamal.github.io/Sakhiya/compare.html · **Integrate it:** [INTEGRATION.md](INTEGRATION.md) · **Download:** [Releases](https://github.com/NikitHamal/Sakhiya/releases/latest)

## Models

| Model | ID | Size | Parameters | Closed-loop WER / CER | Notes |
|---|---|---|---|---|---|
| **Sakhiya Laya** (default) | `sakhiya-laya` | 5.1 MB (ONNX) | 4.5 M | 9.78% / 2.44% | Compact & expressive source-filter voice with sub-10% closed-loop WER. |
| **Sakhiya Laya v2** | `sakhiya-laya-v2` | 5.2 MB / 4.8 MB (ONNX / GGUF) | 4.5 M | — | Updated Nepali source-filter voice with smoother phrasing and cleaner pronunciation. |
| **Sakhiya Laya EN** | `sakhiya-laya-en` | 5.2 MB (ONNX) | 4.5 M | — | Compact English source-filter voice running in the browser. |
| **Sakhiya Laya Bilingual** | `sakhiya-laya-bi` | 5.2 MB / 4.8 MB (ONNX / GGUF) | 4.5 M | 12.44% / 4.36% | One voice for Nepali, English, and mixed sentences. |
| **Sakhiya 2 Lite** | `sakhiya-2-lite` | 1.10 MB (ONNX) | 991 K | 9.33% / 2.29% | Clean Laya source-filter voice with sub-10% closed-loop WER. |
| **Sakhiya 2 Lite Bilingual** | `sakhiya-2-lite-bi` | 1.20 MB / 1.14 MB (ONNX / GGUF) | 1.0 M | 18.22% / 6.57% | Compact 1M bilingual Nepali and English voice with code switching. |
| **Sakhiya 2** | `sakhiya-2` | 10.1 MB / 10.5 MB (ONNX / GGUF) | 9.7 M | 12.89% / 2.73% | Larger voice from the earlier generation. |
| **Sakhiya 2 Nano** | `sakhiya-2-nano` | 237 KB (ONNX) | 178 K | 10.67% / 2.66% | Compact source-filter voice for slow connections. |
| **Sakhiya 2 Femto** | `sakhiya-2-femto` | 57 KB (ONNX) | 36 K | 18.67% / 5.02% | The smallest option. |

All nine run at 24 kHz on CPU with no server calls (six Nepali voices, one English voice, and two bilingual Nepali and English voices, `sakhiya-laya-bi` and `sakhiya-2-lite-bi`). Closed-loop WER and CER are measured on the same 32-prompt Nepali benchmark under production mastering. Smaller models trade naturalness for download speed. Names, abbreviations and unusual numbers can still trip them up, so double-check anything important.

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

Synthesis runs in a Web Worker so the page stays smooth, and long text streams sentence by sentence so audio starts fast. See [INTEGRATION.md](INTEGRATION.md) for self-hosting, mobile tips, and Node.js.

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
| `LICENSE-MODELS.md` | Sakhiya Preview Model License, for the weights |

## License

Code is MIT, except the NVDA add-on in `nvda/`, which is GPL version 2 or later as NVDA requires. Model weights are under the [Sakhiya Preview Model License](LICENSE-MODELS.md): free for personal, educational and commercial use, credit "Voice by Sakhiya" with a link, no redistribution of modified weights, no training other models on them, no impersonation.

## Credits

Roman-to-Devanagari input uses the transliteration models in `docs/translit/`. Inference uses [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), loaded from jsDelivr.

Questions and bug reports: https://github.com/NikitHamal/Sakhiya/issues
