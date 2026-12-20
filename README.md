# Sakhiya · सखिया

Small Nepali text-to-speech models that run right in your browser. No server, no API key, and nothing gets uploaded.

**Sakhiya Laya & Sakhiya Studio Mini are out.** Clean, expressive Nepali voices that run entirely in the browser on CPU — from 58 KB up to 13.4 MB.

**Try it:** https://nikithamal.github.io/Sakhiya/ · **Compare voices:** https://nikithamal.github.io/Sakhiya/compare.html · **Integrate it:** [INTEGRATION.md](INTEGRATION.md) · **Download:** [Releases](https://github.com/NikitHamal/Sakhiya/releases/latest)

## Models

| Model | ID | Size | Parameters | Closed-loop WER / CER | Notes |
|---|---|---|---|---|---|
| **Sakhiya Studio Mini** (default) | `sakhiya-studio-mini` | 13.4 MB (ONNX) | 7.9 M | 13.78% / 2.88% | Near-Studio quality with 4-step Flow Matching + compact neural vocoder. |
| **Sakhiya Laya** | `sakhiya-laya` | 5.1 MB (ONNX) | 4.5 M | 9.78% / 2.44% | Compact & expressive source-filter voice with sub-10% closed-loop WER. |
| **Sakhiya 2** | `sakhiya-2` | 10.1 MB / 10.5 MB (ONNX / GGUF) | 9.7 M | 12.89% / 2.73% | Clear, natural Nepali speech with balanced pacing and pauses. |
| **Sakhiya 2 Lite** | `sakhiya-2-lite` | 1.58 MB / 1.12 MB (ONNX / GGUF) | 1.0 M | 14.22% / 3.47% | Good quality at about a tenth of the size. |
| **Sakhiya 2 Nano** | `sakhiya-2-nano` | 242 KB / 229 KB (ONNX / GGUF) | 152 K | 15.56% / 4.73% | Compact model for slow connections. |
| **Sakhiya 2 Femto** | `sakhiya-2-femto` | 93 KB / 58 KB (ONNX / GGUF) | 38 K | 17.78% / 4.73% | The smallest option. |

All six speak Nepali at 24 kHz on CPU with no server calls. Closed-loop WER and CER are measured on the same 32-prompt Nepali benchmark under production mastering. Smaller models trade naturalness for download speed. Names, abbreviations and unusual numbers can still trip them up, so double-check anything important.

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

## Repository

| Path | What |
|---|---|
| `docs/` | The website (GitHub Pages), the SDK (`sakhiya.js`, `sakhiya-worker.js`), the engine, and the models in `docs/models/` |
| `examples/node_say.js` | Synthesise WAV files from Node.js |
| `INTEGRATION.md` | Integration guide (also published as `docs/integrate.html`) |
| `LICENSE` | MIT, for the code |
| `LICENSE-MODELS.md` | Sakhiya Preview Model License, for the weights |

## License

Code is MIT. Model weights are under the [Sakhiya Preview Model License](LICENSE-MODELS.md): free for personal, educational and commercial use, credit "Voice by Sakhiya" with a link, no redistribution of modified weights, no training other models on them, no impersonation.

## Credits

Roman-to-Devanagari input uses the transliteration models in `docs/translit/`. Inference uses [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), loaded from jsDelivr.

Questions and bug reports: https://github.com/NikitHamal/Sakhiya/issues
