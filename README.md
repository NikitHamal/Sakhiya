# Sakhiya · सखिया

Small Nepali text-to-speech models that run right in your browser. No server, no API key, and nothing gets uploaded.

**Sakhiya 2 is out.** Clearer voice, steadier pitch on consonants like स and छ, better pacing and natural pauses — still tiny and CPU-only.

**Try it:** https://nikithamal.github.io/Sakhiya/ · **Integrate it:** [INTEGRATION.md](INTEGRATION.md) · **Download:** [Releases](https://github.com/NikitHamal/Sakhiya/releases/latest)

## Models

| Model | Size (ONNX / GGUF) | Parameters | Notes |
|---|---|---|---|
| **Sakhiya Studio Mini** (default) | `13.7 MB` | 4-step Flow Matching + compact neural vocoder (browser WASM / CPU) |
| **Sakhiya Studio** | 56.1 MB (ONNX) | 41.5 M | Highest quality. 4-step Flow Matching + Vocos-24kHz neural vocoder in the browser. |
| **Sakhiya 2** | 10.11 MB / 10.52 MB | 9.7 M | Best quality. Natural pacing, pauses and cleaner consonants. |
| **Sakhiya 2 Lite** | 1.58 MB / 1.12 MB | 1.0 M | Good quality at about a tenth of the size. |
| **Sakhiya 2 Nano** | 242 KB / 322 KB | 152 K | For very slow connections. |
| **Sakhiya 2 Femto** | 93 KB / 58 KB | 38 K | The smallest option. |

All four speak Nepali (one voice, 24 kHz, CPU only, GGUF with an ONNX fallback). Smaller models trade naturalness for download speed. Names, abbreviations and unusual numbers can still trip them up, so double-check anything important.

*(Older IDs like `"v2b"` and `"micro-am2"` still work as aliases for backward compatibility.)*

## Use it in a website

```html
<script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
<script>
  document.querySelector("button").onclick = async () => {
    const voice = await Sakhiya.load({ model: "sakhiya-2" });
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
