# Sakhiya · सखिया

Small Nepali text-to-speech models that run entirely in the browser. No server, no API key, nothing uploaded.

**Research preview.** Five models are free to use while the research continues.

**Try it:** https://nikithamal.github.io/Sakhiya/ · **Integrate it:** [INTEGRATION.md](INTEGRATION.md) · **Download:** [Releases](https://github.com/NikitHamal/Sakhiya/releases/latest)

## Models

| Model | Size (INT8) | Parameters | Notes |
|---|---|---|---|
| **Sakhiya v3** | 14.8 MB | 9.3 M | Newest and most natural (default). Clean, warm studio-quality voice with fixed pronunciation. |
| **Sakhiya v2b** | 10.5 MB | 9.7 M | Previous flagship. Natural pacing, pauses and emphasis. |
| **Sakhiya Micro AM2** | 1.6 MB | 1.0 M | Good quality at a fraction of the size. |
| **Sakhiya Nano** | 242 KB | 152 K | For very slow connections. |
| **Sakhiya Femto** | 93 KB | 38 K | The smallest option. |

All five: Nepali, one voice, 24 kHz, a single ONNX graph, CPU only. Smaller models are less natural and mispronounce more. Names, abbreviations and unusual numbers can be wrong, so check anything important.

## Use it in a website

```html
<script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
<script>
  document.querySelector("button").onclick = async () => {
    const voice = await Sakhiya.load(); // defaults to "v3"
    voice.play("नमस्ते, म सखिया हुँ।");
  };
</script>
```

Synthesis runs in a Web Worker, so the page stays responsive, and long text is streamed sentence by sentence so audio starts quickly. The full guide covers the SDK, self-hosting, performance on phones and Node.js: [INTEGRATION.md](INTEGRATION.md).

## Repository

| Path | What |
|---|---|
| `docs/` | The website (GitHub Pages), the SDK (`sakhiya.js`, `sakhiya-worker.js`), the engine, and the five models in `docs/models/` |
| `examples/node_say.js` | Synthesise WAV files from Node.js |
| `INTEGRATION.md` | Integration guide (also published as `docs/integrate.html`) |
| `LICENSE` | MIT, for the code |
| `LICENSE-MODELS.md` | Sakhiya Preview Model License, for the weights |

## License

Code is MIT. Model weights are under the [Sakhiya Preview Model License](LICENSE-MODELS.md): free for personal, educational and commercial use, credit "Voice by Sakhiya" with a link, no redistribution of modified weights, no training other models on them, no impersonation.

## Credits

Roman-to-Devanagari input uses the transliteration models in `docs/translit/`. Inference uses [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), loaded from jsDelivr.

Questions and bug reports: https://github.com/NikitHamal/Sakhiya/issues
