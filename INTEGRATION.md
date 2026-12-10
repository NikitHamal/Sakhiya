# Integrating Sakhiya

Sakhiya runs in the visitor's browser. There is no API key, no server and no per-request cost. Your text is never uploaded.

- [Quick start](#quick-start)
- [Models](#models)
- [JavaScript SDK reference](#javascript-sdk-reference)
- [Example: "Listen to this article"](#example-listen-to-this-article)
- [Self-hosting](#self-hosting)
- [Performance on phones](#performance-on-phones)
- [Node.js](#nodejs)
- [Limits](#limits)
- [License](#license)

## Quick start

```html
<button id="listen">सुन्नुहोस्</button>
<script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
<script>
  let voice;
  document.getElementById("listen").onclick = async () => {
    voice ||= await Sakhiya.load({ model: "v2b" });   // downloads once, then cached on the device
    voice.play("नमस्ते, म सखिया हुँ।");                  // call from a click or tap
  };
</script>
```

That is the whole integration. `Sakhiya.load` starts a background worker, fetches the runtime and the model, and returns a voice. `voice.play` splits the text into sentences, synthesises them in the worker and plays them back without gaps, so the first sentence is audible while the rest is still being generated. The page stays responsive throughout.

Playing audio needs a user gesture (a click or tap) in every browser, so call `play` from an event handler.

## Models

| `model` | Name | Size (INT8) | Parameters | Use it for |
|---|---|---|---|---|
| `v2b` | Sakhiya v2b | 10.5 MB | 9.7 M | Best quality. News and long text. |
| `micro-am2` | Sakhiya Micro AM2 | 1.6 MB | 1.0 M | Good quality at a sixth of the size. |
| `nano` | Sakhiya Nano | 242 KB | 152 K | Very slow connections. |
| `femto` | Sakhiya Femto | 93 KB | 38 K | The smallest option. |

All four speak Nepali with one voice (Sakhiya) at 24 kHz. Smaller models are less natural and make more pronunciation mistakes. Pick `v2b` unless download size is a hard constraint, and let users switch if you want to offer a data-saver option.

## JavaScript SDK reference

### `Sakhiya.load(options) → Promise<Voice>`

| Option | Default | Meaning |
|---|---|---|
| `model` | `"v2b"` | One of the model ids above. |
| `base` | folder of `sakhiya.js` | URL of the folder that contains the runtime files and `models/`. Set this when you self-host. |
| `modelUrl` | `base + "models/<model>/"` | Override the model folder. |
| `onStatus(stage)` | none | Called with `"runtime"` and then `"model"` while loading. |

### `voice.play(text, options) → Playback`

Streams speech. Returns an object with:

- `stop()`: stop immediately and cancel the sentences that are still queued.
- `done`: a promise that resolves when playback ends or is stopped.
- `on(event, fn)`: events `start` (`{ latencyMs }`), `chunk` (`{ index, total, text }`), `end` and `error`.
- `playing`: `true` once audio has started and until it ends.

Starting a new `play` stops the previous one.

### `voice.speak(text, options) → Promise<Result>`

Synthesises the whole text and returns it without playing it. Use it to build a download button or to feed your own audio pipeline.

```js
const r = await voice.speak("आजको मुख्य समाचार");
r.samples      // Float32Array, mono
r.sampleRate   // 24000
r.duration     // seconds
r.blob()       // WAV Blob
r.url()        // object URL for an <audio> element or a download link
```

### Speech options

All are multipliers on the model's recommended delivery, so `1` is the default and you rarely need them.

| Option | Range | Effect |
|---|---|---|
| `speed` | 0.7 – 1.5 | Speaking rate. |
| `pause` | 0.3 – 2.5 | Length of pauses. |
| `expression` | 0.5 – 1.8 | How much the pitch moves. |
| `pitch` | −0.6 – 0.6 | Pitch offset (added, not multiplied). |
| `energy` | 0.6 – 1.5 | Loudness shaping. |
| `lang` | `"ne"` | `"ne"` treats everything as Nepali (English words are transliterated). `"auto"` routes English clauses separately. |

Text can be Devanagari, romanised Nepali ("ma ghar jadai chu"), or a mix. Numbers, dates and money are read out in Nepali. Romanised text loads an extra 20 MB transliteration model the first time it is used.

### Other

- `voice.stop()`: stop the current playback.
- `voice.dispose()`: terminate the worker and free memory. Call it when you are done with a voice.
- `Sakhiya.warm(model, base)`: fetch the runtime and model into the browser cache when the browser is idle, without starting a worker. Call it on page load so the first tap is fast.
- `Sakhiya.models`: id → `{ label, bytes, note }`.
- `Sakhiya.chunkText(text)`: the sentence splitter used by `play`.

## Example: "Listen to this article"

```html
<button id="listen" aria-pressed="false">🔊 सुन्नुहोस्</button>
<script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
<script>
  const btn = document.getElementById("listen");
  let voice, playing;
  Sakhiya.warm("v2b");                                   // prefetch while the reader scrolls

  btn.onclick = async () => {
    if (playing && playing.playing) { playing.stop(); return; }
    btn.disabled = true; btn.textContent = "Loading…";
    try {
      voice ||= await Sakhiya.load({ model: "v2b" });
      const article = document.querySelector("article").innerText;
      playing = voice.play(article);
      playing.on("start", () => { btn.disabled = false; btn.textContent = "■ रोक्नुहोस्"; });
      playing.on("end", () => { btn.textContent = "🔊 सुन्नुहोस्"; });
    } catch (e) { btn.disabled = false; btn.textContent = "Audio unavailable"; console.error(e); }
  };
</script>
```

Read the headline and the first paragraphs rather than the whole page if articles are long: synthesis is faster than real time on most devices, but a very long article still takes a while to finish generating.

## Self-hosting

Everything the SDK needs is static files. Download `sakhiya-web-runtime.zip` and the model zips from the [releases page](https://github.com/NikitHamal/Sakhiya/releases), then lay them out like this:

```
/sakhiya/
  sakhiya.js  sakhiya-worker.js  g2p.js  voca_frontend.js  prosody.js
  mixed.js  roman.js  modelcache.js  tts.js
  data/frontend-core.json  data/frontend-roman.json   (data/frontend.json optional fallback)
  models/v2b/{config.json, model.int8.onnx}
  models/nano/{config.json, model.int8.onnx}
```

```html
<script src="/sakhiya/sakhiya.js"></script>
<script>Sakhiya.load({ model: "v2b" }).then(v => v.play("..."));</script>
```

- `sakhiya.js` derives `base` from its own URL, so no further configuration is needed when the files sit together. If you serve the files from a different origin than your page (a CDN), enable CORS (`Access-Control-Allow-Origin: *`) on them. GitHub Pages already does.
- Only `model.int8.onnx` is loaded. If you want `model.fp16.onnx` to run the models offline elsewhere, download it from the [GitHub Releases](https://github.com/NikitHamal/Sakhiya/releases) page.
- Serve `.onnx`, `.js` and `.json` with gzip or brotli and `Cache-Control: public, max-age=31536000, immutable` (rename files or add `?v=` when you update).
- The ONNX Runtime Web files (`ort.wasm.min.js` and a 11 MB `.wasm`) load from jsDelivr by default. To host them yourself, copy them from `onnxruntime-web@1.20.1/dist/` and pass `ort: "/sakhiya/ort/"` to `Sakhiya.load`.
- A strict Content-Security-Policy needs `worker-src blob:`, `script-src` for the runtime host, `connect-src` for the model host and `'wasm-unsafe-eval'`.

## Performance on phones

- **Nothing blocks the page.** Text processing, inference and waveform synthesis all run in a worker.
- **First audio in about a second** once the model is cached, because `play` starts with a single sentence.
- **One download.** The model and runtime are kept in Cache Storage and the HTTP cache, so repeat visits start offline-fast. The ONNX runtime is the largest piece (about 11 MB, shared by all four models); the model itself is 93 KB to 10.5 MB.
- **Warm early.** `Sakhiya.warm()` uses idle time and low priority, so it does not compete with your page.
- **Low-end devices.** Prefer `micro-am2` where memory is tight. Load a voice only when the user asks for audio, and `dispose()` it when the player closes.
- **Threads.** The runtime uses one thread by default. If your site is cross-origin isolated (COOP and COEP headers) it uses up to four.

## Node.js

The same engine runs in Node with `onnxruntime-web`. See [`examples/node_say.js`](examples/node_say.js), which writes a WAV for each model:

```sh
npm i onnxruntime-web@1.20.1
node examples/node_say.js out
```

The text front end (normalisation, number reading, romanised input, phonemes) is written in JavaScript and lives in `docs/`. The models take phoneme ids, stress marks and per-token controls as input, so use the JavaScript front end, or port it, if you want to run the ONNX files from another language.

## Limits

- Nepali only. English words are read with Nepali phonetics.
- One voice.
- Names, abbreviations and unusual numbers can be mispronounced. Check anything important.
- Research preview: model files and behaviour can change between releases. Pin a release for production.

## License

Code: MIT. Model weights: [Sakhiya Preview Model License](LICENSE-MODELS.md). In short, you can use them for free in personal and commercial projects, you must credit "Voice by Sakhiya" with a link, and you may not redistribute modified weights, train other models on them, or impersonate people.
