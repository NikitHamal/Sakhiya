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

### npm / ES Module (TypeScript included)

```sh
npm install sakhiya
```

```ts
import Sakhiya, { type Voice } from "sakhiya";

let voice: Voice | undefined;
document.getElementById("listen")?.addEventListener("click", async () => {
  voice ||= await Sakhiya.load({ model: "sakhiya-laya" });
  const pb = voice.play("नमस्ते, म सखिया हुँ।");
  pb.on("state", (s) => console.log(s.state, s.currentTime, s.duration));
});
```

The npm package ships an ES Module wrapper and bundled TypeScript declarations (`index.d.ts`). When imported as an ES Module, `base` defaults to the hosted runtime at `https://nikithamal.github.io/Sakhiya/`; pass `base` and `ort` to `Sakhiya.load()` to self-host.

### Script tag (HTML)

```html
<button id="listen">सुन्नुहोस्</button>
<script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
<script>
  let voice;
  document.getElementById("listen").onclick = async () => {
    voice ||= await Sakhiya.load({ model: "sakhiya-laya" });   // downloads once, then cached on the device
    voice.play("नमस्ते, म सखिया हुँ।");                  // call from a click or tap
  };
</script>
```

That is the whole integration. `Sakhiya.load` starts a background worker, fetches the runtime and the model, and returns a voice. `voice.play` splits the text into sentences, synthesises them in the worker and plays them back without gaps, so the first sentence is audible while the rest is still being generated. The page stays responsive throughout.

Playing audio needs a user gesture (a click or tap) in every browser, so call `play` from an event handler.

## Models

| `model` | Name | Size | Parameters | Closed-loop WER / CER | Use it for |
|---|---|---|---|---|---|
| `sakhiya-laya` | Sakhiya Laya | 5.1 MB | 4.5 M | 9.78% / 2.44% | Default. Clean, natural and expressive. |
| `sakhiya-laya-v2` | Sakhiya Laya v2 | 5.2 MB | 4.5 M | — | Updated Nepali source-filter voice with smoother phrasing and cleaner pronunciation. |
| `sakhiya-laya-en` | Sakhiya Laya EN | 5.2 MB | 4.5 M | — | Compact English source-filter voice running in the browser. |
| `sakhiya-laya-bi` | Sakhiya Laya Bilingual | 4.8 MB | 4.5 M | 12.44% / 4.36% | One voice for Nepali, English, and mixed sentences. |
| `sakhiya-2-lite` | Sakhiya 2 Lite | 1.10 MB | 991 K | 9.33% / 2.29% | Clean Laya source-filter voice with sub-10% WER. |
| `sakhiya-2-lite-bi` | Sakhiya 2 Lite Bilingual | 1.1 MB | 1.0 M | 18.22% / 6.57% | Compact 1M bilingual Nepali and English voice with code switching. |
| `sakhiya-2` | Sakhiya 2 | 10.5 MB | 9.7 M | 12.89% / 2.73% | Larger voice from the earlier generation. |
| `sakhiya-2-nano` | Sakhiya 2 Nano | 237 KB | 178 K | 10.67% / 2.66% | Compact source-filter voice for slow connections. |
| `sakhiya-2-femto` | Sakhiya 2 Femto | 57 KB | 36 K | 18.67% / 5.02% | The smallest option. |

All nine run at 24 kHz on CPU (six Nepali voices, one English voice, and two bilingual Nepali and English voices, `sakhiya-laya-bi` and `sakhiya-2-lite-bi`). Smaller models are less natural and make more pronunciation mistakes. Pick `sakhiya-laya` (the default) for the best balance of clarity and download size, and let users switch if you want to offer a data-saver option.

## JavaScript SDK reference

### `Sakhiya.load(options) → Promise<Voice>`

| Option | Default | Meaning |
|---|---|---|
| `model` | `"sakhiya-laya"` | One of the model ids above. |
| `base` | folder of `sakhiya.js` (or hosted GitHub Pages URL via npm) | URL of the folder that contains the runtime files and `models/`. Set this when you self-host. |
| `ort` | jsDelivr ONNX Runtime Web 1.20.1 `dist/` | Override the ONNX Runtime Web asset folder when self-hosting. |
| `modelUrl` | `base + "models/<model>/"` | Override the model folder. |
| `onStatus(stage, detail)` | none | Called with `"runtime"`, `"model"` (with download progress), and `"roman"` updates. |

### `voice.play(text, options) → Playback`

Streams speech. Returns a `Playback` object with:

- `stop()`: stop audio playback immediately while allowing background synthesis to finish for export.
- `cancel()`: stop audio playback and cancel any remaining background worker synthesis.
- `pause()`: pause playback at the current position without discarding buffered audio.
- `resume()`: resume paused playback without re-synthesising (or replay from the start if already ended or stopped).
- `seek(seconds)`: jump to a position in seconds within the buffered audio timeline.
- `replay()`: replay the already-synthesised audio from `0` without calling the worker again.
- `getPcm16()`: return `{ pcm16, sampleRate }` for all buffered audio so far.
- `wavBlob()`: return an uncompressed WAV `Blob` for the buffered audio.
- `exportAudio(format, options)`: encode buffered audio locally as `"wav"`, `"mp3"`, or `"opus"` (with automatic WAV fallback).
- `done`: a promise that resolves on completion or stop and rejects on synthesis failure.
- `on(event, fn)`: events `start` (`{ latencyMs }`), `chunk` (`{ index, total, text, norm, buffer, duration }`), `state` (`{ state, currentTime, duration, bufferedDuration, estimatedDuration, bufferedChunks, totalChunks, bufferingComplete, synthesizing, currentChunkIndex }`), `end` (`{ stopped }`) and `error`.
- `playing`: `true` once audio has started and while actively playing.
- `paused`: `true` while playback is paused.
- `currentTime`: current playback position in seconds.
- `duration`: total buffered audio duration in seconds.
- `bufferedDuration`: total background-buffered audio duration in seconds.
- `estimatedDuration`: estimated full-utterance duration in seconds while buffering.
- `bufferedChunks`: number of sentence chunks synthesised and buffered so far.
- `totalChunks`: total number of sentence chunks in the utterance.
- `bufferingComplete`: `true` once all chunks have finished synthesising.
- `synthesizing`: `true` while background synthesis is still active.
- `currentChunkIndex`: zero-based index of the chunk currently playing.

Starting a new `play` cancels the previous one. Calling `voice.cancel()` cancels active playback and background synthesis.

### `voice.switchModel(options) → Promise<Voice>`

Switches the loaded model inside the existing Web Worker without terminating it. Accepts either a model id string (such as `"sakhiya-laya-en"`) or `{ model, modelUrl, expectedBytes, onStatus }`. Active playback is stopped and queued chunks are cancelled before the new model loads.

```js
await voice.switchModel("sakhiya-laya-en");
voice.play("Hello from Sakhiya.", { lang: "en" });
```

### `voice.speak(text, options) → Promise<Result>`

Synthesises the whole text and returns it without playing it. Use it to build a download button or to feed your own audio pipeline.

```js
const r = await voice.speak("आजको मुख्य समाचार");
r.samples      // Float32Array, mono
r.sampleRate   // 24000
r.duration     // seconds
r.ms           // synthesis time in milliseconds
r.rtf          // synthesis time divided by audio duration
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
| `lang` | `"ne"` \| `"en"` \| `"auto"` | `"ne"` treats everything as Nepali (English words are transliterated). `"en"` synthesises English text with the English voice (`sakhiya-laya-en`). `"auto"` routes English clauses separately. |

Text can be Devanagari, romanised Nepali ("ma ghar jadai chu"), or a mix. Numbers, dates and money are read out in Nepali. Romanised text can load additional transliteration models and the ONNX runtime on first use.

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
  Sakhiya.warm("sakhiya-laya");                                   // prefetch while the reader scrolls

  btn.onclick = async () => {
    if (playing && playing.playing) { playing.stop(); return; }
    btn.disabled = true; btn.textContent = "Loading…";
    try {
      voice ||= await Sakhiya.load({ model: "sakhiya-laya" });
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

Copy the runtime and each required model from the same revision of `docs/`.

```
/sakhiya/
  sakhiya.js  sakhiya-worker.js  gguf_session.js  laya_sf.js  g2p.js  voca_frontend.js
  prosody.js  mixed.js  roman.js  modelcache.js  tts.js
  data/frontend.json
  wasm/sakhiya_voca_wasm.js
  wasm/sakhiya_voca_wasm.wasm
  wasm/sakhiya_laya_wasm.js
  wasm/sakhiya_laya_wasm.wasm
  wasm/sakhiya_laya_wasm_relaxed.js    (optional, faster in newer browsers)
  wasm/sakhiya_laya_wasm_relaxed.wasm
  models/sakhiya-laya/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
  models/sakhiya-laya-v2/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
  models/sakhiya-laya-en/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
  models/sakhiya-laya-bi/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
  models/sakhiya-2-lite-bi/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
  models/sakhiya-2/{config.json, model.q8_0.gguf, model.int8.onnx}
  translit/  (complete directory for Roman input)
```

```html
<script src="/sakhiya/sakhiya.js"></script>
<script>Sakhiya.load({ model: "sakhiya-laya" }).then(v => v.play("..."));</script>
```

- `sakhiya.js` derives `base` from its own URL, so no further configuration is needed when the files sit together. If you serve the files from a different origin than your page (a CDN), enable CORS (`Access-Control-Allow-Origin: *`) on them. GitHub Pages already does.
- Serve the WASM binary as application/wasm. The default engine uses model.q8_0.gguf. Include model.int8.onnx for fallback if GGUF initialization fails.
- Revalidate config.json on each load. Change model_rev when replacing weights. The browser caches versioned weights with ?r= and removes older revisions after storage succeeds.
- Roman input and ONNX fallback load ONNX Runtime Web 1.20.1 from jsDelivr on demand. For local hosting, copy ort.wasm.min.js, ort-wasm-simd-threaded.mjs and ort-wasm-simd-threaded.wasm from the package’s dist folder and pass `ort: '/sakhiya/ort/'` to Sakhiya.load. Keep translit/ and its subfolders together.
- A strict Content-Security-Policy needs `worker-src blob:`, `script-src` for the runtime host, `connect-src` for the model host and `'wasm-unsafe-eval'`.

## Performance on phones

- **Nothing blocks the page.** Text processing, inference and waveform synthesis all run in a worker.
- **First audio in about a second** once the model is cached, because `play` starts with a single sentence.
- **One download.** The model and runtime are kept in Cache Storage and the HTTP cache, so repeat visits start offline-fast. Model weights range from 57 KB to 10.5 MB, plus the shared WASM runtime.
- **Warm early.** `Sakhiya.warm()` uses idle time and low priority, so it does not compete with your page.
- **Low-end devices.** Prefer `sakhiya-2-lite` where memory is tight. Load a voice only when the user asks for audio, and `dispose()` it when the player closes.
- **Threads.** The synthesis worker runs on one thread.

## Node.js

The same engine runs in Node with `onnxruntime-web`. See [`examples/node_say.js`](examples/node_say.js), which writes a WAV for each model:

```sh
npm i onnxruntime-web@1.20.1
node examples/node_say.js out
```

The text front end (normalisation, number reading, romanised input, phonemes) is written in JavaScript and lives in `docs/`. The models take phoneme ids, stress marks and per-token controls as input, so use the JavaScript front end, or port it, if you want to run the ONNX files from another language.

## Limits

- Nepali and English only across the nine shipped models: six Nepali voices (`sakhiya-laya`, `sakhiya-laya-v2`, `sakhiya-2-lite`, `sakhiya-2`, `sakhiya-2-nano`, `sakhiya-2-femto`), one English voice (`sakhiya-laya-en`) and two bilingual Nepali and English voices (`sakhiya-laya-bi`, `sakhiya-2-lite-bi`). Other languages are not supported yet.
- Each shipped model has a fixed speaker timbre; use `voice.switchModel()` to switch between the nine shipped voices.
- Names, abbreviations and unusual numbers can be mispronounced. Check anything important.
- Research preview: model files and behaviour can change between releases. Pin a release for production.

## License

Code: MIT. Model weights: [Sakhiya Preview Model License](LICENSE-MODELS.md). In short, you can use them for free in personal and commercial projects, you must credit "Voice by Sakhiya" with a link, and you may not redistribute modified weights, train other models on them, or impersonate people.
