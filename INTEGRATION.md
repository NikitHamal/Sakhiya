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
npm install github:NikitHamal/Sakhiya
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

The package is not on the npm registry yet, so install it from this repository. It holds an ES Module wrapper and TypeScript declarations (`index.d.ts`), no weights. When imported as an ES Module, `base` defaults to the hosted runtime at `https://nikithamal.github.io/Sakhiya/`; pass `base` and `ort` to `Sakhiya.load()` to self-host.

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

| `model` | Name | GGUF | ONNX | Parameters | Closed-loop WER / CER | Use it for |
|---|---|---|---|---|---|---|
| `sakhiya-laya` | Sakhiya Laya | 4.7 MB | 5.1 MB | 4.5 M | 11.11% / 2.81% | Default. The clearest on long text with names, numbers and English words. |
| `sakhiya-laya-v2` | Sakhiya Laya v2 | 4.8 MB | 5.2 MB | 4.5 M | 12.44% / 2.66% | A later training of Laya with its own phrasing. Newer, not more accurate: listen to both. |
| `sakhiya-laya-en` | Sakhiya Laya EN | 4.8 MB | 5.2 MB | 4.5 M | not measured | English only. |
| `sakhiya-laya-bi` | Sakhiya Laya Bilingual | 4.8 MB | 5.2 MB | 4.5 M | 14.67% / 3.99% | Nepali and English, also inside one sentence. |
| `sakhiya-2-lite` | Sakhiya 2 Lite | 1.1 MB | 1.1 MB | 991 K | 10.22% / 2.29% | A small Nepali download that stays close to Laya. |
| `sakhiya-2-lite-bi` | Sakhiya 2 Lite Bilingual | 1.1 MB | 1.2 MB | 997 K | 18.22% / 5.10% | Nepali and English in a small download. |
| `sakhiya-2` | Sakhiya 2 | 10.5 MB | 10.1 MB | 9.7 M | 15.56% / 3.25% | Larger voice from the earlier generation. The only one that follows `pitch`. |
| `sakhiya-2-nano` | Sakhiya 2 Nano | 211 KB | 237 KB | 178 K | 11.56% / 2.73% | For slow connections. |
| `sakhiya-2-femto` | Sakhiya 2 Femto | 55 KB | 57 KB | 36 K | 21.33% / 5.32% | The smallest option. |

All nine run at 24 kHz on CPU (six Nepali voices, one English voice, and two bilingual Nepali and English voices, `sakhiya-laya-bi` and `sakhiya-2-lite-bi`). The browser downloads the GGUF file; the ONNX files are the fallback. Smaller models are less natural and make more pronunciation mistakes. Pick `sakhiya-laya` (the default) for the best balance of clarity and download size, and let users switch if you want to offer a data-saver option.

The error rates come from a speech recognizer listening to 32 short Nepali prompts. Lower is clearer, a point or two means little, and none of it says how pleasant a voice is. Try your own text before you choose.

Short prompts are the easy part. The same recognizer also listened to ten paragraphs of 17 to 24 seconds that mix names, numbers and English words such as मिटिङ and अफिस. The columns show how many words it got wrong, and how many of the names, numbers and English words it wrote down.

| `model` | Words wrong | Names | Numbers | English words |
|---|---|---|---|---|
| `sakhiya-laya` | 13.2% | 81% | 86% | 89% |
| `sakhiya-laya-bi` | 13.7% | 77% | 89% | 87% |
| `sakhiya-laya-v2` | 14.9% | 74% | 92% | 87% |
| `sakhiya-2` | 15.4% | 68% | 78% | 89% |
| `sakhiya-2-lite-bi` | 17.1% | 65% | 83% | 89% |
| `sakhiya-2-lite` | 17.9% | 68% | 81% | 85% |
| `sakhiya-2-nano` | 18.2% | 71% | 89% | 84% |
| `sakhiya-2-femto` | 26.9% | 55% | 83% | 67% |

With the English words in Latin letters (meeting, office), `sakhiya-laya-bi` got 17.7% wrong and `sakhiya-2-lite-bi` 20.5%. The recognizer makes mistakes of its own, so compare the voices with each other. Both tests were run on December 26, 2026 with the files and the worker that websites use: `node eval/shipped_voice_eval.mjs --set long`.

## JavaScript SDK reference

### `Sakhiya.load(options) → Promise<Voice>`

| Option | Default | Meaning |
|---|---|---|
| `model` | `"sakhiya-laya"` | One of the model ids above. |
| `base` | folder of `sakhiya.js` (or hosted GitHub Pages URL via npm) | URL of the folder that contains the runtime files and `models/`. Set this when you self-host. |
| `ort` | jsDelivr ONNX Runtime Web 1.20.1 `dist/` | Override the ONNX Runtime Web asset folder when self-hosting. |
| `modelUrl` | `base + "models/<model>/"` | Override the model folder. |
| `pronunciations` | `[]` | Default custom word and phrase alias rules applied by this voice before normalization. |
| `onStatus(stage, detail)` | none | Called with `"runtime"`, `"model"` (with download progress), and `"roman"` updates. |

### `voice.play(text, options) → Playback`

Streams speech. Besides the [speech options](#speech-options) it takes `destination` (an `AudioNode` of yours), `context` (an `AudioContext` of yours) and `lookahead` (pieces to make ahead, 64). Returns a `Playback` object with:

- `stop()`: stop audio playback immediately while allowing background synthesis to finish for export.
- `cancel()`: stop audio playback and cancel any remaining background worker synthesis.
- `pause()`: pause playback at the current position without discarding buffered audio.
- `resume()`: resume paused playback without re-synthesising (or replay from the start if already ended or stopped).
- `seek(seconds)`: jump to a position in seconds within the buffered audio timeline.
- `replay()`: replay the already-synthesised audio from `0` without calling the worker again.
- `getPcm16()`: return `{ pcm16, sampleRate }` for all buffered audio so far.
- `wavBlob()`: return an uncompressed WAV `Blob` for the buffered audio.
- `exportAudio(format, options)`: encode buffered audio locally as `"wav"`, `"mp3"`, or `"opus"` (with automatic WAV fallback).
- `exportCaptions(format)`: format buffered sentence timings locally as `"srt"`, `"vtt"`, or `"json"`, returning `{ blob, text, format, mimeType, ext }` (also available standalone as `Sakhiya.formatCaptions(segments, format)`).
- `regenerateChunk(index, overrides)`: re-synthesise a single buffered chunk in place with optional `{ text, model, ...speechOptions }` overrides, splice its PCM16 audio into the take, recalculate downstream timestamps, reschedule active playback if needed, emit `chunkUpdated` and `state`, and resolve to the updated `PlaybackSegment`.
- `segments`: read-only array of defensive copies of `{ index, text, norm, startTime, endTime, duration, speechDuration, pause }` for all rendered chunks.
- `done`: a promise that resolves on completion or stop and rejects on synthesis failure.
- `on(event, fn)`: events `start` (`{ latencyMs }`), `chunk` (`{ index, total, text, norm, buffer, pcm16, sampleRate, startTime, endTime, chunkDuration, speechDuration, pause, duration, bufferedDuration, estimatedDuration, bufferingComplete }`), `chunkUpdated` (same fields as `chunk` plus `segment` after `regenerateChunk()`), `state` (`{ state, currentTime, duration, bufferedDuration, estimatedDuration, bufferedChunks, totalChunks, bufferingComplete, synthesizing, currentChunkIndex }`), `end` (`{ stopped }`) and `error`.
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
- `ignored`: options you gave that this voice does not follow.

Starting a new `play` cancels the previous one. Calling `voice.cancel()` cancels active playback and background synthesis.

### `voice.switchModel(options) → Promise<Voice>`

Switches the loaded model inside the existing Web Worker without terminating it. Accepts either a model id string (such as `"sakhiya-laya-en"`) or `{ model, modelUrl, expectedBytes, onStatus }`. Active playback is stopped and queued chunks are cancelled before the new model loads.

```js
await voice.switchModel("sakhiya-laya-en");
voice.play("Hello from Sakhiya.", { lang: "en" });
```

### `voice.speak(text, options) → Promise<Result>`

Synthesises the whole text and returns it without playing it. Use it to build a download button. Nothing comes back until the last sentence is done, so for anything longer than a sentence or two use `play` or `stream`.

```js
const r = await voice.speak("आजको मुख्य समाचार");
r.samples      // Float32Array, mono
r.sampleRate   // 24000
r.duration     // seconds
r.ms           // synthesis time in milliseconds
r.rtf          // synthesis time divided by audio duration
r.ignored      // options this voice does not follow, such as ["pitch"]
r.blob()       // WAV Blob
r.url()        // object URL for an <audio> element or a download link
```

### `voice.stream(text, options) → SpeechStream`

Gives you the sound sentence by sentence, without playing it. The first sentence is ready while the rest is still being made. Use it to feed your own audio pipeline or to send speech elsewhere.

```js
for await (const piece of voice.stream(longText, { speed: 1.05 })) {
  piece.samples      // Float32Array, mono, with the pause that follows it at its end
  piece.sampleRate   // 24000
  piece.duration     // seconds, the pause included
  piece.pause        // seconds of silence at the end
  piece.text         // the sentence, for captions
  piece.index        // 0, 1, 2 … of piece.total
}
```

Pieces are gapless when played back to back. Two of them wait for you at most, so a slow reader does not fill the memory; change that with `lookahead`. Leaving the loop or calling `cancel()` stops the work. A voice says one thing at a time: a new `stream` or `play` ends the one before it.

### Your own equalizer, analyser or lip-sync

Give `play` a node of yours as `destination` and the speech goes there in place of the speakers. You keep streaming, pause and seek, and nothing has to be decoded or scheduled by hand.

```js
const ctx = new AudioContext();
const warmth = new BiquadFilterNode(ctx, { type: "lowshelf", frequency: 260, gain: 3 });
const analyser = new AnalyserNode(ctx, { fftSize: 256 });
warmth.connect(analyser).connect(ctx.destination);
const levels = new Uint8Array(analyser.frequencyBinCount);

button.onclick = async () => {
  await ctx.resume();                                        // inside the tap, before the download
  voice ||= await Sakhiya.load({ model: "sakhiya-laya" });
  let talking = true;
  voice.play(text, { destination: warmth }).on("end", () => { talking = false; });
  (function mouth() {
    analyser.getByteFrequencyData(levels);
    avatar.open = talking && levels.slice(2, 40).reduce((a, b) => a + b) / 38 / 255 > 0.06;
    if (talking) requestAnimationFrame(mouth);
  })();
};
```

Resuming your context inside the tap also keeps sound working when the first download takes longer than the browser remembers the tap. If you only need that, pass `{ context: ctx }`.

### Speech options

Pass them to `play`, `stream` or `speak`. All but `pitch` are multipliers on the model's recommended delivery, so `1` is the default and you rarely need them.

| Option | Range | Effect | Voices |
|---|---|---|---|
| `speed` | 0.7 – 1.5 | Speaking rate. | all |
| `pause` | 0.3 – 2.5 | Length of pauses. | all |
| `expression` | 0.5 – 1.8 | How much the pitch moves. | all |
| `energy` | 0.6 – 1.5 | Loudness. | all |
| `pitch` | −0.6 – 0.6 | Pitch offset (added, not multiplied; `0` is the default). | `sakhiya-2` only |

`voice.controls` lists what the loaded voice follows, and `Sakhiya.models[id].controls` does so before you load it. An option it does not follow changes nothing: the SDK says so once in the console and lists it in `ignored` on the result, the stream or the playback.

`lang` is `"ne"`, `"en"`, `"auto"` or `"ne-en"`. `"ne"` treats everything as Nepali (English words are transliterated). `"en"` synthesises English text with the English voice (`sakhiya-laya-en`) or forces English on a bilingual voice. `"auto"` routes English clauses separately. The bilingual voices (`sakhiya-laya-bi` and `sakhiya-2-lite-bi`) tell Nepali and English apart automatically on mixed text by default—passing `"ne-en"` or `"auto"` keeps automatic switching, while `"ne"` or `"en"` forces one language.

Text can be Devanagari, Romanized Nepali ("ma ghar jadai chu"), or a mix. Numbers, dates and money are read out in Nepali. Romanized text can load additional transliteration models and the ONNX runtime on first use.

### Inline pauses (SSML `<break>`)

Insert exact timed pauses anywhere in a script using self-closing SSML break tags in seconds (`s`) or milliseconds (`ms`). Tags work in `voice.play`, `voice.speak` and `voice.stream`, are stripped before synthesis, and are preserved in exported WAV, MP3 and Opus files:

```js
voice.play('आजको मुख्य समाचार। <break time="1.5s" /> काठमाडौँमा आज मौसम सफा छ।');
await voice.speak('First point. <break time="750ms" /> Second point.', { lang: "en" });
```

Each tag duration is clamped between `0.05s` and `3.0s` and is not multiplied by the global `pause` option, so punctuation pacing and explicit beats stay independent. Leading, trailing, inline and consecutive break tags are supported; malformed break tags are ignored safely.

### Pronunciation rules

Pass `pronunciations` to `Sakhiya.load` for voice-wide defaults, or pass it to `voice.play`, `voice.speak`, or `voice.stream` to merge per-call overrides on top of instance defaults. Rules run in a single, non-recursive, longest-match-first pass inside the worker before text normalization and G2P conversion, without mutating your original text. The rewritten form is returned in `normalized` (for `speak`) or `norm` (for `play` and `stream` chunks).

| Field | Default | Meaning |
|---|---|---|
| `from` | required | Source word or phrase to match (Latin, Devanagari, or mixed). Empty or invalid rules are ignored safely. |
| `to` | required | Spoken replacement spelling substituted before G2P conversion. |
| `wholeWord` | `true` | Match only on Unicode word boundaries across Latin tokens and Devanagari words (including vowel signs and halant). |
| `caseSensitive` | `false` | Match exact letter casing when `true`. |
| `lang` | `"all"` | Optional voice language scope: `"all"`, `"ne"`, `"en"`, or `"ne-en"`. |
| `enabled` | `true` | Set to `false` to keep a rule inactive (or disable a matching instance default for one call). |

```js
const voice = await Sakhiya.load({
  model: "sakhiya-laya",
  pronunciations: [
    { from: "OpenAI", to: "ओपन एआई", lang: "ne" },
    { from: "QR", to: "क्यूआर", caseSensitive: true, wholeWord: true }
  ]
});

// Update rules on a loaded voice without reloading weights:
voice.addPronunciation({ from: "GPT", to: "जीपीटी" });
voice.setPronunciations([{ from: "OpenAI", to: "ओपन एआई" }]);
const active = voice.getPronunciations();
voice.clearPronunciations();

// Or override rules for a single synthesis call:
const res = await voice.speak("OpenAI QR", {
  pronunciations: [{ from: "QR", to: "cue are", lang: "all" }]
});
console.log(res.normalized);
```
### Other

- `voice.getPronunciations()`: return a copy of the active instance-level pronunciation rules.
- `voice.setPronunciations(rules)`: replace active instance-level pronunciation rules without reloading model weights.
- `voice.addPronunciation(rule)`: add or update a single instance-level pronunciation rule.
- `voice.clearPronunciations()`: remove all instance-level pronunciation rules.
- `voice.stop()`: stop the current playback.
- `voice.dispose()`: terminate the worker and free memory. Call it when you are done with a voice.
- `Sakhiya.warm(model, base)`: fetch the runtime and model into the browser cache when the browser is idle, without starting a worker. Call it on page load so the first tap is fast.
- `Sakhiya.models`: id → `{ label, bytes, note, controls }`, and `lang` for the voices that read English.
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
  data/en_lexicon.v2.bin.gz                       (unified English & bilingual voices)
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
  models/micro-am2/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
  models/nano/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
  models/femto/{config.json, model.q8_0.gguf, laya_enc.int8.onnx, laya_dec.int8.onnx}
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
- **One download.** The model and runtime are kept in Cache Storage and the HTTP cache, so repeat visits start fast. The model size above is not the whole of it: the first visit also fetches the engine, the scripts and `data/frontend.json`, together 5.0 MB, or about 1.3 MB when the server compresses them as GitHub Pages does. So the first visit is about 6 MB for `sakhiya-laya` and 1.4 MB for `sakhiya-2-femto`. Voices that read English add a 0.8 to 0.9 MB dictionary. Romanized Nepali adds about 20 MB and the ONNX runtime, only when someone types it.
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
- Names, abbreviations and unusual numbers can be mispronounced. Check anything important, and swap words your app uses often for a spelling the voice says right.
- No emotion tags. A tag such as `[sad]` is read aloud as a word, so take tags out of the text first. `speed`, `expression` and `energy` change the delivery, not the feeling.
- Every voice but `sakhiya-2` makes its sound with a small source-filter engine rather than a neural vocoder. That keeps it tiny and fast, and a little mechanical.
- Research preview: model files and behaviour can change between releases. Pin a release for production.

## License

Code: MIT. Model weights: [Sakhiya Preview Model License](LICENSE-MODELS.md). In short, you can use them and their audio for free in noncommercial projects only, you must credit "Voice by Sakhiya" with a link, and you may not redistribute modified weights, train other models on them, or impersonate people.
