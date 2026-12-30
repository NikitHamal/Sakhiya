#!/usr/bin/env node
// Comprehensive tests for inline [voice:<model_id>] tags, in-worker LRU model cache,
// per-turn controls/lang routing, sample-rate resampling, speaker-attributed captions,
// and Studio Insert speaker / Markdown import / selection / transcript / history flows.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import { setImmediate as flush } from "node:timers/promises";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DOCS = path.join(ROOT, "docs");
const readDoc = name => fs.readFileSync(path.join(DOCS, name), "utf8");
const TIERS_JSON = JSON.parse(readDoc("tiers.json"));

// =============================================================================
// 1. SDK: chunkText, per-chunk model/controls/lang routing, resampling,
//    PlaybackSegment metadata, speaker-attributed captions, unknown-voice errors
// =============================================================================
{
  const sent = [];
  const activeNodes = new Set();

  class MockClock {
    currentTime = 0;
    createBuffer(_, length, rate) {
      return { length, sampleRate: rate, duration: length / rate, copyToChannel() {} };
    }
    createBufferSource() {
      return {
        connect() {},
        start() { activeNodes.add(this); },
        stop() { activeNodes.delete(this); },
        disconnect() { activeNodes.delete(this); }
      };
    }
    async close() {}
  }

  let customRateForNextModel = null;
  const CHUNK_SAMPLES = 2400; // 0.1s at 24 kHz
  class MockWorker {
    postMessage(msg) {
      sent.push(msg);
      if (msg.type === "cancel") return;
      if (msg.type === "init") {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: "ready", info: { sampleRate: 24000 } } }));
        return;
      }
      if (msg.type === "speak") {
        assert.doesNotMatch(msg.text, /\[voice\s*:/i, `Raw [voice:...] tag must never reach worker: ${msg.text}`);
        assert.doesNotMatch(msg.text, /<break\b/i, `Raw <break> tag must never reach worker: ${msg.text}`);
        const sr = (customRateForNextModel && msg.model === customRateForNextModel.model)
          ? customRateForNextModel.sr
          : 24000;
        const len = Math.round(sr * 0.1);
        const wav = new Float32Array(len).fill(0.35);
        queueMicrotask(() => this.onmessage({
          data: { id: msg.id, type: "audio", sr, wav, norm: msg.text, phones: "p", ms: 4 }
        }));
      }
    }
    terminate() {}
  }

  const env = vm.createContext({
    Worker: MockWorker,
    URL,
    Blob,
    AudioContext: MockClock,
    performance,
    console,
    document: {},
    location: new URL("https://example.org/"),
    setTimeout: queueMicrotask,
  });
  env.window = env;
  vm.runInContext(readDoc("sakhiya.js"), env, { filename: "docs/sakhiya.js" });
  const { Sakhiya } = env;

  // 1a. chunkText fast path and inline [voice:...] + <break> parsing
  const plain = Sakhiya.chunkText("नमस्ते। म सखिया हुँ।");
  assert.equal(plain.length, 2);
  assert.equal("model" in plain[0], false, "Plain text chunks must not carry model property");

  const dialogue = Sakhiya.chunkText(
    "Intro before tag.\n[voice:sakhiya-laya] नमस्ते! <break time=\"0.5s\" />\n[voice:sakhiya-laya-en] Hello there!\n[voice:v2b] नमस्कार। [voice:micro-am2] धन्यवाद।"
  );
  assert.deepEqual(
    Array.from(dialogue, c => ({ text: c.text, model: c.model, breakAfter: c.breakAfter })),
    [
      { text: "Intro before tag.", model: undefined, breakAfter: undefined },
      { text: "नमस्ते!", model: "sakhiya-laya", breakAfter: 0.5 },
      { text: "Hello there!", model: "sakhiya-laya-en", breakAfter: undefined },
      { text: "नमस्कार।", model: "sakhiya-2", breakAfter: undefined },
      { text: "धन्यवाद।", model: "sakhiya-2-lite", breakAfter: undefined },
    ]
  );

  // 1b. voice.play(): per-chunk model/controls/lang routing, fallback to active voice, segments & captions
  const voice = await Sakhiya.load({ model: "sakhiya-laya" });
  sent.length = 0;
  const script = "सुरुवात।\n[voice:sakhiya-laya-en] Welcome to the show! <break time=\"0.5s\" />\n[voice:sakhiya-2] धन्यवाद।";
  const chunkEvents = [];
  const pb = voice.play(script, { speed: 1.1, pitch: 0.25, lang: "ne" });
  pb.on("chunk", e => chunkEvents.push(e));
  for (let i = 0; i < 15 && !pb.bufferingComplete; i++) await flush();
  assert.equal(pb.bufferingComplete, true);

  const speakMsgs = sent.filter(m => m.type === "speak");
  assert.equal(speakMsgs.length, 3);
  // Chunk 0: fallback to active voice sakhiya-laya, pitch=0.25 supported, lang="ne"
  assert.equal(speakMsgs[0].model, "sakhiya-laya");
  assert.equal(speakMsgs[0].opts.lang, "ne");
  assert.equal(speakMsgs[0].opts.speed, 1.1);
  assert.equal(speakMsgs[0].opts.pitch, 0.25, "sakhiya-laya must receive pitch control");
  // Chunk 1: sakhiya-laya-en, lang="en", pitch=0.25 supported
  assert.equal(speakMsgs[1].model, "sakhiya-laya-en");
  assert.equal(speakMsgs[1].opts.lang, "en");
  assert.ok(speakMsgs[1].modelUrl.includes("sakhiya-laya-en"));
  assert.equal(speakMsgs[1].opts.pitch, 0.25, "sakhiya-laya-en must receive pitch control");
  // Chunk 2: sakhiya-2, lang="ne", pitch=0.25 supported!
  assert.equal(speakMsgs[2].model, "sakhiya-2");
  assert.equal(speakMsgs[2].opts.lang, "ne");
  assert.equal(speakMsgs[2].opts.pitch, 0.25, "sakhiya-2 must receive pitch control");

  // PlaybackSegment & chunk event metadata
  const segs = pb.segments;
  assert.equal(segs.length, 3);
  assert.equal(segs[0].model, "sakhiya-laya");
  assert.equal(segs[0].speaker, "Sakhiya Laya");
  assert.equal(segs[1].model, "sakhiya-laya-en");
  assert.equal(segs[1].speaker, "Sakhiya Laya EN");
  assert.equal(segs[2].model, "sakhiya-2");
  assert.equal(segs[2].speaker, "Sakhiya 2");
  assert.equal(chunkEvents[1].model, "sakhiya-laya-en");
  assert.equal(chunkEvents[1].speaker, "Sakhiya Laya EN");

  // Exported captions: SRT, VTT, JSON with speaker prefixes when multi-voice
  const srt = pb.exportCaptions("srt").text;
  assert.ok(srt.includes("Sakhiya Laya: सुरुवात।"), `Expected speaker prefix in SRT:\n${srt}`);
  assert.ok(srt.includes("Sakhiya Laya EN: Welcome to the show!"), `Expected EN speaker prefix in SRT:\n${srt}`);
  assert.ok(srt.includes("Sakhiya 2: धन्यवाद।"), `Expected Sakhiya 2 prefix in SRT:\n${srt}`);

  const vtt = pb.exportCaptions("vtt").text;
  assert.ok(vtt.startsWith("WEBVTT\n\n"));
  assert.ok(vtt.includes("Sakhiya Laya EN: Welcome to the show!"));

  const jsonCap = JSON.parse(pb.exportCaptions("json").text);
  assert.equal(jsonCap.segments[1].model, "sakhiya-laya-en");
  assert.equal(jsonCap.segments[1].speaker, "Sakhiya Laya EN");

  // Single-voice captions must NOT emit speaker prefixes
  const singleSrt = Sakhiya.formatCaptions([
    { index: 0, text: "Hello.", startTime: 0, endTime: 0.5, duration: 0.5, speechDuration: 0.5, pause: 0, model: "sakhiya-laya-en", speaker: "Sakhiya Laya EN" }
  ], "srt");
  assert.doesNotMatch(singleSrt, /Sakhiya Laya EN:/, "Single-voice SRT must not add speaker prefix");

  pb.stop();
  await pb.done;

  // 1c. voice.speak() and voice.stream() with inline voice tags + resampling guard
  sent.length = 0;
  customRateForNextModel = { model: "sakhiya-laya-en", sr: 16000 };
  const speakRes = await voice.speak("[voice:sakhiya-laya] नमस्ते। <break time=\"0.5s\" /> [voice:sakhiya-laya-en] Hello!");
  customRateForNextModel = null;
  assert.equal(speakRes.sampleRate, 24000, "Output sample rate must stay 24000 Hz after resampling 16 kHz turn");
  // 0.1s (2400) + 0.5s break (12000) + 0.1s resampled (2400) = 16800 samples
  assert.equal(speakRes.samples.length, 2400 + 12000 + 2400);
  assert.equal(speakRes.blob().size, 44 + 16800 * 2);

  const pieces = [];
  for await (const p of voice.stream("[voice:sakhiya-laya] नमस्ते। [voice:sakhiya-laya-en] Hi!")) {
    pieces.push(p);
  }
  assert.equal(pieces.length, 2);
  assert.equal(pieces[0].model, "sakhiya-laya");
  assert.equal(pieces[1].model, "sakhiya-laya-en");

  // 1d. Unknown voice tag validation in speak(), stream(), and play()
  await assert.rejects(
    () => voice.speak("[voice:unknown] Hello"),
    /Unknown voice tag: \[voice:unknown\].*Valid voices:.*sakhiya-laya/
  );
  assert.throws(
    () => voice.stream("[voice:unknown] Hello"),
    /Unknown voice tag: \[voice:unknown\].*Valid voices:.*sakhiya-laya/
  );
  const badPb = voice.play("[voice:unknown] Hello");
  let badErr = null;
  badPb.on("error", e => { badErr = e; });
  await assert.rejects(() => badPb.done, /Unknown voice tag: \[voice:unknown\]/);
  assert.ok(badErr && /sakhiya-laya-en/.test(badErr.message));

  voice.dispose();
  console.log("PASS: SDK inline [voice:...] parsing, per-chunk routing, resampling, captions, and validation");
}

// =============================================================================
// 1b. Inline voice boundary pauses, trimSilence edge fades, and RMS loudness
// =============================================================================
{
  const activeNodes = new Set();
  class MockClock {
    currentTime = 0;
    createBuffer(_, length, rate) {
      return { length, sampleRate: rate, duration: length / rate, copyToChannel() {} };
    }
    createBufferSource() {
      return {
        connect() {},
        start() { activeNodes.add(this); },
        stop() { activeNodes.delete(this); },
        disconnect() { activeNodes.delete(this); }
      };
    }
    async close() {}
  }

  let nextWavFactory = null;
  const workerBuffers = [];
  class WaveWorker {
    postMessage(msg) {
      if (msg.type === "cancel") return;
      if (msg.type === "init") {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: "ready", info: { sampleRate: 24000 } } }));
        return;
      }
      if (msg.type === "speak") {
        const sr = 24000;
        const wav = nextWavFactory
          ? nextWavFactory(msg, sr)
          : new Float32Array(Math.round(sr * 0.1)).fill(0.35);
        workerBuffers.push({ msg, wav, snapshot: wav.slice() });
        queueMicrotask(() => this.onmessage({
          data: { id: msg.id, type: "audio", sr, wav, norm: msg.text, phones: "p", ms: 4 }
        }));
      }
    }
    terminate() {}
  }

  const env = vm.createContext({
    Worker: WaveWorker,
    URL,
    Blob,
    AudioContext: MockClock,
    performance,
    console,
    document: {},
    location: new URL("https://example.org/"),
    setTimeout: queueMicrotask,
  });
  env.window = env;
  vm.runInContext(readDoc("sakhiya.js"), env, { filename: "docs/sakhiya.js" });
  const { Sakhiya } = env;

  const activeRms = samples => {
    let peak = 0;
    for (let i = 0; i < samples.length; i++) {
      const a = Math.abs(samples[i]);
      if (a > peak) peak = a;
    }
    if (peak < 1e-3) return 0;
    const th = peak * 0.05;
    let sumSq = 0, count = 0;
    for (let i = 0; i < samples.length; i++) {
      if (Math.abs(samples[i]) >= th) {
        sumSq += samples[i] * samples[i];
        count++;
      }
    }
    return count ? Math.sqrt(sumSq / count) : 0;
  };

  // A. Boundary classification in chunkText: mid-sentence, sentence, paragraph, abbreviation, explicit <break>
  const midSentChunks = Sakhiya.chunkText(
    "आजको मौसम [voice:sakhiya-laya-en] very nice [voice:sakhiya-laya] छ र [voice:sakhiya-2] रमाइलो छ।"
  );
  assert.equal(midSentChunks.length, 4);
  assert.equal(midSentChunks[0].para, false);
  assert.equal(midSentChunks[0].inline, true, "Mid-sentence switch 1 must be marked inline");
  assert.equal(midSentChunks[1].para, false);
  assert.equal(midSentChunks[1].inline, true, "Mid-sentence switch 2 must be marked inline");
  assert.equal(midSentChunks[2].para, false);
  assert.equal(midSentChunks[2].inline, true, "Mid-sentence switch 3 must be marked inline");
  assert.equal(midSentChunks[3].para, false);
  assert.equal(Boolean(midSentChunks[3].inline), false, "Final chunk must not be marked inline");

  // Abbreviations before [voice:...] stay mid-sentence
  const abbrChunks = Sakhiya.chunkText("Dr. [voice:sakhiya-laya-en] Smith met डा. [voice:sakhiya-laya] राम।");
  assert.equal(abbrChunks[0].inline, true, "Abbreviation 'Dr.' before [voice:...] must stay mid-sentence");
  assert.equal(abbrChunks[1].inline, true, "Abbreviation 'डा.' before [voice:...] must stay mid-sentence");

  // Same-line sentence boundary vs newline paragraph boundaries (before, after, and between tags)
  const boundaryChunks = Sakhiya.chunkText(
    "[voice:sakhiya-laya] पहिलो वाक्य। [voice:sakhiya-laya-en] Second sentence.\n[voice:sakhiya-2] तेस्रो अनुच्छेद।[voice:sakhiya-laya]\nचौथो अनुच्छेद। [voice:sakhiya-2]\n[voice:sakhiya-laya-en] Fifth."
  );
  assert.equal(boundaryChunks.length, 5);
  assert.equal(boundaryChunks[0].para, false, "Same-line sentence switch must not set para=true");
  assert.equal(Boolean(boundaryChunks[0].inline), false, "Same-line sentence switch must not set inline=true");
  assert.equal(boundaryChunks[1].para, true, "Newline before [voice:...] must set para=true");
  assert.equal(Boolean(boundaryChunks[1].inline), false);
  assert.equal(boundaryChunks[2].para, true, "Newline after [voice:...] must set para=true");
  assert.equal(Boolean(boundaryChunks[2].inline), false);
  assert.equal(boundaryChunks[3].para, true, "Newline between consecutive [voice:...] tags must set para=true");
  assert.equal(Boolean(boundaryChunks[3].inline), false);
  assert.equal(boundaryChunks[4].para, false);

  const voice = await Sakhiya.load({ model: "sakhiya-laya" });

  // B. Mid-sentence gap duration (20 ms = 480 samples) across speak, play, and stream
  const CHUNK_LEN = 2400; // 100 ms at 24 kHz
  const INLINE_GAP = Math.round(24000 * 0.02); // 480 samples (20 ms)
  const SENT_GAP = Math.round(24000 * 0.2);    // 4800 samples (200 ms)
  const PARA_GAP = Math.round(24000 * 0.42);   // 10080 samples (420 ms)
  const midScript = "आजको मौसम [voice:sakhiya-laya-en] very nice [voice:sakhiya-laya] छ र [voice:sakhiya-2] रमाइलो छ।";

  const midSpeak = await voice.speak(midScript);
  assert.equal(
    midSpeak.samples.length,
    CHUNK_LEN * 4 + INLINE_GAP * 3,
    "3 mid-sentence voice switches must add 3 * 20 ms (60 ms), not 3 * 420 ms (1,260 ms)"
  );

  const midPb = voice.play(midScript);
  for (let i = 0; i < 15 && !midPb.bufferingComplete; i++) await flush();
  assert.equal(midPb.getPcm16().totalSamples, CHUNK_LEN * 4 + INLINE_GAP * 3);
  assert.ok(Math.abs(midPb.segments[0].pause - 0.02) < 1e-6);
  assert.ok(Math.abs(midPb.segments[1].pause - 0.02) < 1e-6);
  assert.ok(Math.abs(midPb.segments[2].pause - 0.02) < 1e-6);
  assert.equal(midPb.segments[3].pause, 0);
  midPb.cancel();
  await midPb.done;

  const midStreamPieces = [];
  for await (const p of voice.stream(midScript)) midStreamPieces.push(p);
  assert.equal(midStreamPieces.length, 4);
  assert.ok(Math.abs(midStreamPieces[0].pause - 0.02) < 1e-6);
  assert.ok(Math.abs(midStreamPieces[1].pause - 0.02) < 1e-6);
  assert.ok(Math.abs(midStreamPieces[2].pause - 0.02) < 1e-6);
  assert.equal(midStreamPieces[3].pause, 0);

  // Sentence-boundary (200 ms), paragraph-boundary (420 ms), and explicit <break> precedence (600 ms)
  const mixedScript = "[voice:sakhiya-laya] पहिलो। [voice:sakhiya-laya-en] Second.\n[voice:sakhiya-2] तेस्रो <break time=\"600ms\" /> [voice:sakhiya-laya] चौथो।";
  const mixedSpeak = await voice.speak(mixedScript);
  assert.equal(
    mixedSpeak.samples.length,
    CHUNK_LEN * 4 + SENT_GAP + PARA_GAP + Math.round(24000 * 0.6),
    "Sentence (200 ms), paragraph (420 ms), and explicit <break> (600 ms) gaps must all be preserved"
  );

  // C. trimSilence edge fades: zero-amplitude edges, no input mutation, and short-chunk clamping
  workerBuffers.length = 0;
  nextWavFactory = (msg, sr) => {
    // Non-zero constant/sine signal with abrupt non-zero edges (0.4 amplitude)
    const len = msg.text === "short" ? 120 : Math.round(sr * 0.1); // 5 ms (< 2 * 8 ms) vs 100 ms
    const buf = new Float32Array(len);
    for (let i = 0; i < len; i++) buf[i] = 0.4 * (i % 2 === 0 ? 1 : 0.8);
    return buf;
  };

  const fadePieces = [];
  for await (const p of voice.stream("[voice:sakhiya-laya] normal [voice:sakhiya-laya-en] short")) {
    fadePieces.push(p);
  }
  // Normal chunk: 2400 speech + 480 inline gap
  const normalSpeech = fadePieces[0].samples.subarray(0, 2400);
  assert.equal(normalSpeech[0], 0, "Trimmed normal chunk must fade in from 0");
  assert.equal(normalSpeech[normalSpeech.length - 1], 0, "Trimmed normal chunk must fade out to 0");
  assert.ok(normalSpeech[10] > 0 && normalSpeech[10] < normalSpeech[100], "Fade-in ramp must rise smoothly");
  assert.ok(normalSpeech[1200] > 0.3, "Interior samples must remain full amplitude");

  // Short chunk (120 samples < 2 * 192): fade clamped to 60 samples, no NaN, edges at 0
  const shortSpeech = fadePieces[1].samples;
  assert.equal(shortSpeech.length, 120);
  assert.equal(shortSpeech[0], 0, "Short chunk must fade in from 0");
  assert.equal(shortSpeech[shortSpeech.length - 1], 0, "Short chunk must fade out to 0");
  assert.ok(Number.isFinite(shortSpeech[60]) && shortSpeech[60] > 0.2, "Short chunk midpoint must remain finite and audible");

  // Original worker buffers must not be mutated by trimSilence
  assert.deepEqual(workerBuffers[0].wav, workerBuffers[0].snapshot, "trimSilence must copy into a new Float32Array");
  assert.deepEqual(workerBuffers[1].wav, workerBuffers[1].snapshot, "trimSilence must not mutate short input buffer");

  // D. Cross-voice RMS normalization across speak(), play(), and stream()
  const makeSine = (len, amp) => {
    const out = new Float32Array(len);
    for (let i = 0; i < len; i++) out[i] = amp * Math.sin(2 * Math.PI * 220 * i / 24000);
    return out;
  };
  nextWavFactory = (msg, sr) => {
    const len = Math.round(sr * 0.1);
    if (msg.model === "sakhiya-laya") return makeSine(len, 0.30);
    if (msg.model === "sakhiya-2") return makeSine(len, 0.18);       // ~4.4 dB quieter -> should align to ~0.30
    if (msg.model === "sakhiya-2-nano") return makeSine(len, 0.04);  // ~17.5 dB quieter -> clamped to +6 dB
    if (msg.model === "sakhiya-laya-en") {
      // High crest factor: moderate RMS (~0.15) with a 0.85 peak spike -> must peak-limit <= 0.95
      const buf = makeSine(len, 0.20);
      buf[Math.floor(len / 2)] = 0.85;
      return buf;
    }
    if (msg.model === "sakhiya-2-femto") return new Float32Array(len).fill(1e-4); // near-silent -> must skip scaling
    return makeSine(len, 0.30);
  };

  const rmsScript = "[voice:sakhiya-laya] एक [voice:sakhiya-2] दुई [voice:sakhiya-2-nano] तीन [voice:sakhiya-laya-en] four [voice:sakhiya-2-femto] पाँच";
  const rmsPieces = [];
  for await (const p of voice.stream(rmsScript)) rmsPieces.push(p);
  assert.equal(rmsPieces.length, 5);

  const refRms = activeRms(rmsPieces[0].samples.subarray(0, CHUNK_LEN));
  const alignedRms = activeRms(rmsPieces[1].samples.subarray(0, CHUNK_LEN));
  const diffDb = Math.abs(20 * Math.log10(alignedRms / refRms));
  assert.ok(diffDb < 0.15, `Aligned voice RMS must match reference within 0.15 dB (got ${diffDb.toFixed(3)} dB)`);

  // Gain clamping (+6 dB max -> ~2x on 0.04 sine => active RMS near 2x of raw 0.04 sine, well below refRms)
  const rawQuietRms = activeRms(makeSine(CHUNK_LEN, 0.04));
  const clampedRms = activeRms(rmsPieces[2].samples.subarray(0, CHUNK_LEN));
  const appliedGainDb = 20 * Math.log10(clampedRms / rawQuietRms);
  assert.ok(appliedGainDb > 5.5 && appliedGainDb <= 6.2, `Quiet voice gain must clamp near +6 dB (got ${appliedGainDb.toFixed(2)} dB)`);

  // Peak limiting below 0.95
  const spikySamples = rmsPieces[3].samples.subarray(0, CHUNK_LEN);
  let spikyPeak = 0;
  for (let i = 0; i < spikySamples.length; i++) spikyPeak = Math.max(spikyPeak, Math.abs(spikySamples[i]));
  assert.ok(spikyPeak <= 0.9501, `Peak-limited chunk must stay <= 0.95 (got ${spikyPeak.toFixed(4)})`);

  // Silent / near-silent chunk skipped (no noise amplification)
  const silentSamples = rmsPieces[4].samples;
  let silentPeak = 0;
  for (let i = 0; i < silentSamples.length; i++) silentPeak = Math.max(silentPeak, Math.abs(silentSamples[i]));
  assert.ok(silentPeak <= 1.01e-4, `Near-silent chunk must not be amplified (got peak ${silentPeak})`);

  // Consistency check: speak() and play() apply the same RMS alignment
  const rmsSpeak = await voice.speak("[voice:sakhiya-laya] एक [voice:sakhiya-2] दुई");
  const speakRefRms = activeRms(rmsSpeak.samples.subarray(0, CHUNK_LEN));
  const speakAlignedRms = activeRms(rmsSpeak.samples.subarray(CHUNK_LEN + INLINE_GAP, CHUNK_LEN * 2 + INLINE_GAP));
  const speakDiffDb = Math.abs(20 * Math.log10(speakAlignedRms / speakRefRms));
  assert.ok(speakDiffDb < 0.15, `speak() must align inline voice RMS within 0.15 dB (got ${speakDiffDb.toFixed(3)} dB)`);

  const rmsPb = voice.play("[voice:sakhiya-laya] एक [voice:sakhiya-2] दुई");
  for (let i = 0; i < 15 && !rmsPb.bufferingComplete; i++) await flush();
  const pbPcm = rmsPb.getPcm16().pcm16;
  const pbFloat = Float32Array.from(pbPcm, v => v / 32768);
  const pbRefRms = activeRms(pbFloat.subarray(0, CHUNK_LEN));
  const pbAlignedRms = activeRms(pbFloat.subarray(CHUNK_LEN + INLINE_GAP, CHUNK_LEN * 2 + INLINE_GAP));
  const pbDiffDb = Math.abs(20 * Math.log10(pbAlignedRms / pbRefRms));
  assert.ok(pbDiffDb < 0.15, `play() must align inline voice RMS within 0.15 dB (got ${pbDiffDb.toFixed(3)} dB)`);
  rmsPb.cancel();
  await rmsPb.done;

  nextWavFactory = null;
  voice.dispose();
  console.log("PASS: Inline voice boundary pauses, trimSilence edge fades, and cross-voice RMS normalization");
}

// =============================================================================
// 2. Worker LRU Model Cache (docs/sakhiya-worker.js):
//    - 6 alternating turns across 2 voices: 0 redundant downloads or disposals
//    - Eviction & disposal at capacity 4 when loading a 5th model
//    - OOM / memory error evicts LRU cached sessions and retries
// =============================================================================
{
  const workerSrc = readDoc("sakhiya-worker.js");
  const fetchCalls = [];
  const disposedModels = [];
  const posted = [];
  let failOomOnceFor = null;

  class MockSakhiyaWeb {
    constructor() {
      this.base = "";
      this.cfg = null;
      this.sess = {};
      this.loadMs = 5;
    }
    async init(_variant, modelUrl) {
      if (failOomOnceFor && modelUrl.includes(failOomOnceFor)) {
        failOomOnceFor = null;
        throw new RangeError("Out of memory allocating WASM session");
      }
      this.base = modelUrl;
      this.sess = { single: { _isGGUF: true, inputNames: ["tokens"], async dispose() { disposedModels.push(modelUrl); } } };
    }
    async disposeSessions() {
      for (const s of Object.values(this.sess)) {
        if (s && typeof s.dispose === "function") await s.dispose();
      }
      this.sess = {};
    }
    async say(text, opts) {
      return { wav: new Float32Array(240).fill(0.25), sr: 24000, norm: `${this.base}:${opts.lang}:${text}`, phones: "p" };
    }
    clearSpeech() {}
  }

  const workerEnv = vm.createContext({
    console,
    URL,
    Map,
    Set,
    Promise,
    RangeError,
    Float32Array,
    performance: { now: () => 0 },
    importScripts() {},
    postMessage(msg) { posted.push(msg); },
    fetch: async url => {
      const s = String(url);
      fetchCalls.push(s);
      const isEn = s.includes("sakhiya-laya-en");
      return {
        ok: true,
        status: 200,
        async json() {
          return { sample_rate: 24000, lang: isEn ? "en" : "ne", model_rev: "rev1", params: 1000 };
        }
      };
    },
    MC: { registerModel() {} },
    STYLES: { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } },
    SK: {
      async load() {},
      async normalizeAsync(t) { return t; },
      expand(t) { return t; }
    },
    SakhiyaWeb: MockSakhiyaWeb,
  });
  workerEnv.self = workerEnv;
  vm.runInContext(workerSrc, workerEnv, { filename: "docs/sakhiya-worker.js" });

  let msgId = 1;
  const sendWorker = msg => new Promise((resolve, reject) => {
    const id = msgId++;
    const before = posted.length;
    workerEnv.onmessage({ data: { ...msg, id } });
    const poll = () => {
      for (let i = before; i < posted.length; i++) {
        const m = posted[i];
        if (m.id === id && (m.type === "ready" || m.type === "audio" || m.type === "error" || m.type === "cancelled")) {
          if (m.type === "error") reject(new Error(m.message));
          else resolve(m);
          return;
        }
      }
      setImmediate(poll);
    };
    setImmediate(poll);
  });

  // Init with sakhiya-laya (cached as slot 1)
  await sendWorker({
    type: "init",
    base: "https://example.org/",
    ort: "https://ort.test/",
    v: "141",
    modelUrl: "https://example.org/models/sakhiya-laya/"
  });
  assert.equal(fetchCalls.length, 1);
  assert.equal(disposedModels.length, 0);

  // 6 alternating turns across sakhiya-laya and sakhiya-laya-en
  const turns = [
    { model: "sakhiya-laya", url: "https://example.org/models/sakhiya-laya/", text: "नमस्ते १" },
    { model: "sakhiya-laya-en", url: "https://example.org/models/sakhiya-laya-en/", text: "Hello 1" },
    { model: "sakhiya-laya", url: "https://example.org/models/sakhiya-laya/", text: "नमस्ते २" },
    { model: "sakhiya-laya-en", url: "https://example.org/models/sakhiya-laya-en/", text: "Hello 2" },
    { model: "sakhiya-laya", url: "https://example.org/models/sakhiya-laya/", text: "नमस्ते ३" },
    { model: "sakhiya-laya-en", url: "https://example.org/models/sakhiya-laya-en/", text: "Hello 3" },
  ];
  for (const turn of turns) {
    const res = await sendWorker({
      type: "speak",
      text: turn.text,
      opts: {},
      group: 1,
      model: turn.model,
      modelUrl: turn.url
    });
    assert.ok(res.norm.startsWith(turn.url), `Turn "${turn.text}" must run on ${turn.url}, got ${res.norm}`);
  }
  assert.equal(fetchCalls.length, 2, "6 alternating turns across 2 voices must fetch each model only once (2 total)");
  assert.equal(disposedModels.length, 0, "6 alternating turns across 2 cached voices must trigger 0 session disposals");

  // Load 3rd, 4th, and 5th models -> 5th must evict LRU (sakhiya-laya)
  await sendWorker({ type: "speak", text: "m3", opts: {}, group: 1, modelUrl: "https://example.org/models/sakhiya-laya-v2/" });
  await sendWorker({ type: "speak", text: "m4", opts: {}, group: 1, modelUrl: "https://example.org/models/sakhiya-laya-bi/" });
  assert.equal(disposedModels.length, 0, "Up to 4 cached models must trigger 0 evictions");

  await sendWorker({ type: "speak", text: "m5", opts: {}, group: 1, modelUrl: "https://example.org/models/micro-am2/" });
  assert.deepEqual(
    disposedModels,
    ["https://example.org/models/sakhiya-laya/"],
    "Loading a 5th model must evict and dispose the least-recently-used session (sakhiya-laya)"
  );

  // OOM error during model load must evict LRU and retry successfully
  failOomOnceFor = "models/nano/";
  const oomRecovered = await sendWorker({ type: "speak", text: "m6", opts: {}, group: 1, modelUrl: "https://example.org/models/nano/" });
  assert.ok(oomRecovered.norm.startsWith("https://example.org/models/nano/"), "Worker must recover from OOM by evicting LRU and retrying");
  assert.ok(disposedModels.includes("https://example.org/models/sakhiya-laya-en/"), "OOM recovery must evict LRU (sakhiya-laya-en)");

  console.log("PASS: Worker LRU model cache (0 redundant loads/disposals on 6 alternating turns, capacity-4 eviction, OOM recovery)");
}

// =============================================================================
// 3. Studio UI (docs/index.html, workspace.css, app.js, studio.js):
//    - Insert speaker split button + menu insertion + #count stripping
//    - Markdown import preserves [voice:...] alongside <break />
//    - Selection playback resolves preceding [voice:...] tag
//    - Invalid [voice:unknown] shows actionable #msg without synthesis
//    - #transcriptList speaker badges + SakhiyaHistory Multi-voice (2) save/restore
// =============================================================================
{
  const html = readDoc("index.html");
  const css = readDoc("styles/workspace.css");
  assert.ok(html.includes('id="insertSpeaker"'), "docs/index.html must include #insertSpeaker");
  assert.ok(html.includes('id="speakerMenu"'), "docs/index.html must include #speakerMenu");
  assert.ok(html.includes('id="speakerPresets"'), "docs/index.html must include #speakerPresets");
  assert.ok(css.includes(".speaker-control"), "docs/styles/workspace.css must style .speaker-control");
  assert.ok(css.includes(".transcript-speaker"), "docs/styles/workspace.css must style .transcript-speaker");

  class MockClassList {
    constructor() { this._set = new Set(); }
    add(c) { this._set.add(c); }
    remove(c) { this._set.delete(c); }
    toggle(c, f) { const on = f === undefined ? !this._set.has(c) : Boolean(f); if (on) this._set.add(c); else this._set.delete(c); return on; }
    contains(c) { return this._set.has(c); }
  }
  class MockElement {
    constructor(tag = "div") {
      this.tagName = tag.toUpperCase();
      this.className = "";
      this.classList = new MockClassList();
      this._textContent = "";
      this._innerHTML = "";
      this.value = "";
      this.lang = "";
      this.placeholder = "";
      this.title = "";
      this.type = "";
      this.hidden = false;
      this.disabled = false;
      this.open = false;
      this.dataset = {};
      this.style = {};
      this.attributes = {};
      this.children = [];
      this.parentElement = null;
      this.onclick = null;
      this.oninput = null;
      this.onchange = null;
      this.selectionStart = 0;
      this.selectionEnd = 0;
      this._listeners = new Map();
    }
    get textContent() { return this._textContent; }
    set textContent(v) { this._textContent = String(v); if (v === "") this.children = []; }
    get innerHTML() { return this._innerHTML; }
    set innerHTML(v) { this._innerHTML = String(v); if (v === "") this.children = []; }
    get lastElementChild() { return this.children[this.children.length - 1] || null; }
    get lastChild() { return this.children[this.children.length - 1] || this; }
    setAttribute(k, v) { this.attributes[k] = String(v); }
    getAttribute(k) { return this.attributes[k] ?? null; }
    removeAttribute(k) { delete this.attributes[k]; }
    focus() {}
    remove() {}
    setSelectionRange(s, e) { this.selectionStart = s; this.selectionEnd = e; }
    contains(node) { return node === this || this.children.some(c => c.contains(node)); }
    appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
    append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    removeEventListener(type, fn) {
      const arr = this._listeners.get(type);
      if (!arr) return;
      const i = arr.indexOf(fn);
      if (i >= 0) arr.splice(i, 1);
    }
    dispatchEvent(ev) {
      if (ev.type === "input" && typeof this.oninput === "function") this.oninput(ev);
      if (ev.type === "change" && typeof this.onchange === "function") this.onchange(ev);
      for (const fn of [...(this._listeners.get(ev.type) || [])]) fn(ev);
    }
    closest(sel) {
      if (sel === "[data-voice]" && this.dataset.voice) return this;
      if (sel === "[data-break]" && this.dataset.break) return this;
      return this.parentElement ? this.parentElement.closest(sel) : null;
    }
    querySelector(sel) {
      if (sel === ".ms" || sel === "summary" || sel === "input" || sel === "button") {
        return this.children[0] || new MockElement("span");
      }
      return null;
    }
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children) {
          if (sel === ".transcript-seg" && c.className.includes("transcript-seg")) out.push(c);
          if (sel === ".transcript-speaker" && c.className.includes("transcript-speaker")) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    click() {
      const ev = { target: this, preventDefault() {} };
      if (typeof this.onclick === "function") this.onclick(ev);
      for (const fn of [...(this._listeners.get("click") || [])]) fn(ev);
      if (this.parentElement) {
        for (const fn of [...(this.parentElement._listeners.get("click") || [])]) fn(ev);
      }
    }
  }

  const byId = new Map();
  const ids = [
    "text", "count", "presets", "clearText", "langNotice", "langNoticeText",
    "switchNeVoice", "tryEnExample", "msg", "go", "golbl", "mdl", "rtf",
    "loadWave", "player", "playerToggle", "playerReplay", "playerWave",
    "playerScrub", "playerTime", "playerMeta", "exportSplit", "dl", "dlLbl",
    "exportFmt", "devaPreview", "devaPreviewLabel", "devaPreviewText",
    "transcript", "transcriptCount", "transcriptList",
    "insertBreak", "breakMenu", "breakPresets",
    "insertSpeaker", "speakerMenu", "speakerPresets",
    "tabSettings", "tabHistory", "settingsPanel", "historyPanel", "historyCount",
    "historyNotice", "historyList", "historyUsage", "clearHistory", "voiceMenu",
    "voiceShape", "voiceName", "voiceMeta", "tiers", "primarySliders",
    "controlHint", "reset", "modelList", "storage", "storageTotal", "clearModels",
    "studio",
  ];
  for (const id of ids) {
    const el = new MockElement(id === "text" ? "textarea" : id === "exportFmt" ? "select" : "div");
    el.id = id;
    if (id === "mdl" || id === "rtf") el.appendChild(new MockElement("i"));
    if (id === "go") { const ic = new MockElement("span"); ic.className = "ms i-play_arrow"; el.appendChild(ic); }
    if (id === "exportFmt") el.value = "wav";
    byId.set("#" + id, el);
  }
  const countWrap = new MockElement("span");
  countWrap.appendChild(byId.get("#count"));
  byId.get("#studio").classList.add("on");
  const examplesMenu = new MockElement("details");
  examplesMenu.className = "examples";
  byId.set(".examples", examplesMenu);

  const playCalls = [];
  const historyAdded = [];
  let lastPb = null;

  const mockModels = {};
  for (const t of TIERS_JSON.tiers) {
    mockModels[t.id] = { label: t.label, bytes: t.int8_bytes, lang: t.lang };
  }

  const mockVoice = {
    _disposed: false,
    info: { loadMs: 10 },
    async switchModel() { return mockVoice; },
    play(text, opts) {
      playCalls.push({ text, opts });
      const handlers = new Map();
      const fakeBlob = new Blob([new Uint8Array(64)], { type: "audio/wav" });
      const pb = {
        playing: true,
        paused: false,
        currentTime: 0,
        duration: 2.0,
        bufferedDuration: 2.0,
        estimatedDuration: 2.0,
        bufferedChunks: 2,
        totalChunks: 2,
        bufferingComplete: true,
        synthesizing: false,
        currentChunkIndex: 0,
        segments: [
          { index: 0, text: "नमस्ते!", startTime: 0, endTime: 0.9, duration: 1.0, speechDuration: 0.9, pause: 0.1, model: "sakhiya-laya", speaker: "Sakhiya Laya" },
          { index: 1, text: "Hello there!", startTime: 1.0, endTime: 1.9, duration: 1.0, speechDuration: 0.9, pause: 0.1, model: "sakhiya-laya-en", speaker: "Sakhiya Laya EN" }
        ],
        on(ev, fn) { if (!handlers.has(ev)) handlers.set(ev, []); handlers.get(ev).push(fn); return pb; },
        emit(ev, payload) { for (const fn of [...(handlers.get(ev) || [])]) fn(payload); },
        stop() { pb.playing = false; },
        cancel() { pb.playing = false; pb.synthesizing = false; },
        wavBlob() { return fakeBlob; },
      };
      lastPb = pb;
      return pb;
    }
  };

  const docListeners = new Map();
  const document = {
    activeElement: null,
    createElement: tag => new MockElement(tag),
    querySelector(sel) {
      if (sel === "#go .ms") return byId.get("#go").children[0];
      if (byId.has(sel)) return byId.get(sel);
      if (sel.startsWith("#r_") || sel.startsWith("#v_")) {
        if (!byId.has(sel)) {
          const e = new MockElement(sel.startsWith("#r_") ? "input" : "b");
          e.value = "1";
          byId.set(sel, e);
        }
        return byId.get(sel);
      }
      return null;
    },
    querySelectorAll: () => [],
    addEventListener(type, fn) { if (!docListeners.has(type)) docListeners.set(type, []); docListeners.get(type).push(fn); },
    body: new MockElement("body"),
  };

  const ctx = vm.createContext({
    console,
    URL: Object.assign(function (...a) { return new URL(...a); }, { createObjectURL: () => "blob:mock", revokeObjectURL: () => {} }),
    Blob, Set, Map, Promise, Event: class Event { constructor(t) { this.type = t; } },
    addEventListener() {},
    removeEventListener() {},
    performance: { now: () => 0 },
    setTimeout, clearTimeout,
    requestAnimationFrame: () => 0,
    cancelAnimationFrame: () => {},
    location: new URL("https://example.org/"),
    document,
    fetch: async () => ({ ok: true, async json() { return TIERS_JSON; } }),
    Sakhiya: {
      models: mockModels,
      base: "https://example.org/",
      resolveModelUrls: (_b, id) => [`https://example.org/models/${id}/`],
      async load() { return mockVoice; },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: false }),
      warm() {},
    },
    SakhiyaHistory: {
      async init() { return { mode: "indexeddb" }; },
      async list() { return []; },
      makeSnippet: s => String(s || "").trim().slice(0, 80),
      makeFilename: (id, ts, ext = "wav") => `sakhiya-${id}-${ts}.${ext}`,
      formatBytes: b => `${b} B`,
      async add(entry) {
        const item = { id: "take-" + (historyAdded.length + 1), ...entry };
        historyAdded.push(item);
        return { items: [item], evictedIds: [], mode: "indexeddb" };
      },
    },
  });
  ctx.window = ctx;
  vm.runInContext(readDoc("app.js") + "\n;globalThis.__app = { PRESETS, stripMarkdownForSpeech, stripBreakTags, getTextSelection, validateVoiceTags };", ctx, { filename: "docs/app.js" });
  vm.runInContext(readDoc("studio.js"), ctx, { filename: "docs/studio.js" });
  await flush(); await flush();

  // 3a. Dialogue preset exists in PRESETS
  const dialoguePreset = ctx.__app.PRESETS.find(p => /dialogue/i.test(p[0]));
  assert.ok(dialoguePreset, "PRESETS must include a multi-voice dialogue preset");
  assert.ok(dialoguePreset[1].includes("[voice:sakhiya-laya]") && dialoguePreset[1].includes("[voice:sakhiya-laya-en]"));

  // 3b. Insert speaker menu populated with all 9 voices, inserts [voice:<id>] at cursor, #count strips tags
  const speakerPresets = byId.get("#speakerPresets");
  assert.equal(speakerPresets.children.length, 9, "Insert speaker menu must list all 9 voices");
  const ta = byId.get("#text");
  ta.value = "नमस्ते।";
  ta.selectionStart = ta.value.length;
  ta.selectionEnd = ta.value.length;
  const enOpt = speakerPresets.children.find(c => c.dataset.voice === "sakhiya-laya-en");
  assert.ok(enOpt, "Speaker menu must include sakhiya-laya-en");
  enOpt.click();
  assert.equal(ta.value, "नमस्ते।\n[voice:sakhiya-laya-en] ");
  assert.equal(byId.get("#count").textContent, String("नमस्ते।\n ".length), "#count must exclude [voice:...] tag characters");

  // 3c. Markdown import preserves both [voice:...] and <break /> tags
  const mdInput = "# Podcast\n\n[voice:sakhiya-laya] **नमस्ते!** <break time=\"0.5s\" />\n[voice:sakhiya-laya-en] *Hello* from [Sakhiya](https://example.org)!";
  const cleaned = ctx.__app.stripMarkdownForSpeech(mdInput);
  assert.ok(cleaned.includes("[voice:sakhiya-laya]"), `Markdown import must preserve Nepali voice tag:\n${cleaned}`);
  assert.ok(cleaned.includes("[voice:sakhiya-laya-en]"), `Markdown import must preserve EN voice tag:\n${cleaned}`);
  assert.ok(cleaned.includes('<break time="0.5s" />'), `Markdown import must preserve <break> tag:\n${cleaned}`);
  assert.doesNotMatch(cleaned, /\*\*|https:\/\/example\.org/);

  // 3d. Selection playback resolves last active [voice:...] tag before selection
  ta.value = "[voice:sakhiya-laya] नमस्ते।\n[voice:sakhiya-laya-en] First English line. Second English line.";
  const selStart = ta.value.indexOf("Second English line.");
  ta.selectionStart = selStart;
  ta.selectionEnd = ta.value.length;
  const sel = ctx.__app.getTextSelection(ta);
  assert.equal(sel.leadingVoice, "sakhiya-laya-en");
  assert.equal(sel.speakText, "[voice:sakhiya-laya-en] Second English line.");
  assert.equal(sel.selectedChars, "Second English line.".length);

  // 3e. Unknown voice tag validation in Studio shows actionable #msg and blocks synthesis
  ta.selectionStart = 0;
  ta.selectionEnd = 0;
  ta.value = "[voice:unknown] Hello world";
  playCalls.length = 0;
  await byId.get("#go").onclick();
  assert.equal(playCalls.length, 0, "Invalid [voice:unknown] must not invoke voice.play()");
  assert.match(byId.get("#msg").textContent, /Unknown voice tag.*\[voice:unknown\].*sakhiya-laya/);

  // 3f. Multi-voice playback renders speaker badges in #transcriptList and saves Multi-voice (2) in SakhiyaHistory
  ta.value = "[voice:sakhiya-laya] नमस्ते!\n[voice:sakhiya-laya-en] Hello there!";
  byId.get("#msg").textContent = "";
  await byId.get("#go").onclick();
  assert.equal(playCalls.length, 1);
  assert.ok(lastPb, "Playback should be active");
  lastPb.emit("start", { latencyMs: 10 });
  lastPb.emit("chunk", { index: 1, total: 2, norm: "Hello there!", bufferingComplete: true });
  await flush();

  const badges = byId.get("#transcriptList").querySelectorAll(".transcript-speaker");
  assert.equal(badges.length, 2, "Transcript must render speaker badges for multi-voice take");
  assert.equal(badges[0].textContent, "Sakhiya Laya");
  assert.equal(badges[1].textContent, "Sakhiya Laya EN");

  const segBtns = byId.get("#transcriptList").querySelectorAll(".transcript-seg");
  assert.equal(segBtns[0].lang, "ne", "Nepali turn segment must have lang='ne'");
  assert.equal(segBtns[1].lang, "en", "English turn segment must have lang='en'");

  assert.equal(historyAdded.length, 1, "Completed multi-voice take must be saved to SakhiyaHistory");
  assert.equal(historyAdded[0].modelLabel, "Multi-voice (2)");
  assert.equal(historyAdded[0].text, ta.value, "History entry must preserve full tagged text for restore");
  assert.doesNotMatch(historyAdded[0].snippet, /\[voice:/, "History snippet must strip raw voice tags");

  console.log("PASS: Studio Insert speaker, Markdown import, selection voice resolution, validation, transcript badges, and Multi-voice history");
}

// =============================================================================
// 4. Studio History: real SakhiyaHistory multi-voice voice filter dropdown
//    and visible-take scoped ZIP export
// =============================================================================
{
  class MockClassList {
    constructor(el) { this.el = el; }
    _read() { return new Set(String(this.el.className || "").split(/\s+/).filter(Boolean)); }
    _write(set) { this.el.className = [...set].join(" "); }
    add(...cls) { const s = this._read(); cls.forEach(c => c && s.add(c)); this._write(s); }
    remove(...cls) { const s = this._read(); cls.forEach(c => s.delete(c)); this._write(s); }
    toggle(c, force) {
      const s = this._read();
      const on = force === undefined ? !s.has(c) : !!force;
      if (on) s.add(c); else s.delete(c);
      this._write(s);
      return on;
    }
    contains(c) { return this._read().has(c); }
  }

  class MockElement {
    constructor(tag = "div") {
      this.tagName = tag.toUpperCase();
      this.id = "";
      this.className = "";
      this.classList = new MockClassList(this);
      this.dataset = {};
      this.style = {};
      this.attributes = new Map();
      this.children = [];
      this.parentElement = null;
      this.hidden = false;
      this.disabled = false;
      this.checked = false;
      this.value = "";
      this.textContent = "";
      this.title = "";
      this.lang = "";
      this._listeners = new Map();
    }
    set innerHTML(v) {
      if (v === "") this.children = [];
      this._innerHTML = v;
    }
    get innerHTML() { return this._innerHTML || ""; }
    get options() { return this.children.filter(c => c.tagName === "OPTION"); }
    get lastElementChild() { return this.children[this.children.length - 1] || null; }
    appendChild(child) {
      child.parentElement = this;
      this.children.push(child);
      return child;
    }
    append(...nodes) {
      for (const n of nodes) {
        if (typeof n === "object" && n) this.appendChild(n);
      }
    }
    remove() {
      if (!this.parentElement) return;
      const idx = this.parentElement.children.indexOf(this);
      if (idx >= 0) this.parentElement.children.splice(idx, 1);
      this.parentElement = null;
    }
    setAttribute(k, v) { this.attributes.set(k, String(v)); }
    getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
    removeAttribute(k) { this.attributes.delete(k); }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    removeEventListener(type, fn) {
      const arr = this._listeners.get(type);
      if (!arr) return;
      const i = arr.indexOf(fn);
      if (i >= 0) arr.splice(i, 1);
    }
    contains(node) { return node === this || this.children.some(c => c.contains(node)); }
    closest(sel) {
      if (sel === "[data-voice]" && this.dataset.voice) return this;
      if (sel === "[data-break]" && this.dataset.break) return this;
      return this.parentElement ? this.parentElement.closest(sel) : null;
    }
    dispatchEvent(ev) {
      if (ev.type === "input" && typeof this.oninput === "function") this.oninput(ev);
      if (ev.type === "change" && typeof this.onchange === "function") this.onchange(ev);
      for (const fn of [...(this._listeners.get(ev.type) || [])]) fn(ev);
    }
    focus() {}
    querySelector(sel) {
      const found = this.querySelectorAll(sel)[0];
      if (found) return found;
      if (sel === ".ms" || sel === "summary" || sel === "input" || sel === "button") {
        return new MockElement("span");
      }
      return null;
    }
    querySelectorAll(sel) {
      const out = [];
      const matches = node => {
        if (sel.startsWith(".")) return node.className.split(/\s+/).includes(sel.slice(1));
        if (sel.startsWith("[data-action=")) {
          const m = sel.match(/\[data-action="([^"]+)"\]/);
          return m && node.dataset.action === m[1];
        }
        return node.tagName.toLowerCase() === sel.toLowerCase();
      };
      const walk = node => {
        for (const c of node.children) {
          if (matches(c)) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    click() {
      const ev = { target: this, preventDefault() {} };
      if (typeof this.onclick === "function") this.onclick(ev);
      for (const fn of [...(this._listeners.get("click") || [])]) fn(ev);
    }
  }

  const byId = new Map();
  const ids = [
    "text", "count", "presets", "clearText", "langNotice", "langNoticeText",
    "switchNeVoice", "tryEnExample", "msg", "go", "golbl", "mdl", "rtf",
    "loadWave", "player", "playerToggle", "playerReplay", "playerWave",
    "playerScrub", "playerTime", "playerMeta", "exportSplit", "dl", "dlLbl",
    "exportFmt", "devaPreview", "devaPreviewLabel", "devaPreviewText",
    "transcript", "transcriptCount", "transcriptList",
    "insertBreak", "breakMenu", "breakPresets",
    "insertSpeaker", "speakerMenu", "speakerPresets",
    "tabSettings", "tabHistory", "settingsPanel", "historyPanel", "historyCount",
    "historyNotice", "historyStatus", "historyFilters", "historySearch",
    "historyVoiceFilter", "historyToolbar", "historyExportFmt",
    "downloadHistoryZip", "downloadHistoryZipLbl",
    "historyList", "historyUsage", "clearHistory", "voiceMenu",
    "voiceShape", "voiceName", "voiceMeta", "tiers", "primarySliders",
    "controlHint", "reset", "modelList", "storage", "storageTotal", "clearModels",
    "studio",
  ];
  for (const id of ids) {
    const tag = id === "text" ? "textarea"
      : (id === "exportFmt" || id === "historyVoiceFilter" || id === "historyExportFmt") ? "select"
      : id === "historySearch" ? "input"
      : "div";
    const el = new MockElement(tag);
    el.id = id;
    if (id === "mdl" || id === "rtf") el.appendChild(new MockElement("i"));
    if (id === "go") { const ic = new MockElement("span"); ic.className = "ms i-play_arrow"; el.appendChild(ic); }
    if (id === "exportFmt" || id === "historyExportFmt") el.value = "wav";
    if (id === "historyVoiceFilter") el.value = "all";
    byId.set("#" + id, el);
  }
  const countWrap = new MockElement("span");
  countWrap.appendChild(byId.get("#count"));
  byId.get("#studio").classList.add("on");
  const examplesMenu = new MockElement("details");
  examplesMenu.className = "examples";
  byId.set(".examples", examplesMenu);

  const mockModels = {};
  for (const t of TIERS_JSON.tiers) {
    mockModels[t.id] = { label: t.label, bytes: t.int8_bytes, lang: t.lang };
  }

  const downloads = [];
  const docBody = new MockElement("body");
  const document = {
    activeElement: null,
    createElement: tag => {
      const el = new MockElement(tag);
      if (tag === "a") {
        el.click = () => downloads.push({ href: el.href, download: el.download });
      }
      return el;
    },
    querySelector(sel) {
      if (sel === "#go .ms") return byId.get("#go").children[0];
      if (byId.has(sel)) return byId.get(sel);
      if (sel.startsWith("#r_") || sel.startsWith("#v_")) {
        if (!byId.has(sel)) {
          const e = new MockElement(sel.startsWith("#r_") ? "input" : "b");
          e.value = "1";
          byId.set(sel, e);
        }
        return byId.get(sel);
      }
      return null;
    },
    querySelectorAll: () => [],
    addEventListener() {},
    body: docBody,
  };

  const ctx = vm.createContext({
    console,
    Date,
    Math,
    Number,
    String,
    Array,
    Object,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Int16Array,
    Uint32Array,
    TextEncoder,
    URL: Object.assign(function (...a) { return new URL(...a); }, { createObjectURL: () => "blob:zip-mock", revokeObjectURL: () => {} }),
    Blob, Set, Map, Promise, Error,
    Event: class Event { constructor(t) { this.type = t; } },
    addEventListener() {},
    removeEventListener() {},
    performance: { now: () => 0 },
    setTimeout, clearTimeout,
    requestAnimationFrame: () => 0,
    cancelAnimationFrame: () => {},
    location: new URL("https://example.org/"),
    document,
    fetch: async () => ({ ok: true, async json() { return TIERS_JSON; } }),
    Sakhiya: {
      models: mockModels,
      base: "https://example.org/",
      resolveModelUrls: (_b, id) => [`https://example.org/models/${id}/`],
      async load() { return { info: { loadMs: 5 }, async switchModel() { return this; } }; },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: false }),
      warm() {},
    },
  });
  ctx.window = ctx;
  ctx.globalThis = ctx;

  // Load real history.js first, then seed takes before studio.js initializes
  vm.runInContext(readDoc("history.js"), ctx, { filename: "docs/history.js" });
  const zipCalls = [];
  const origBuildZipBlob = ctx.SakhiyaHistory.buildZipBlob;
  ctx.SakhiyaHistory.buildZipBlob = async entries => {
    zipCalls.push(entries.map(e => e.name));
    return origBuildZipBlob(entries);
  };

  await ctx.SakhiyaHistory.add({
    id: "take-ne",
    blob: new Blob([new Uint8Array(128)], { type: "audio/wav" }),
    text: "नमस्ते नेपाल!",
    modelId: "sakhiya-laya",
    modelLabel: "Sakhiya Laya",
    duration: 1.2,
    createdAt: 1000,
    filename: "sakhiya-laya-1000.wav",
  });
  await ctx.SakhiyaHistory.add({
    id: "take-en",
    blob: new Blob([new Uint8Array(128)], { type: "audio/wav" }),
    text: "Hello from English voice.",
    modelId: "sakhiya-laya-en",
    modelLabel: "Sakhiya Laya EN",
    duration: 1.4,
    createdAt: 2000,
    filename: "sakhiya-laya-en-2000.wav",
  });
  await ctx.SakhiyaHistory.add({
    id: "take-mv",
    blob: new Blob([new Uint8Array(256)], { type: "audio/wav" }),
    text: "[voice:sakhiya-laya] नमस्ते! [voice:sakhiya-laya-en] Welcome!",
    modelId: "sakhiya-laya",
    modelLabel: "Multi-voice (2)",
    voices: ["sakhiya-laya", "sakhiya-laya-en"],
    duration: 2.5,
    createdAt: 3000,
    filename: "sakhiya-laya-3000.wav",
  });

  vm.runInContext(readDoc("app.js"), ctx, { filename: "docs/app.js" });
  vm.runInContext(readDoc("studio.js"), ctx, { filename: "docs/studio.js" });
  await flush(); await flush();

  // 4a. Voice dropdown has canonical names + synthetic Multi-voice option
  const voiceSelect = byId.get("#historyVoiceFilter");
  assert.deepEqual(
    voiceSelect.options.map(o => ({ value: o.value, label: o.textContent })),
    [
      { value: "all", label: "All voices" },
      { value: "multi-voice", label: "Multi-voice" },
      { value: "sakhiya-laya", label: "Sakhiya Laya" },
      { value: "sakhiya-laya-en", label: "Sakhiya Laya EN" },
    ],
    "Voice filter dropdown must show All voices, Multi-voice, and canonical voice names"
  );

  // 4b. Filtering by sakhiya-laya-en shows both the EN take and the bilingual multi-voice take
  voiceSelect.value = "sakhiya-laya-en";
  voiceSelect.onchange();
  assert.deepEqual(
    byId.get("#historyList").querySelectorAll(".history-item").map(c => c.dataset.id),
    ["take-mv", "take-en"]
  );

  // 4c. Filtering by multi-voice shows only the bilingual multi-voice take
  voiceSelect.value = "multi-voice";
  voiceSelect.onchange();
  assert.deepEqual(
    byId.get("#historyList").querySelectorAll(".history-item").map(c => c.dataset.id),
    ["take-mv"]
  );

  // 4d. Check two takes across voices, filter to sakhiya-laya (hiding take-en), verify Download ZIP (1) and scoped export
  voiceSelect.value = "all";
  voiceSelect.onchange();
  const cards = byId.get("#historyList").querySelectorAll(".history-item");
  assert.equal(cards.length, 3);
  for (const idToCheck of ["take-ne", "take-en"]) {
    const card = cards.find(c => c.dataset.id === idToCheck);
    const cb = card.querySelector(".history-check");
    cb.checked = true;
    cb.onchange();
  }
  const zipBtn = byId.get("#downloadHistoryZip");
  const zipLbl = byId.get("#downloadHistoryZipLbl");
  assert.equal(zipLbl.textContent, "Download ZIP (2)");
  assert.equal(zipBtn.disabled, false);

  // Filter to sakhiya-laya -> hides take-en, leaving only take-ne checked among visible takes
  voiceSelect.value = "sakhiya-laya";
  voiceSelect.onchange();
  assert.equal(zipLbl.textContent, "Download ZIP (1)", "ZIP button label must count only visible checked takes");
  assert.equal(zipBtn.disabled, false);

  await zipBtn.onclick();
  assert.equal(zipCalls.length, 1, "ZIP export must invoke buildZipBlob once");
  assert.deepEqual(Array.from(zipCalls[0]), ["sakhiya-laya-1000.wav"], "ZIP archive must contain only the visible checked take");
  assert.equal(downloads.length, 1);
  assert.match(downloads[0].download, /\.zip$/);

  // Filter to multi-voice -> neither take-ne nor take-en is visible, so Download ZIP must disable
  voiceSelect.value = "multi-voice";
  voiceSelect.onchange();
  assert.equal(zipLbl.textContent, "Download ZIP");
  assert.equal(zipBtn.disabled, true);

  console.log("PASS: Studio History multi-voice filter dropdown and visible-only ZIP export");
}
