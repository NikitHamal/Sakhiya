// Regression tests for decoupled background synthesis, early stop export completion,
// forward scrubbing, bounded AudioBuffer memory, explicit cancellation, and multi-format export.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');

// 1. Controllable worker harness to test async background buffering, early stop, forward seek, and cancel.
{
  const activeNodes = new Set();
  const startedNodes = [];
  let createdBuffers = 0;

  class MockAudioContext {
    currentTime = 0;
    createBuffer(_, length, rate) {
      createdBuffers++;
      const data = new Float32Array(length);
      return {
        duration: length / rate,
        sampleRate: rate,
        length,
        copyToChannel(src) { data.set(src.subarray(0, length)); },
        getChannelData() { return data; }
      };
    }
    createBufferSource() {
      const node = {
        buffer: null,
        connect() {},
        start(when, offset = 0) {
          startedNodes.push({ node, when, offset, buffer: node.buffer });
          activeNodes.add(node);
        },
        stop() {},
        disconnect() { activeNodes.delete(node); }
      };
      return node;
    }
    async close() {}
  }

  let speakQueue = [];
  const workerLog = [];
  let cancelledThrough = 0;

  class StepWorker {
    postMessage(msg) {
      workerLog.push(msg);
      if (msg.type === 'init') {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
        return;
      }
      if (msg.type === 'cancel') {
        cancelledThrough = Math.max(cancelledThrough, msg.group || 0);
        // Drain any queued speaks for cancelled groups
        const remaining = [];
        for (const item of speakQueue) {
          if (item.msg.group > 0 && item.msg.group <= cancelledThrough) {
            queueMicrotask(() => this.onmessage({ data: { id: item.msg.id, type: 'cancelled' } }));
          } else {
            remaining.push(item);
          }
        }
        speakQueue = remaining;
        return;
      }
      if (msg.type === 'switchModel') {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
        return;
      }
      if (msg.type === 'speak') {
        speakQueue.push({ worker: this, msg });
      }
    }
    terminate() {}
  }

  const resolveNextSpeak = async (amp = 0.25, samples = 24000) => {
    await flush();
    const next = speakQueue.shift();
    assert.ok(next, 'Expected a pending speak request in worker queue');
    const { worker, msg } = next;
    if (msg.group > 0 && msg.group <= cancelledThrough) {
      worker.onmessage({ data: { id: msg.id, type: 'cancelled' } });
    } else {
      const wav = new Float32Array(samples).fill(amp);
      worker.onmessage({ data: { id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text, ms: 20 } });
    }
    await flush();
  };

  const env = vm.createContext({
    Worker: StepWorker, URL, Blob, AudioContext: MockAudioContext, performance, console, document: {},
    location: new URL('https://example.org/'), setTimeout: queueMicrotask
  });
  env.window = env;
  vm.runInContext(source('sakhiya.js'), env, { filename: 'sakhiya.js' });

  const voice = await env.Sakhiya.load();
  const multiSentence = [
    'नमस्ते सबैजनालाई। म सखिया तपाईंको समाचार वाचक।',
    'आजको विशेष प्राविधिक बुलेटिनमा हामी विश्वभर भइरहेका कृत्रिम बुद्धिमत्ताका नवीनतम उपलब्धिहरू, नेपाली प्रविधि क्षेत्रको तीव्र विकास र मोबाइल एप्लिकेसन निर्माणमा आएका नयाँ परिवर्तनहरूबारे विस्तृत चर्चा गर्नेछौँ।',
    'प्रविधिको दुनियाँ हरेक दिन नयाँ मोड लिइरहेको छ र त्यसको प्रत्यक्ष प्रभाव हाम्रो दैनिक जीवन, शिक्षा र व्यवसायमा पर्न थालेको छ।',
    'नेपाल विद्युत प्राधिकरणले आगामी वर्षायाममा थप चार सय पचास मेगावाट स्वच्छ जलविद्युत ऊर्जा छिमेकी मुलुकहरूमा निर्यात गर्ने महत्त्वाकांक्षी योजना सार्वजनिक गरेको छ।',
    'अन्त्यमा आजको मौसम पूर्वानुमान अनुसार काठमाडौँ उपत्यकामा मौसम आंशिक बदली रहनेछ।'
  ].join('\n');
  const chunks = env.Sakhiya.chunkText(multiSentence);
  assert.ok(chunks.length >= 4, `Expected >= 4 chunks, got ${chunks.length}`);

  // Test A: Early stop silences playback immediately while background synthesis completes all chunks & unlocks WAV export.
  const pb1 = voice.play(multiSentence);
  const chunkEvents = [];
  pb1.on('chunk', e => chunkEvents.push(e));

  // Resolve chunk 1 -> starts playing immediately
  await resolveNextSpeak(0.2);
  assert.equal(pb1.playing, true);
  assert.equal(activeNodes.size, 1);
  assert.equal(pb1.bufferedChunks, 1);
  assert.equal(pb1.bufferingComplete, false);
  assert.equal(pb1.synthesizing, true);

  // Stop playback after chunk 1!
  pb1.stop();
  await pb1.done;
  assert.equal(pb1.playing, false, 'stop() must silence playback immediately');
  assert.equal(activeNodes.size, 0, 'stop() must disconnect all Web Audio nodes');
  assert.equal(pb1.synthesizing, true, 'stop() must keep background synthesis active');
  assert.ok(!workerLog.some(m => m.type === 'cancel'), 'stop() must NOT send cancel to worker');

  // Remaining chunks continue synthesizing in background
  for (let i = 1; i < chunks.length; i++) {
    await resolveNextSpeak(0.2 + i * 0.05);
  }
  assert.equal(pb1.bufferedChunks, chunks.length, 'all chunks should finish buffering after early stop');
  assert.equal(pb1.bufferingComplete, true);
  assert.equal(pb1.synthesizing, false);
  assert.equal(activeNodes.size, 0, 'no audio nodes should start while stopped');

  // Verify full-length WAV export contains all chunks with valid RIFF/WAVE header
  const wavRes = await pb1.exportAudio('wav');
  assert.equal(wavRes.format, 'wav');
  assert.equal(wavRes.fallback, false);
  const wavBuf = await wavRes.blob.arrayBuffer();
  const dv = new DataView(wavBuf);
  assert.equal(String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)), 'RIFF');
  assert.equal(String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11)), 'WAVE');
  assert.equal(dv.getUint32(24, true), 24000, 'WAV sample rate should be 24000 Hz');
  const pcmData = pb1.getPcm16();
  assert.equal(dv.getUint32(40, true), pcmData.totalSamples * 2, 'WAV data size must match total PCM16 samples across all chunks');

  // Test B: Automatic fallback to WAV when Opus/MP3 is unavailable (AudioEncoder absent in Node VM).
  const opusFallback = await pb1.exportAudio('opus');
  assert.equal(opusFallback.format, 'wav', 'Opus should automatically fall back to WAV when WebCodecs is unavailable');
  assert.equal(opusFallback.fallback, true);
  assert.equal(opusFallback.blob.size, wavRes.blob.size);

  // Test C: Background buffering + forward seek to final sentence while sentence 1 plays + bounded AudioBuffer allocation.
  createdBuffers = 0;
  startedNodes.length = 0;
  const pb2 = voice.play(multiSentence);
  for (let i = 0; i < chunks.length; i++) {
    await resolveNextSpeak(0.15 + i * 0.05);
  }
  assert.equal(pb2.bufferedChunks, chunks.length);
  assert.equal(activeNodes.size, 2, 'Web Audio must keep at most 2 nodes active even when all chunks are buffered');
  assert.equal(createdBuffers, 2, 'AudioBuffers must only be allocated for the active playback window, not all background chunks');

  // Forward seek to the last sentence (well past chunk 1 & 2)
  const targetSec = pb2.bufferedDuration - 0.3;
  assert.ok(targetSec > 2.5, 'target should be deep in the background-buffered passage');
  pb2.seek(targetSec);
  assert.ok(Math.abs(pb2.currentTime - targetSec) < 0.05, 'seek() must jump to background-buffered timestamp without clamping to chunk 1');
  assert.equal(pb2.currentChunkIndex, chunks.length - 1, 'currentChunkIndex should jump to the last chunk');
  assert.ok(activeNodes.size >= 1 && activeNodes.size <= 2);

  // Test D: New play() cancels in-flight background synthesis from previous stopped playback.
  workerLog.length = 0;
  const pb3 = voice.play(multiSentence);
  await resolveNextSpeak(0.2);
  pb3.stop();
  await pb3.done;
  assert.equal(pb3.synthesizing, true);
  const pb4 = voice.play('अर्को पाठ।');
  assert.ok(workerLog.some(m => m.type === 'cancel'), 'new play() must cancel in-flight background synthesis from previous run');
  assert.equal(pb3.synthesizing, false);
  await resolveNextSpeak(0.2);
  pb4.cancel();
  await pb4.done;

  // Test E: switchModel cancels in-flight background synthesis even after stop().
  workerLog.length = 0;
  const pb5 = voice.play(multiSentence);
  await resolveNextSpeak(0.2);
  pb5.stop();
  await pb5.done;
  assert.equal(pb5.synthesizing, true);
  await voice.switchModel({ model: 'sakhiya-2-lite' });
  assert.ok(workerLog.some(m => m.type === 'cancel'), 'switchModel() must cancel in-flight background synthesis');
  assert.equal(pb5.synthesizing, false);

  voice.dispose();
  console.log('PASS: decoupled background synthesis, early stop export, forward seek, bounded AudioBuffer memory, and cancel lifecycle');
}

// 2. Unit-test audio-encoder-worker.js: RFC 7845 Ogg Opus muxer, CRC-32, resampler, and MP3 worker protocol.
{
  const encPosted = [];
  const encEnv = vm.createContext({
    console, Uint8Array, Int16Array, Float32Array, Uint32Array, DataView, ArrayBuffer, TextEncoder, Math, Number, String, Error,
    postMessage(msg) { encPosted.push(msg); },
    importScripts() {
      // Mock lamejs for unit testing worker MP3 path without network
      encEnv.lamejs = {
        Mp3Encoder: class {
          constructor(ch, sr, kbps) { this.ch = ch; this.sr = sr; this.kbps = kbps; this.frames = 0; }
          encodeBuffer(samples) {
            this.frames += samples.length;
            // Emit valid MPEG frame sync header (0xFF 0xFB) bytes
            return new Uint8Array([0xff, 0xfb, 0x90, 0x00, 0x01, 0x02]);
          }
          flush() { return new Uint8Array([0xff, 0xfb, 0x90, 0x00]); }
        }
      };
    }
  });
  encEnv.self = encEnv;
  vm.runInContext(source('audio-encoder-worker.js'), encEnv, { filename: 'audio-encoder-worker.js' });

  const api = encEnv.SakhiyaAudioEncoder;
  // Verify Ogg Opus muxer output structure
  const fakePackets = [
    { data: new Uint8Array([0xf8, 0x01, 0x02, 0x03]), samples48k: 960 },
    { data: new Uint8Array([0xf8, 0x04, 0x05, 0x06]), samples48k: 960 }
  ];
  const ogg = api.muxOggOpus(fakePackets, 24000, 312, 1920);
  const dv = new DataView(ogg.buffer, ogg.byteOffset, ogg.byteLength);
  // Page 0: OggS + BOS (0x02) + OpusHead
  assert.equal(String.fromCharCode(ogg[0], ogg[1], ogg[2], ogg[3]), 'OggS');
  assert.equal(ogg[5], 0x02, 'First Ogg page must have BOS flag');
  assert.equal(String.fromCharCode(...ogg.subarray(28, 36)), 'OpusHead');
  assert.equal(dv.getUint16(38, true), 312, 'OpusHead pre-skip must match');
  assert.equal(dv.getUint32(40, true), 24000, 'OpusHead input sample rate must be 24000');
  // Verify Page 0 CRC-32
  const page0Len = 27 + 1 + 19;
  const savedCrc = dv.getUint32(22, true);
  const page0Copy = new Uint8Array(ogg.subarray(0, page0Len));
  new DataView(page0Copy.buffer).setUint32(22, 0, true);
  assert.equal(api.oggCrc(page0Copy), savedCrc, 'Ogg page CRC-32 must be valid');
  // Verify OpusTags on page 1
  assert.equal(String.fromCharCode(...ogg.subarray(page0Len, page0Len + 4)), 'OggS');
  assert.equal(String.fromCharCode(...ogg.subarray(page0Len + 28, page0Len + 36)), 'OpusTags');
  // Verify final page has EOS (0x04)
  const page1Segs = ogg[page0Len + 26];
  let page1Payload = 0;
  for (let i = 0; i < page1Segs; i++) page1Payload += ogg[page0Len + 27 + i];
  const page2Off = page0Len + 27 + page1Segs + page1Payload;
  assert.equal(String.fromCharCode(...ogg.subarray(page2Off, page2Off + 4)), 'OggS');
  assert.equal(ogg[page2Off + 5], 0x04, 'Final Ogg page must have EOS flag');

  // Verify linear resampler 24k -> 48k
  const f32 = Float32Array.of(0, 1, 0, -1);
  const up = api.resampleLinear(f32, 24000, 48000);
  assert.equal(up.length, 8);
  assert.ok(Math.abs(up[1] - 0.5) < 1e-6);

  // Verify MP3 worker message path
  const pcm = new Int16Array(2400);
  await encEnv.onmessage({ data: { id: 1, type: 'encode', format: 'mp3', pcm16: pcm, sampleRate: 24000, bitrate: 128000 } });
  assert.equal(encPosted.length, 1);
  assert.equal(encPosted[0].type, 'encoded');
  assert.equal(encPosted[0].mimeType, 'audio/mpeg');
  assert.equal(encPosted[0].ext, 'mp3');
  assert.ok(encPosted[0].buffer.byteLength > 0);
  console.log('PASS: Ogg Opus muxer (RFC 7845 + CRC-32), resampler, and MP3 worker encoding contract');
}

// 3. Studio export button markup, CSS cursor rules, and generation-guarded state machine tests.
{
  const html = source('index.html');
  assert.match(
    html,
    /<button\s+type="button"\s+class="btn tonal"\s+id="dl"\s+disabled>/,
    'docs/index.html must declare #dl as a native <button type="button" class="btn tonal" id="dl" disabled>'
  );
  assert.doesNotMatch(
    html,
    /<a\b[^>]*\bid="dl"/,
    'docs/index.html must not declare #dl as an anchor tag'
  );

  const css = source('styles/workspace.css');
  assert.match(
    css,
    /\.split-btn\s+#dl:disabled,\.split-btn\s+#dl\[aria-disabled=true\]\s*\{[^}]*cursor:not-allowed[^}]*\}/,
    'workspace.css must apply cursor:not-allowed to disabled #dl when not buffering'
  );
  assert.match(
    css,
    /\.split-btn\s+#dl\.is-buffering\s*\{[^}]*cursor:progress[^}]*\}/,
    'workspace.css must scope cursor:progress to .is-buffering'
  );

  // Minimal DOM harness to execute docs/studio.js and verify export state machine,
  // generation guards, URL revocation, and mid-buffer cancellation.
  const makeClassList = () => {
    const set = new Set();
    return {
      add(...xs) { for (const x of xs) set.add(x); },
      remove(...xs) { for (const x of xs) set.delete(x); },
      toggle(x, force) {
        const on = force === undefined ? !set.has(x) : Boolean(force);
        if (on) set.add(x); else set.delete(x);
        return on;
      },
      contains(x) { return set.has(x); }
    };
  };
  const makeEl = (tag = 'div', id = '') => {
    const attrs = new Map();
    const listeners = new Map();
    const node = {
      tagName: tag.toUpperCase(),
      id,
      hidden: false,
      disabled: false,
      value: '',
      textContent: '',
      title: '',
      className: '',
      dataset: {},
      classList: makeClassList(),
      children: [],
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
      removeAttribute(k) { attrs.delete(k); },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatchEvent(ev) {
        const type = typeof ev === 'string' ? ev : ev.type;
        for (const fn of listeners.get(type) || []) fn(ev);
        if (type === 'change' && typeof node.onchange === 'function') node.onchange(ev);
        if (type === 'click' && typeof node.onclick === 'function') node.onclick(ev);
      },
      querySelector() { return null; },
      querySelectorAll() { return []; },
      closest() { return null; },
      append() {},
      appendChild() {},
      remove() {},
      click() {}
    };
    return node;
  };

  const els = new Map();
  const reg = (sel, tag = 'div', id = '') => {
    const node = makeEl(tag, id);
    els.set(sel, node);
    return node;
  };

  const goBtn = reg('#go', 'button', 'go');
  const goMs = reg('#go .ms', 'span');
  const dlBtn = reg('#dl', 'button', 'dl');
  dlBtn.disabled = true;
  const dlLbl = reg('#dlLbl', 'span', 'dlLbl');
  const exportSplit = reg('#exportSplit', 'div', 'exportSplit');
  exportSplit.hidden = true;
  const exportFmt = reg('#exportFmt', 'select', 'exportFmt');
  exportFmt.value = 'wav';
  const msgEl = reg('#msg', 'p', 'msg');
  const textEl = reg('#text', 'textarea', 'text');
  textEl.value = 'पहिलो वाक्य। दोस्रो वाक्य।';
  const tiersEl = reg('#tiers', 'div', 'tiers');
  const clearTextEl = reg('#clearText', 'button', 'clearText');
  const presetsEl = reg('#presets', 'div', 'presets');
  const playerEl = reg('#player', 'div', 'player');
  playerEl.hidden = true;
  const toggleBtn = reg('#playerToggle', 'button', 'playerToggle');
  const toggleMs = makeEl('span');
  toggleBtn.querySelector = s => (s === '.ms' ? toggleMs : null);
  const replayBtn = reg('#playerReplay', 'button', 'playerReplay');
  const waveEl = reg('#playerWave', 'm3-wave', 'playerWave');
  const scrubEl = reg('#playerScrub', 'input', 'playerScrub');
  const timeEl = reg('#playerTime', 'span', 'playerTime');
  const metaEl = reg('#playerMeta', 'p', 'playerMeta');
  const previewEl = reg('#devaPreview', 'div', 'devaPreview');
  const previewTextEl = reg('#devaPreviewText', 'p', 'devaPreviewText');
  const previewLabelEl = reg('#devaPreviewLabel', 'span', 'devaPreviewLabel');

  const downloads = [];
  const createdUrls = [];
  const revokedUrls = [];
  const liveUrls = new Set();
  let urlSeq = 0;

  const MockURL = {
    createObjectURL(blob) {
      const u = `blob:mock/${++urlSeq}`;
      createdUrls.push({ url: u, blob });
      liveUrls.add(u);
      return u;
    },
    revokeObjectURL(u) {
      revokedUrls.push(u);
      liveUrls.delete(u);
    }
  };

  const makeMockPb = ({ totalChunks = 3, exportAudioImpl } = {}) => {
    const handlers = new Map();
    const pb = {
      playing: true,
      paused: false,
      currentTime: 0,
      duration: 0,
      bufferedDuration: 0,
      estimatedDuration: 3,
      bufferedChunks: 0,
      totalChunks,
      bufferingComplete: false,
      synthesizing: true,
      currentChunkIndex: 0,
      on(name, fn) {
        if (!handlers.has(name)) handlers.set(name, []);
        handlers.get(name).push(fn);
        return pb;
      },
      emit(name, payload) {
        for (const fn of handlers.get(name) || []) fn(payload);
      },
      stop() {
        pb.playing = false;
        pb.emit('state', { state: 'stopped', bufferingComplete: pb.bufferingComplete });
      },
      cancel() {
        pb.playing = false;
        pb.synthesizing = false;
        pb.emit('state', { state: 'stopped', bufferingComplete: pb.bufferingComplete });
      },
      pause() { pb.playing = false; pb.paused = true; },
      resume() { pb.playing = true; pb.paused = false; },
      seek() {},
      replay() {},
      wavBlob() {
        return new Blob([`wav-${pb.bufferedChunks}`], { type: 'audio/wav' });
      },
      exportAudio(fmt) {
        if (exportAudioImpl) return exportAudioImpl(fmt, pb);
        return Promise.resolve({
          blob: new Blob([`${fmt}-${pb.bufferedChunks}`], { type: 'audio/mpeg' }),
          format: fmt,
          ext: fmt,
          fallback: false
        });
      }
    };
    return pb;
  };

  let nextPb = null;
  const studioEnv = vm.createContext({
    console,
    Map,
    Set,
    Date,
    Math,
    Number,
    String,
    Array,
    Promise,
    Blob,
    URL: MockURL,
    Event: class { constructor(type) { this.type = type; } },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    document: {
      createElement(tag) {
        const a = makeEl(tag);
        a.click = () => downloads.push({ href: a.href, download: a.download });
        return a;
      },
      body: { appendChild() {} }
    },
    window: null,
    $: sel => els.get(sel) || null,
    el: (tag, cls, txt) => { const n = makeEl(tag); n.className = cls || ''; n.textContent = txt || ''; return n; },
    TIERS: [{ id: 'sakhiya-laya', label: 'Sakhiya Laya', lang: 'ne', int8_bytes: 1000 }],
    st: { tier: 'sakhiya-laya' },
    playback: null,
    renderTiers: () => {},
    tier: () => studioEnv.TIERS[0],
    sliderValues: () => ({ speed: 1 }),
    setBusy: () => {},
    stopPlayback: () => { if (studioEnv.playback) { studioEnv.playback.stop(); studioEnv.playback = null; } },
    speak: async () => { studioEnv.playback = nextPb; },
    Sakhiya: { models: { 'sakhiya-laya': { label: 'Sakhiya Laya', bytes: 1000 } }, supportedExportFormats: () => ({ wav: true, mp3: true, opus: true }) },
    SakhiyaHistory: null,
    fmtBytes: b => `${b} B`,
    makeWavFilename: (m, ts) => `sakhiya-${m}-${ts}.wav`
  });
  studioEnv.window = studioEnv;
  studioEnv.addEventListener = () => {};
  vm.runInContext(source('studio.js'), studioEnv, { filename: 'studio.js' });

  // Scenario A: Buffering -> Ready -> WAV & MP3 export through triggerDownload() without href
  let resolveSlowMp3;
  const pb1 = makeMockPb({
    totalChunks: 2,
    exportAudioImpl: fmt => new Promise(res => { resolveSlowMp3 = () => res({ blob: new Blob(['mp3-take1']), format: fmt, ext: fmt, fallback: false }); })
  });
  nextPb = pb1;
  await goBtn.onclick();
  assert.equal(exportSplit.hidden, false);
  assert.equal(dlBtn.disabled, true);
  assert.equal(dlBtn.classList.contains('is-buffering'), true);
  assert.equal(dlLbl.textContent, 'Buffering 0/2…');

  pb1.bufferedChunks = 1;
  pb1.emit('chunk', { index: 0, total: 2, norm: '', bufferingComplete: false });
  assert.equal(dlLbl.textContent, 'Buffering 1/2…');
  assert.equal(dlBtn.disabled, true);

  pb1.bufferedChunks = 2;
  pb1.bufferingComplete = true;
  pb1.synthesizing = false;
  pb1.emit('chunk', { index: 1, total: 2, norm: '', bufferingComplete: true });
  assert.equal(dlBtn.disabled, false);
  assert.equal(dlBtn.classList.contains('is-buffering'), false);
  assert.equal(dlLbl.textContent, 'Save WAV');
  assert.equal(dlBtn.getAttribute('href'), null, '#dl must never rely on href');

  // Export WAV via triggerDownload()
  await dlBtn.onclick();
  assert.equal(downloads.length, 1);
  assert.match(downloads[0].download, /\.wav$/);

  // Switch to MP3: stays enabled (focusable) even before MP3 is cached
  exportFmt.value = 'mp3';
  exportFmt.dispatchEvent({ type: 'change' });
  assert.equal(dlBtn.disabled, false);
  assert.equal(dlLbl.textContent, 'Save MP3');

  // Scenario B: Start MP3 encode on take 1, then start take 2 before encode resolves
  const encPromise = dlBtn.onclick();
  assert.equal(dlBtn.disabled, true);
  assert.equal(dlBtn.classList.contains('is-buffering'), true);
  assert.equal(dlLbl.textContent, 'Encoding MP3…');

  // Start take 2 while take 1's MP3 encode is still in flight
  pb1.playing = false;
  studioEnv.playback = null;
  let fallbackResolve;
  const pb2 = makeMockPb({
    totalChunks: 2,
    exportAudioImpl: () => Promise.resolve({
      blob: new Blob(['wav-fallback-take2'], { type: 'audio/wav' }),
      format: 'wav',
      ext: 'wav',
      fallback: true
    })
  });
  nextPb = pb2;
  await goBtn.onclick();
  assert.equal(dlBtn.disabled, true);
  assert.equal(dlLbl.textContent, 'Buffering 0/2…');

  // Now resolve stale take 1 MP3 encode -> must revoke stale URL, not download, not mutate take 2
  const downloadsBeforeStale = downloads.length;
  const liveBeforeStale = liveUrls.size;
  resolveSlowMp3();
  await encPromise;
  assert.equal(downloads.length, downloadsBeforeStale, 'stale encode must not trigger a download');
  assert.equal(liveUrls.size, liveBeforeStale, 'stale encode must revoke its created blob URL immediately');
  assert.equal(dlLbl.textContent, 'Buffering 0/2…', 'stale encode must not clobber take 2 export state');
  assert.equal(msgEl.textContent, '', 'stale encode must not clobber #msg');

  // Scenario C: WAV fallback overwrites cached WAV URL and revokes the previous WAV URL
  pb2.bufferedChunks = 2;
  pb2.bufferingComplete = true;
  pb2.synthesizing = false;
  pb2.emit('chunk', { index: 1, total: 2, norm: '', bufferingComplete: true });
  assert.equal(dlBtn.disabled, false);
  const cachedWavUrls = [...liveUrls];
  assert.equal(cachedWavUrls.length, 1, 'take 2 should have exactly one cached WAV URL');
  const prevWavUrl = cachedWavUrls[0];

  exportFmt.value = 'opus';
  exportFmt.dispatchEvent({ type: 'change' });
  await dlBtn.onclick();
  assert.ok(revokedUrls.includes(prevWavUrl), 'WAV fallback must revoke prior cached WAV URL via setExportUrl');
  assert.equal(liveUrls.size, 1, 'only the new WAV URL should remain live');
  assert.match(msgEl.textContent, /saved WAV instead/i);

  // Scenario D: Mid-buffer cancel with >0 chunks -> Save partial <FMT>, valid partial download, then clean full take
  pb2.playing = false;
  studioEnv.playback = null;
  const pb3 = makeMockPb({ totalChunks: 4 });
  nextPb = pb3;
  exportFmt.value = 'wav';
  exportFmt.dispatchEvent({ type: 'change' });
  await goBtn.onclick();
  pb3.bufferedChunks = 2;
  pb3.emit('chunk', { index: 1, total: 4, norm: '', bufferingComplete: false });
  assert.equal(dlLbl.textContent, 'Buffering 2/4…');
  assert.equal(dlBtn.classList.contains('is-buffering'), true);

  // User edits text mid-buffer -> triggers cancelBackgroundSynth()
  textEl.dispatchEvent({ type: 'input' });
  assert.equal(pb3.synthesizing, false);
  assert.equal(dlBtn.classList.contains('is-buffering'), false, 'cancel must immediately clear .is-buffering');
  assert.equal(dlBtn.disabled, false, 'cancel with buffered chunks must enable partial export');
  assert.equal(dlLbl.textContent, 'Save partial WAV');
  assert.match(dlBtn.title, /partial/i);

  const dlCountBeforePartial = downloads.length;
  await dlBtn.onclick();
  assert.equal(downloads.length, dlCountBeforePartial + 1, 'partial export must trigger download');

  // Scenario E: Mid-buffer cancel with 0 chunks -> disabled Export unavailable without .is-buffering
  pb3.playing = false;
  studioEnv.playback = null;
  const pb4 = makeMockPb({ totalChunks: 3 });
  nextPb = pb4;
  await goBtn.onclick();
  assert.equal(dlLbl.textContent, 'Buffering 0/3…');
  clearTextEl.dispatchEvent({ type: 'click' });
  assert.equal(dlBtn.classList.contains('is-buffering'), false, 'cancel with 0 chunks must clear .is-buffering');
  assert.equal(dlBtn.disabled, true, 'cancel with 0 chunks must disable #dl');
  assert.equal(dlLbl.textContent, 'Export unavailable');

  // Subsequent full take after partial/cancelled takes works cleanly
  pb4.playing = false;
  studioEnv.playback = null;
  const pb5 = makeMockPb({ totalChunks: 1 });
  nextPb = pb5;
  await goBtn.onclick();
  pb5.bufferedChunks = 1;
  pb5.bufferingComplete = true;
  pb5.synthesizing = false;
  pb5.emit('chunk', { index: 0, total: 1, norm: '', bufferingComplete: true });
  assert.equal(dlBtn.disabled, false);
  assert.equal(dlLbl.textContent, 'Save WAV');

  console.log('PASS: Studio export button markup, CSS cursor rules, generation-guarded state machine, URL revocation, and partial-cancel transitions');
}

// 4. PCM16 peak normalization (-1 dBFS), worker bitrate/normalize forwarding, and SDK WAV normalization
{
  const capturedMp3Calls = [];
  const encPosted = [];
  const encEnv = vm.createContext({
    console, Uint8Array, Int16Array, Float32Array, Uint32Array, DataView, ArrayBuffer, TextEncoder, Math, Number, String, Error, isFinite,
    postMessage(msg) { encPosted.push(msg); },
    importScripts() {
      encEnv.lamejs = {
        Mp3Encoder: class {
          constructor(ch, sr, kbps) {
            this.ch = ch; this.sr = sr; this.kbps = kbps;
            this.maxSample = 0;
            capturedMp3Calls.push(this);
          }
          encodeBuffer(samples) {
            for (let i = 0; i < samples.length; i++) {
              const a = Math.abs(samples[i]);
              if (a > this.maxSample) this.maxSample = a;
            }
            return new Uint8Array([0xff, 0xfb, 0x90, 0x00]);
          }
          flush() { return new Uint8Array([0xff, 0xfb, 0x90, 0x00]); }
        }
      };
    }
  });
  encEnv.self = encEnv;
  vm.runInContext(source('audio-encoder-worker.js'), encEnv, { filename: 'audio-encoder-worker.js' });

  const { normalizePcm16 } = encEnv.SakhiyaAudioEncoder;
  assert.equal(typeof normalizePcm16, 'function', 'audio-encoder-worker.js must expose normalizePcm16');

  const expectedPeak = Math.round(32767 * Math.pow(10, -1 / 20)); // ~29204 (-1 dBFS)

  // Quiet signal scales up to -1 dBFS without mutating input
  const quiet = Int16Array.of(0, 3276, -1638, 819);
  const quietSnap = Array.from(quiet);
  const normQuiet = normalizePcm16(quiet);
  assert.deepEqual(Array.from(quiet), quietSnap, 'normalizePcm16 must not mutate input buffer');
  assert.ok(Math.abs(Math.max(...Array.from(normQuiet, Math.abs)) - expectedPeak) <= 1, 'Quiet buffer must peak at -1 dBFS');
  assert.equal(Math.sign(normQuiet[2]), -1, 'Normalization must preserve sample polarity');

  // Loud signal (0 dBFS) scales down to -1 dBFS
  const loud = Int16Array.of(32767, -32768, 16384);
  const normLoud = normalizePcm16(loud);
  assert.ok(Math.abs(Math.max(...Array.from(normLoud, Math.abs)) - expectedPeak) <= 1, 'Full-scale buffer must scale down to -1 dBFS');

  // Silent and near-zero buffers skip gain scaling (no divide-by-zero or noise amplification)
  const silence = new Int16Array(64);
  assert.deepEqual(Array.from(normalizePcm16(silence)), Array.from(silence), 'Silence must remain silent');
  const noiseFloor = Int16Array.of(0, 5, -10, 12, -3);
  assert.deepEqual(Array.from(normalizePcm16(noiseFloor)), Array.from(noiseFloor), 'Near-zero buffer must not amplify noise floor');
  assert.equal(normalizePcm16(new Int16Array(0)).length, 0, 'Empty buffer must return empty Int16Array');

  // Worker forwards bitrate & normalize to encodeMp3
  const quietPcm = new Int16Array(1200);
  quietPcm[100] = 3000;
  await encEnv.onmessage({ data: { id: 1, type: 'encode', format: 'mp3', pcm16: quietPcm, sampleRate: 24000, bitrate: 256000, normalize: false } });
  await encEnv.onmessage({ data: { id: 2, type: 'encode', format: 'mp3', pcm16: quietPcm, sampleRate: 24000, bitrate: 192000, normalize: true } });
  assert.equal(capturedMp3Calls.length, 2);
  assert.equal(capturedMp3Calls[0].kbps, 256);
  assert.equal(capturedMp3Calls[0].maxSample, 3000, 'Unnormalized MP3 must preserve original peak');
  assert.equal(capturedMp3Calls[1].kbps, 192);
  assert.ok(Math.abs(capturedMp3Calls[1].maxSample - expectedPeak) <= 1, 'Normalized MP3 must peak at -1 dBFS');

  // SDK Sakhiya.encodeAudio WAV normalization and WAV fallback normalization
  const sdkEnv = vm.createContext({
    URL, Blob, Int16Array, Float32Array, Uint8Array, ArrayBuffer, DataView, performance, console, document: {}, location: new URL('https://example.org/'), setTimeout: queueMicrotask
  });
  sdkEnv.window = sdkEnv;
  vm.runInContext(source('sakhiya.js'), sdkEnv, { filename: 'sakhiya.js' });

  const readWavPeak = async blob => {
    const buf = await blob.arrayBuffer();
    const dv = new DataView(buf);
    let peak = 0;
    for (let off = 44; off < dv.byteLength; off += 2) {
      const a = Math.abs(dv.getInt16(off, true));
      if (a > peak) peak = a;
    }
    return peak;
  };
  const rawWav = await sdkEnv.Sakhiya.encodeAudio(quietPcm, 24000, 'wav', { normalize: false });
  const normWav = await sdkEnv.Sakhiya.encodeAudio(quietPcm, 24000, 'wav', { normalize: true });
  const fallbackNormWav = await sdkEnv.Sakhiya.encodeAudio(quietPcm, 24000, 'opus', { normalize: true });
  assert.equal(await readWavPeak(rawWav.blob), 3000);
  assert.ok(Math.abs((await readWavPeak(normWav.blob)) - expectedPeak) <= 1, 'Normalized WAV must peak at -1 dBFS');
  assert.equal(fallbackNormWav.fallback, true);
  assert.ok(Math.abs((await readWavPeak(fallbackNormWav.blob)) - expectedPeak) <= 1, 'Normalized WAV fallback must peak at -1 dBFS');

  console.log('PASS: PCM16 peak normalization (-1 dBFS), silence safety, worker bitrate/normalize forwarding, and SDK WAV normalization');
}

// 5. Studio bitrate & normalization controls, composite cache isolation, and localStorage persistence
{
  const makeStudioHarness = ({ initialStorage = {}, throwStorage = false } = {}) => {
    const storageMap = new Map(Object.entries(initialStorage));
    const mockStorage = {
      getItem(k) {
        if (throwStorage) throw new Error('Storage blocked');
        return storageMap.has(k) ? storageMap.get(k) : null;
      },
      setItem(k, v) {
        if (throwStorage) throw new Error('Storage blocked');
        storageMap.set(k, String(v));
      }
    };
    const makeClassList = () => {
      const set = new Set();
      return {
        add(...xs) { for (const x of xs) set.add(x); },
        remove(...xs) { for (const x of xs) set.delete(x); },
        toggle(x, f) { const on = f === undefined ? !set.has(x) : Boolean(f); if (on) set.add(x); else set.delete(x); return on; },
        contains(x) { return set.has(x); }
      };
    };
    const makeEl = (tag = 'div', id = '') => {
      const attrs = new Map();
      const listeners = new Map();
      const node = {
        tagName: tag.toUpperCase(),
        id,
        hidden: false,
        disabled: false,
        checked: false,
        value: '',
        textContent: '',
        title: '',
        className: '',
        dataset: {},
        classList: makeClassList(),
        children: [],
        get options() { return node.children; },
        set innerHTML(v) { if (v === '') node.children = []; },
        get innerHTML() { return ''; },
        setAttribute(k, v) { attrs.set(k, String(v)); },
        getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
        removeAttribute(k) { attrs.delete(k); },
        addEventListener(type, fn) {
          if (!listeners.has(type)) listeners.set(type, []);
          listeners.get(type).push(fn);
        },
        dispatchEvent(ev) {
          const type = typeof ev === 'string' ? ev : ev.type;
          for (const fn of listeners.get(type) || []) fn(ev);
          if (type === 'change' && typeof node.onchange === 'function') node.onchange(ev);
          if (type === 'click' && typeof node.onclick === 'function') node.onclick(ev);
        },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        closest() { return null; },
        append(...xs) { node.children.push(...xs); },
        appendChild(x) { node.children.push(x); return x; },
        remove() {},
        click() {}
      };
      return node;
    };

    const els = new Map();
    const reg = (sel, tag = 'div', id = '') => { const n = makeEl(tag, id); els.set(sel, n); return n; };
    const goBtn = reg('#go', 'button', 'go');
    reg('#go .ms', 'span');
    const dlBtn = reg('#dl', 'button', 'dl');
    const dlLbl = reg('#dlLbl', 'span', 'dlLbl');
    const exportSplit = reg('#exportSplit', 'div', 'exportSplit');
    exportSplit.hidden = true;
    const exportFmt = reg('#exportFmt', 'select', 'exportFmt');
    exportFmt.value = 'wav';
    const exportBitrateWrap = reg('#exportBitrateWrap', 'label', 'exportBitrateWrap');
    exportBitrateWrap.hidden = true;
    const exportBitrate = reg('#exportBitrate', 'select', 'exportBitrate');
    const exportNormalizeWrap = reg('#exportNormalizeWrap', 'label', 'exportNormalizeWrap');
    exportNormalizeWrap.hidden = true;
    const exportNormalize = reg('#exportNormalize', 'input', 'exportNormalize');
    const historyToolbar = reg('#historyToolbar', 'div', 'historyToolbar');
    const historyExportFmt = reg('#historyExportFmt', 'select', 'historyExportFmt');
    historyExportFmt.value = 'wav';
    const historyExportBitrateWrap = reg('#historyExportBitrateWrap', 'label', 'historyExportBitrateWrap');
    historyExportBitrateWrap.hidden = true;
    const historyExportBitrate = reg('#historyExportBitrate', 'select', 'historyExportBitrate');
    const historyExportNormalizeWrap = reg('#historyExportNormalizeWrap', 'label', 'historyExportNormalizeWrap');
    const historyExportNormalize = reg('#historyExportNormalize', 'input', 'historyExportNormalize');
    const textEl = reg('#text', 'textarea', 'text');
    textEl.value = 'नमस्ते।';
    reg('#msg', 'p', 'msg');
    reg('#tiers', 'div', 'tiers');
    reg('#player', 'div', 'player');
    const toggleBtn = reg('#playerToggle', 'button', 'playerToggle');
    toggleBtn.querySelector = () => makeEl('span');
    reg('#playerReplay', 'button', 'playerReplay');
    reg('#playerWave', 'm3-wave', 'playerWave');
    reg('#playerScrub', 'input', 'playerScrub');
    reg('#playerTime', 'span', 'playerTime');
    reg('#playerMeta', 'p', 'playerMeta');

    const downloads = [];
    const liveUrls = new Set();
    const revokedUrls = [];
    let urlSeq = 0;
    const MockURL = {
      createObjectURL() { const u = `blob:prefs/${++urlSeq}`; liveUrls.add(u); return u; },
      revokeObjectURL(u) { revokedUrls.push(u); liveUrls.delete(u); }
    };

    const exportCalls = [];
    let wavBlobCalls = 0;
    let nextPb = null;
    const makePb = () => {
      const handlers = new Map();
      const pb = {
        playing: false, paused: false, currentTime: 0, duration: 1, bufferedDuration: 1, estimatedDuration: 1,
        bufferedChunks: 1, totalChunks: 1, bufferingComplete: true, synthesizing: false, currentChunkIndex: 0,
        on(name, fn) { if (!handlers.has(name)) handlers.set(name, []); handlers.get(name).push(fn); return pb; },
        emit(name, payload) { for (const fn of handlers.get(name) || []) fn(payload); },
        stop() {}, cancel() {}, pause() {}, resume() {}, seek() {}, replay() {},
        wavBlob() { wavBlobCalls++; return new Blob(['raw-wav'], { type: 'audio/wav' }); },
        exportAudio(fmt, opts) {
          exportCalls.push({ fmt, opts: Object.assign({}, opts) });
          return Promise.resolve({
            blob: new Blob([`${fmt}-${opts?.bitrate || 0}-${opts?.normalize ? 1 : 0}`]),
            format: fmt,
            ext: fmt,
            fallback: false
          });
        }
      };
      return pb;
    };

    const studioEnv = vm.createContext({
      console, Map, Set, Date, Math, Number, String, Array, Boolean, JSON, Promise, Blob,
      URL: MockURL,
      localStorage: mockStorage,
      Event: class { constructor(type) { this.type = type; } },
      requestAnimationFrame: () => 1,
      cancelAnimationFrame: () => {},
      document: {
        createElement(tag) {
          const n = makeEl(tag);
          n.click = () => downloads.push({ href: n.href, download: n.download });
          return n;
        },
        body: { appendChild() {} }
      },
      window: null,
      $: sel => els.get(sel) || null,
      el: (tag, cls, txt) => { const n = makeEl(tag); n.className = cls || ''; n.textContent = txt || ''; return n; },
      TIERS: [{ id: 'sakhiya-laya', label: 'Sakhiya Laya', lang: 'ne', int8_bytes: 1000 }],
      st: { tier: 'sakhiya-laya' },
      playback: null,
      renderTiers: () => {},
      tier: () => studioEnv.TIERS[0],
      sliderValues: () => ({ speed: 1 }),
      setBusy: () => {},
      stopPlayback: () => {},
      speak: async () => { studioEnv.playback = nextPb; },
      Sakhiya: {
        models: { 'sakhiya-laya': { label: 'Sakhiya Laya', bytes: 1000 } },
        supportedExportFormats: () => ({ wav: true, mp3: true, opus: true })
      },
      SakhiyaHistory: null,
      fmtBytes: b => `${b} B`,
      makeWavFilename: (m, ts) => `sakhiya-${m}-${ts}.wav`
    });
    studioEnv.window = studioEnv;
    studioEnv.addEventListener = () => {};
    vm.runInContext(source('studio.js'), studioEnv, { filename: 'studio.js' });

    return {
      storageMap, goBtn, dlBtn, exportFmt, exportBitrate, exportBitrateWrap, exportNormalize, exportNormalizeWrap,
      historyExportFmt, historyExportBitrate, historyExportBitrateWrap, historyExportNormalize, historyExportNormalizeWrap,
      downloads, liveUrls, revokedUrls, exportCalls,
      getWavBlobCalls: () => wavBlobCalls,
      startTake: async () => { nextPb = makePb(); await goBtn.onclick(); return nextPb; }
    };
  };

  // Visibility, codec tier switching, option forwarding, composite cache isolation, and localStorage persistence
  const h = makeStudioHarness();
  await h.startTake();
  assert.equal(h.exportBitrateWrap.hidden, true, 'Bitrate selector must be hidden for WAV');
  assert.equal(h.exportNormalizeWrap.hidden, false, 'Normalize toggle must be visible for WAV');

  // Switch to MP3 -> shows MP3 tiers (64, 128, 192, 256) with default 128000, synced to History
  h.exportFmt.value = 'mp3';
  h.exportFmt.dispatchEvent({ type: 'change' });
  assert.equal(h.exportBitrateWrap.hidden, false);
  assert.equal(h.historyExportBitrateWrap.hidden, false);
  assert.deepEqual(h.exportBitrate.options.map(o => o.value), ['64000', '128000', '192000', '256000']);
  assert.equal(h.exportBitrate.value, '128000');
  assert.equal(h.historyExportBitrate.value, '128000');

  // Download MP3 @ 128k unnormalized, then change bitrate to 256k, then enable normalize -> 3 distinct encodes
  await h.dlBtn.onclick();
  assert.equal(h.exportCalls.length, 1);
  assert.deepEqual(h.exportCalls[0], { fmt: 'mp3', opts: { bitrate: 128000, normalize: false } });

  h.exportBitrate.value = '256000';
  h.exportBitrate.dispatchEvent({ type: 'change' });
  assert.equal(h.historyExportBitrate.value, '256000', 'Bitrate change must sync to History');
  await h.dlBtn.onclick();
  assert.equal(h.exportCalls.length, 2);
  assert.deepEqual(h.exportCalls[1], { fmt: 'mp3', opts: { bitrate: 256000, normalize: false } });

  h.exportNormalize.checked = true;
  h.exportNormalize.dispatchEvent({ type: 'change' });
  assert.equal(h.historyExportNormalize.checked, true, 'Normalize change must sync to History');
  await h.dlBtn.onclick();
  assert.equal(h.exportCalls.length, 3);
  assert.deepEqual(h.exportCalls[2], { fmt: 'mp3', opts: { bitrate: 256000, normalize: true } });

  // Re-clicking with same settings hits composite cache (no extra exportAudio call)
  await h.dlBtn.onclick();
  assert.equal(h.exportCalls.length, 3, 'Repeat export with identical settings must reuse cached blob URL');

  // Switch to Opus -> shows Opus tiers (32, 64, 96, 128) with default 64000
  h.exportFmt.value = 'opus';
  h.exportFmt.dispatchEvent({ type: 'change' });
  assert.deepEqual(h.exportBitrate.options.map(o => o.value), ['32000', '64000', '96000', '128000']);
  assert.equal(h.exportBitrate.value, '64000');

  // Normalized WAV bypasses raw wavBlob() and calls pb.exportAudio('wav', { normalize: true })
  h.exportFmt.value = 'wav';
  h.exportFmt.dispatchEvent({ type: 'change' });
  assert.equal(h.exportBitrateWrap.hidden, true);
  assert.equal(h.exportNormalizeWrap.hidden, false);
  const wavCallsBefore = h.getWavBlobCalls();
  await h.dlBtn.onclick();
  assert.equal(h.getWavBlobCalls(), wavCallsBefore, 'Normalized WAV must not use raw wavBlob() shortcut');
  assert.deepEqual(h.exportCalls[3], { fmt: 'wav', opts: { normalize: true } });

  // Caption formats hide both bitrate and normalize controls
  for (const cap of ['srt', 'vtt', 'json']) {
    h.exportFmt.value = cap;
    h.exportFmt.dispatchEvent({ type: 'change' });
    assert.equal(h.exportBitrateWrap.hidden, true, `Bitrate must be hidden for ${cap}`);
    assert.equal(h.exportNormalizeWrap.hidden, true, `Normalize must be hidden for ${cap}`);
  }

  // Starting a new take revokes all previously cached composite export URLs
  const liveBeforeNewTake = h.liveUrls.size;
  assert.ok(liveBeforeNewTake >= 4, 'Expected at least 4 distinct cached composite export URLs');
  await h.startTake();
  assert.ok(h.revokedUrls.length >= liveBeforeNewTake, 'Starting a new take must revoke all stale composite URLs');

  // Persistence restore + clamping invalid saved bitrates + private browsing / corrupt JSON resilience
  const savedRaw = h.storageMap.get('sakhiya-export-prefs-v1');
  assert.ok(savedRaw, 'Export preferences must persist to localStorage under sakhiya-export-prefs-v1');
  const hRestored = makeStudioHarness({
    initialStorage: {
      'sakhiya-export-prefs-v1': JSON.stringify({
        format: 'mp3',
        audioFormat: 'mp3',
        bitrates: { mp3: 999999, opus: 1000 },
        normalize: true
      })
    }
  });
  await hRestored.startTake();
  assert.equal(hRestored.exportFmt.value, 'mp3');
  assert.equal(hRestored.exportBitrate.value, '256000', 'Out-of-range MP3 bitrate must clamp to 256000');
  assert.equal(hRestored.exportNormalize.checked, true);
  hRestored.exportFmt.value = 'opus';
  hRestored.exportFmt.dispatchEvent({ type: 'change' });
  assert.equal(hRestored.exportBitrate.value, '32000', 'Out-of-range Opus bitrate must clamp to 32000');

  // Corrupt JSON and throwing localStorage must fall back safely without throwing
  const hCorrupt = makeStudioHarness({ initialStorage: { 'sakhiya-export-prefs-v1': '{not-json' } });
  await hCorrupt.startTake();
  assert.equal(hCorrupt.exportNormalize.checked, false);
  const hPrivate = makeStudioHarness({ throwStorage: true });
  await hPrivate.startTake();
  hPrivate.exportFmt.value = 'mp3';
  hPrivate.exportFmt.dispatchEvent({ type: 'change' });
  assert.equal(hPrivate.exportBitrate.value, '128000');

  console.log('PASS: Studio bitrate & normalization UI, composite cache isolation, URL revocation, and localStorage persistence');
}
