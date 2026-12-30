// Regression tests for Playback chunk timings, SRT/VTT/JSON caption export,
// ESM/TypeScript parity, and Sakhiya Studio synced transcript strip.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const rootFile = rel => readFileSync(new URL('../' + rel, import.meta.url), 'utf8');

// 1. SDK runtime: Playback.segments, enriched chunk events, <break> alignment, and formatCaptions / exportCaptions
{
  class MockAudioContext {
    currentTime = 0;
    createBuffer(_, length, rate) {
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
      return {
        buffer: null,
        connect() {},
        start() {},
        stop() {},
        disconnect() {}
      };
    }
    async close() {}
  }

  let speakIdx = 0;
  const speakLengths = [12000, 18000, 24000]; // 0.5s, 0.75s, 1.0s at 24 kHz

  class MockWorker {
    postMessage(msg) {
      if (msg.type === 'cancel') return;
      if (msg.type === 'init') {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
        return;
      }
      if (msg.type === 'speak') {
        const len = speakLengths[speakIdx++] || 12000;
        const wav = new Float32Array(len).fill(0.2);
        queueMicrotask(() => this.onmessage({
          data: { id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text, ms: 10 }
        }));
      }
    }
    terminate() {}
  }

  const env = vm.createContext({
    Worker: MockWorker,
    URL,
    Blob,
    AudioContext: MockAudioContext,
    performance,
    console,
    document: {},
    location: new URL('https://example.org/'),
    setTimeout: queueMicrotask
  });
  env.window = env;
  vm.runInContext(rootFile('docs/sakhiya.js'), env, { filename: 'docs/sakhiya.js' });

  const voice = await env.Sakhiya.load();
  // Leading break-only chunk (0.5s), sentence 1 + 1.5s break, sentence 2 + default pause, sentence 3
  const script = '<break time="500ms" /> नमस्ते संसार। <break time="1.5s" /> आज मौसम राम्रो छ। धन्यवाद।';
  const pb = voice.play(script);
  const chunkEvents = [];
  pb.on('chunk', evt => chunkEvents.push(evt));

  for (let k = 0; k < 20 && !pb.bufferingComplete; k++) await flush();
  assert.equal(pb.bufferingComplete, true, 'All chunks should finish buffering');

  const segs = pb.segments;
  assert.ok(segs.length >= 3, `Expected at least 3 segments including leading break, got ${segs.length}`);

  // First segment is the leading break-only chunk: text="", speechDuration=0, pause=0.5
  assert.equal(segs[0].text, '');
  assert.equal(segs[0].startTime, 0);
  assert.equal(segs[0].speechDuration, 0);
  assert.equal(segs[0].endTime, 0);
  assert.ok(Math.abs(segs[0].pause - 0.5) < 1e-3, `Leading break pause should be 0.5s, got ${segs[0].pause}`);
  assert.ok(Math.abs(segs[0].duration - 0.5) < 1e-3);

  // Verify every segment's timing invariants and cumulative continuity
  let expectedStart = 0;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    assert.ok(Math.abs(s.startTime - expectedStart) < 1e-6, `Segment ${i} startTime drift`);
    assert.ok(Math.abs(s.endTime - (s.startTime + s.speechDuration)) < 1e-6, `Segment ${i} endTime must equal startTime + speechDuration`);
    assert.ok(Math.abs(s.duration - (s.speechDuration + s.pause)) < 1e-6, `Segment ${i} duration must equal speechDuration + pause`);
    expectedStart += s.duration;
  }
  assert.ok(Math.abs(expectedStart - pb.bufferedDuration) < 1e-6, 'Sum of segment durations must match pb.bufferedDuration');

  // Verify explicit 1.5s break on the first spoken sentence
  const firstSpoken = segs[1];
  assert.ok(firstSpoken.text.includes('नमस्ते संसार'), 'Second segment should be first spoken sentence');
  assert.ok(Math.abs(firstSpoken.startTime - 0.5) < 1e-3, 'First spoken sentence must start after 0.5s leading break');
  assert.ok(Math.abs(firstSpoken.pause - 1.5) < 1e-3, 'First spoken sentence must preserve 1.5s break pause');
  assert.ok(firstSpoken.endTime < firstSpoken.startTime + firstSpoken.duration, 'endTime must not linger across the 1.5s silence gap');

  // Defensive copy semantics on pb.segments
  segs[1].text = 'MUTATED';
  segs.pop();
  assert.ok(pb.segments[1].text.includes('नमस्ते संसार'), 'pb.segments must return defensive copies');
  assert.equal(pb.segments.length, segs.length + 1, 'Mutating returned array must not affect pb.segments');

  // Enriched chunk event payload preserves backward-compatible duration & bufferedDuration
  assert.equal(chunkEvents.length, pb.segments.length);
  for (let i = 0; i < chunkEvents.length; i++) {
    const ev = chunkEvents[i];
    const seg = pb.segments[i];
    assert.equal(ev.startTime, seg.startTime);
    assert.equal(ev.endTime, seg.endTime);
    assert.equal(ev.chunkDuration, seg.duration);
    assert.equal(ev.speechDuration, seg.speechDuration);
    assert.equal(ev.pause, seg.pause);
    assert.equal(ev.duration, ev.bufferedDuration, 'Existing chunk event duration must remain cumulative bufferedDuration');
    assert.ok(Math.abs(ev.bufferedDuration - (seg.startTime + seg.duration)) < 1e-6);
  }

  // Export SRT
  const srtRes = pb.exportCaptions('srt');
  assert.equal(srtRes.format, 'srt');
  assert.equal(srtRes.ext, 'srt');
  assert.equal(srtRes.mimeType, 'application/x-subrip;charset=utf-8');
  assert.equal(await srtRes.blob.text(), srtRes.text);
  const srtBlocks = srtRes.text.trim().split('\n\n');
  const spokenSegs = pb.segments.filter(s => s.text.trim().length > 0);
  assert.equal(srtBlocks.length, spokenSegs.length, 'SRT must skip empty break-only chunks');
  assert.ok(srtBlocks[0].startsWith('1\n00:00:00,500 --> '), `SRT cue 1 must start at 00:00:00,500, got:\n${srtBlocks[0]}`);
  assert.ok(srtBlocks[1].startsWith('2\n'), 'SRT cues must be 1-based numbered');

  // Export VTT
  const vttRes = pb.exportCaptions('vtt');
  assert.equal(vttRes.format, 'vtt');
  assert.equal(vttRes.ext, 'vtt');
  assert.equal(vttRes.mimeType, 'text/vtt;charset=utf-8');
  assert.equal(await vttRes.blob.text(), vttRes.text);
  assert.ok(vttRes.text.startsWith('WEBVTT\n\n'), 'VTT must start with WEBVTT header');
  assert.ok(vttRes.text.includes('00:00:00.500 --> '), 'VTT must use dot millisecond separator and preserve leading break offset');

  // Export JSON
  const jsonRes = pb.exportCaptions('json');
  assert.equal(jsonRes.format, 'json');
  assert.equal(jsonRes.ext, 'json');
  assert.equal(jsonRes.mimeType, 'application/json;charset=utf-8');
  assert.equal(await jsonRes.blob.text(), jsonRes.text);
  const parsed = JSON.parse(jsonRes.text);
  assert.equal(parsed.version, 1);
  assert.ok(Math.abs(parsed.duration - pb.bufferedDuration) < 1e-6, 'JSON duration must match audio timeline');
  assert.equal(parsed.segments.length, pb.segments.length);

  // Pure helper edge cases: hour-scale rounding (no 1000ms overflow), empty input, unsupported format
  const edgeSrt = env.Sakhiya.formatCaptions([
    { index: 0, text: 'Hour boundary\n\nline two', startTime: 3661.9999, endTime: 3663.0004, duration: 1.5, speechDuration: 1.0, pause: 0.5 }
  ], 'srt');
  assert.ok(edgeSrt.includes('01:01:02,000 --> 01:01:03,000'), `Unexpected rounded SRT timestamp:\n${edgeSrt}`);
  assert.ok(edgeSrt.includes('Hour boundary\nline two'), 'Blank lines inside a cue must be collapsed');
  assert.equal(env.Sakhiya.formatCaptions([], 'srt'), '');
  assert.equal(env.Sakhiya.formatCaptions([], 'vtt'), 'WEBVTT\n');
  assert.deepEqual(JSON.parse(env.Sakhiya.formatCaptions([], 'json')), { version: 1, duration: 0, segments: [] });
  assert.throws(() => env.Sakhiya.formatCaptions([], 'ass'), /Unsupported caption format/);
  assert.throws(() => pb.exportCaptions('ass'), /Unsupported caption format/);

  pb.stop();
  await pb.done;
  voice.dispose();
  console.log('PASS: Playback.segments, enriched chunk timings, <break> offsets, and SRT/VTT/JSON formatting');
}

// 2. ESM index.mjs and TypeScript index.d.ts parity
{
  const esm = await import('../index.mjs');
  assert.equal(typeof esm.formatCaptions, 'function', 'index.mjs must export formatCaptions');
  assert.equal(esm.Sakhiya.formatCaptions, esm.formatCaptions);
  const vtt = esm.formatCaptions([{ index: 0, text: 'Hello', startTime: 0, endTime: 1.25, duration: 1.5, speechDuration: 1.25, pause: 0.25 }], 'vtt');
  assert.ok(vtt.startsWith('WEBVTT\n\n00:00:00.000 --> 00:00:01.250\nHello'));

  const dts = rootFile('index.d.ts');
  for (const sym of ['PlaybackSegment', 'CaptionExportFormat', 'CaptionExportResult', 'exportCaptions', 'formatCaptions', 'readonly segments:']) {
    assert.ok(dts.includes(sym), `index.d.ts must declare ${sym}`);
  }
  console.log('PASS: index.mjs and index.d.ts caption API parity');
}

// 3. Studio HTML/CSS/JS synced transcript strip and SRT/VTT/JSON export integration
{
  const html = rootFile('docs/index.html');
  const css = rootFile('docs/styles/workspace.css');
  for (const opt of ['value="srt"', 'value="vtt"', 'value="json"']) {
    assert.ok(html.includes(opt), `docs/index.html #exportFmt must include ${opt}`);
  }
  assert.ok(html.includes('id="transcript"'), 'docs/index.html must include #transcript');
  assert.ok(html.includes('id="transcriptList"'), 'docs/index.html must include #transcriptList');
  assert.ok(css.includes('.transcript-seg'), 'docs/styles/workspace.css must style .transcript-seg');
  assert.ok(css.includes('.transcript-seg.is-active'), 'docs/styles/workspace.css must style active transcript segment');

  // Lightweight DOM harness for docs/studio.js
  class MockClassList {
    constructor() { this._set = new Set(); }
    add(...c) { c.forEach(x => this._set.add(x)); }
    remove(...c) { c.forEach(x => this._set.delete(x)); }
    toggle(c, force) {
      if (force === undefined) { if (this._set.has(c)) { this._set.delete(c); return false; } this._set.add(c); return true; }
      if (force) this._set.add(c); else this._set.delete(c);
      return !!force;
    }
    contains(c) { return this._set.has(c); }
  }

  let focusCalls = 0;
  let scrollIntoViewCalls = [];

  class MockEl {
    constructor(tag, id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.className = '';
      this.classList = new MockClassList();
      this.dataset = {};
      this.attrs = {};
      this.children = [];
      this.hidden = false;
      this.disabled = false;
      this.open = true;
      this.value = '';
      this.title = '';
      this.lang = '';
      this.type = '';
      this.href = '';
      this.download = '';
      this._textContent = '';
      this.listeners = new Map();
      this.scrollTop = 0;
      this.scrollHeight = 0;
      this.clientHeight = 0;
    }
    get textContent() { return this._textContent; }
    set textContent(v) {
      this._textContent = String(v);
      if (v === '') this.children = [];
    }
    get lastElementChild() { return this.children[this.children.length - 1] || null; }
    appendChild(child) { this.children.push(child); return child; }
    append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
    remove() {}
    setAttribute(k, v) { this.attrs[k] = String(v); }
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    dispatchEvent(evt) {
      const fn = this['on' + evt.type];
      if (typeof fn === 'function') fn(evt);
      for (const h of this.listeners.get(evt.type) || []) h(evt);
    }
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    }
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children) {
          if (sel.startsWith('.') && c.className.split(/\s+/).includes(sel.slice(1))) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    focus() { focusCalls++; }
    scrollIntoView(opts) { scrollIntoViewCalls.push({ el: this, opts }); }
  }

  const els = new Map();
  const reg = (sel, tag, id = '') => {
    const n = new MockEl(tag, id);
    els.set(sel, n);
    return n;
  };

  const goBtn = reg('#go', 'button', 'go');
  const goIcon = new MockEl('span');
  goIcon.className = 'ms';
  goBtn.appendChild(goIcon);
  els.set('#go .ms', goIcon);
  const dlBtn = reg('#dl', 'button', 'dl');
  const dlLbl = reg('#dlLbl', 'span', 'dlLbl');
  dlBtn.appendChild(dlLbl);
  const exportSplit = reg('#exportSplit', 'div', 'exportSplit');
  const exportFmt = reg('#exportFmt', 'select', 'exportFmt');
  exportFmt.value = 'wav';
  const player = reg('#player', 'div', 'player');
  const toggleBtn = reg('#playerToggle', 'button', 'playerToggle');
  toggleBtn.appendChild(Object.assign(new MockEl('span'), { className: 'ms' }));
  reg('#playerReplay', 'button', 'playerReplay');
  reg('#playerWave', 'm3-wave', 'playerWave');
  reg('#playerScrub', 'input', 'playerScrub');
  reg('#playerTime', 'span', 'playerTime');
  reg('#playerMeta', 'p', 'playerMeta');
  const transcriptEl = reg('#transcript', 'details', 'transcript');
  transcriptEl.hidden = true;
  const transcriptCount = reg('#transcriptCount', 'span', 'transcriptCount');
  const transcriptList = reg('#transcriptList', 'div', 'transcriptList');
  const textEl = reg('#text', 'textarea', 'text');
  textEl.value = 'नमस्ते। Welcome to Sakhiya.';
  reg('#msg', 'p', 'msg');

  const downloads = [];
  const urlBlobs = new Map();
  const revokedUrls = [];
  let urlSeq = 0;

  const MockURL = {
    createObjectURL(blob) {
      const u = `blob:mock/${++urlSeq}`;
      urlBlobs.set(u, blob);
      return u;
    },
    revokeObjectURL(u) {
      revokedUrls.push(u);
      urlBlobs.delete(u);
    }
  };

  // Load real formatCaptions from docs/sakhiya.js
  const sdkEnv = vm.createContext({ URL, Blob, console, location: new URL('https://example.org/') });
  sdkEnv.window = sdkEnv;
  vm.runInContext(rootFile('docs/sakhiya.js'), sdkEnv, { filename: 'docs/sakhiya.js' });

  const seeks = [];
  const makeMockPb = (segs, { totalChunks = segs.length } = {}) => {
    const handlers = new Map();
    const pb = {
      playing: true,
      paused: false,
      currentTime: 0,
      duration: 0,
      bufferedDuration: 0,
      estimatedDuration: 5,
      bufferedChunks: 0,
      totalChunks,
      bufferingComplete: false,
      synthesizing: true,
      currentChunkIndex: 0,
      _segs: [],
      get segments() { return pb._segs.map(s => ({ ...s })); },
      on(name, fn) {
        if (!handlers.has(name)) handlers.set(name, []);
        handlers.get(name).push(fn);
        return pb;
      },
      emit(name, payload) {
        for (const fn of handlers.get(name) || []) fn(payload);
      },
      stop() { pb.playing = false; pb.emit('state', { state: 'stopped', bufferingComplete: pb.bufferingComplete }); },
      cancel() { pb.playing = false; pb.synthesizing = false; pb.emit('state', { state: 'stopped', bufferingComplete: pb.bufferingComplete }); },
      pause() { pb.playing = false; pb.paused = true; },
      resume() { pb.playing = true; pb.paused = false; },
      seek(sec) {
        seeks.push(sec);
        pb.currentTime = sec;
        const found = pb._segs.find(s => sec >= s.startTime && sec < s.startTime + s.duration);
        if (found) pb.currentChunkIndex = found.index;
      },
      replay() {},
      wavBlob() { return new Blob(['wav-data'], { type: 'audio/wav' }); },
      exportCaptions(fmt) {
        const text = sdkEnv.Sakhiya.formatCaptions(pb.segments, fmt);
        const mime = fmt === 'srt' ? 'application/x-subrip;charset=utf-8' : fmt === 'json' ? 'application/json;charset=utf-8' : 'text/vtt;charset=utf-8';
        return { blob: new Blob([text], { type: mime }), text, format: fmt, mimeType: mime, ext: fmt };
      }
    };
    return pb;
  };

  let nextPb = null;
  const studioEnv = vm.createContext({
    console, Map, Set, Date, Math, Number, String, Array, Promise, Blob,
    URL: MockURL,
    Event: class { constructor(type) { this.type = type; } },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    document: {
      createElement(tag) {
        const a = new MockEl(tag);
        a.click = () => downloads.push({ href: a.href, download: a.download, blob: urlBlobs.get(a.href) });
        return a;
      },
      body: { appendChild() {} },
      addEventListener() {}
    },
    window: null,
    $: sel => els.get(sel) || null,
    el: (tag, cls, txt) => { const n = new MockEl(tag); n.className = cls || ''; if (txt !== undefined) n.textContent = txt; return n; },
    TIERS: [{ id: 'sakhiya-laya-bi', label: 'Sakhiya Laya Bilingual', lang: 'ne-en', int8_bytes: 1000 }],
    st: { tier: 'sakhiya-laya-bi' },
    playback: null,
    renderTiers: () => {},
    tier: () => studioEnv.TIERS[0],
    htmlLangFor: (lang, text) => /[\u0900-\u097F]/.test(String(text || '')) ? 'ne' : 'en',
    sliderValues: () => ({ speed: 1 }),
    setBusy: () => {},
    stopPlayback: () => { if (studioEnv.playback) { studioEnv.playback.stop(); studioEnv.playback = null; } },
    speak: async () => { studioEnv.playback = nextPb; },
    Sakhiya: {
      models: { 'sakhiya-laya-bi': { label: 'Sakhiya Laya Bilingual', bytes: 1000 } },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: true }),
      formatCaptions: sdkEnv.Sakhiya.formatCaptions
    },
    SakhiyaHistory: null,
    fmtBytes: b => `${b} B`,
    makeWavFilename: (m, ts) => `sakhiya-${m}-${ts}.wav`
  });
  studioEnv.window = studioEnv;
  studioEnv.addEventListener = () => {};
  vm.runInContext(rootFile('docs/studio.js'), studioEnv, { filename: 'docs/studio.js' });

  const allSegs = [
    { index: 0, text: '', norm: '', startTime: 0, endTime: 0, duration: 0.5, speechDuration: 0, pause: 0.5 },
    { index: 1, text: 'नमस्ते।', norm: 'नमस्ते।', startTime: 0.5, endTime: 1.5, duration: 1.8, speechDuration: 1.0, pause: 0.8 },
    { index: 2, text: 'Welcome to Sakhiya.', norm: 'Welcome to Sakhiya.', startTime: 2.3, endTime: 4.1, duration: 4.5 - 2.3, speechDuration: 1.8, pause: 0.4 }
  ];
  const pb1 = makeMockPb(allSegs, { totalChunks: 3 });
  nextPb = pb1;
  await goBtn.onclick();

  // Emit all chunks
  pb1._segs = allSegs;
  pb1.bufferedChunks = 3;
  pb1.bufferedDuration = 4.5;
  pb1.duration = 4.5;
  pb1.bufferingComplete = true;
  pb1.synthesizing = false;
  pb1.currentChunkIndex = 1;
  pb1.emit('chunk', { index: 2, total: 3, norm: '', bufferingComplete: true });

  assert.equal(transcriptEl.hidden, false, 'Transcript strip should be visible once spoken segments are buffered');
  const segButtons = transcriptList.querySelectorAll('.transcript-seg');
  assert.equal(segButtons.length, 2, 'Break-only chunk must be skipped in transcript strip');
  assert.equal(transcriptCount.textContent, '2 sentences');
  assert.equal(segButtons[0].lang, 'ne', 'Nepali sentence button must have lang="ne"');
  assert.equal(segButtons[1].lang, 'en', 'English sentence button must have lang="en"');
  assert.equal(segButtons[0].getAttribute('aria-current'), 'true', 'Active sentence must have aria-current="true"');
  assert.equal(segButtons[1].getAttribute('aria-current'), null);
  assert.equal(focusCalls, 0, 'Syncing active highlight must never steal keyboard focus');
  assert.ok(scrollIntoViewCalls.length >= 1, 'Active sentence should scroll into view');

  // Click second sentence -> seeks to its exact startTime (2.3) and moves aria-current
  segButtons[1].onclick();
  assert.equal(seeks[seeks.length - 1], 2.3, 'Clicking transcript sentence must seek to segment.startTime');
  assert.equal(segButtons[0].getAttribute('aria-current'), null);
  assert.equal(segButtons[1].getAttribute('aria-current'), 'true');
  assert.equal(focusCalls, 0, 'Scrolling active transcript item must not steal focus');

  // Download WAV, SRT, VTT, JSON and verify matching filename stem
  exportFmt.value = 'wav';
  exportFmt.dispatchEvent({ type: 'change' });
  await dlBtn.onclick();
  const wavStem = downloads[0].download.replace(/\.wav$/, '');

  for (const fmt of ['srt', 'vtt', 'json']) {
    exportFmt.value = fmt;
    exportFmt.dispatchEvent({ type: 'change' });
    assert.equal(dlBtn.disabled, false);
    assert.equal(dlLbl.textContent, `Save ${fmt.toUpperCase()}`);
    await dlBtn.onclick();
    const last = downloads[downloads.length - 1];
    assert.equal(last.download, `${wavStem}.${fmt}`, `${fmt.toUpperCase()} download must share the audio take filename stem`);
    const body = await last.blob.text();
    assert.ok(body.length > 0, `${fmt.toUpperCase()} download must be non-empty`);
    if (fmt === 'srt') assert.ok(body.includes('00:00:00,500 --> 00:00:01,500'));
    if (fmt === 'vtt') assert.ok(body.startsWith('WEBVTT\n\n'));
    if (fmt === 'json') assert.equal(JSON.parse(body).segments.length, 3);
  }

  // Partial cancelled take with buffered chunks can still download SRT/VTT/JSON
  pb1.playing = false;
  studioEnv.playback = null;
  const pb2 = makeMockPb(allSegs, { totalChunks: 4 });
  nextPb = pb2;
  await goBtn.onclick();
  assert.equal(transcriptEl.hidden, true, 'Starting a new take must reset and hide transcript strip');

  pb2._segs = [allSegs[1]];
  pb2.bufferedChunks = 1;
  pb2.bufferedDuration = 1.8;
  pb2.duration = 1.8;
  pb2.currentChunkIndex = 1;
  pb2.emit('chunk', { index: 0, total: 4, norm: '', bufferingComplete: false });
  textEl.dispatchEvent({ type: 'input' }); // cancels background synth mid-buffer

  exportFmt.value = 'vtt';
  exportFmt.dispatchEvent({ type: 'change' });
  assert.equal(dlBtn.disabled, false, 'Partial cancelled take with buffered chunks must allow VTT export');
  assert.equal(dlLbl.textContent, 'Save partial VTT');
  const dlBeforePartial = downloads.length;
  await dlBtn.onclick();
  assert.equal(downloads.length, dlBeforePartial + 1);
  assert.match(downloads[downloads.length - 1].download, /\.vtt$/);
  const partialVtt = await downloads[downloads.length - 1].blob.text();
  assert.ok(partialVtt.startsWith('WEBVTT\n\n') && partialVtt.includes('नमस्ते।'));

  console.log('PASS: Studio synced transcript strip, click-to-seek, bilingual lang attrs, and full/partial caption downloads');
}

// 4. History audio format decoupling from caption formats and 44x44 px mobile checkbox label target
{
  const css = rootFile('docs/styles/workspace.css');
  assert.match(css, /\.history-head-main\s*\{[^}]*cursor:\s*pointer/, 'workspace.css must set cursor:pointer on .history-head-main');
  const mobileMediaRules = [...css.matchAll(/@media\s*\(max-width:839px\),\(pointer:coarse\)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/g)]
    .map(m => m[1])
    .join('\n');
  const mobileHeadMain = mobileMediaRules.match(/\.history-head-main\s*\{([^}]*)\}/);
  assert.ok(mobileHeadMain, 'workspace.css must style .history-head-main inside @media (max-width:839px),(pointer:coarse)');
  assert.match(mobileHeadMain[1], /min-width:\s*44px/, 'workspace.css must set min-width:44px on .history-head-main for mobile/coarse pointers');
  assert.match(mobileHeadMain[1], /min-height:\s*44px/, 'workspace.css must set min-height:44px on .history-head-main for mobile/coarse pointers');

  // Load real SakhiyaHistory helpers (parseWavPcm16, buildZipBlob, makeFilename, makeSnippet, formatBytes)
  const histEnv = vm.createContext({
    console, Date, Math, Number, String, Array, Object, Map, Set, Promise, Error,
    ArrayBuffer, DataView, Uint8Array, Int16Array, Uint32Array, TextEncoder, Blob
  });
  histEnv.window = histEnv;
  histEnv.globalThis = histEnv;
  vm.runInContext(rootFile('docs/history.js'), histEnv, { filename: 'docs/history.js' });
  const realH = histEnv.SakhiyaHistory;

  // Build a minimal valid mono 16-bit PCM WAV blob
  const makeTestWavBlob = () => {
    const samples = [0, 1000, -1000, 500];
    const dataSize = samples.length * 2;
    const buf = new ArrayBuffer(44 + dataSize);
    const dv = new DataView(buf);
    const u8 = new Uint8Array(buf);
    const w = (off, s) => { for (let i = 0; i < s.length; i++) u8[off + i] = s.charCodeAt(i); };
    w(0, 'RIFF'); dv.setUint32(4, 36 + dataSize, true); w(8, 'WAVE');
    w(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, 24000, true); dv.setUint32(28, 48000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
    w(36, 'data'); dv.setUint32(40, dataSize, true);
    samples.forEach((s, i) => dv.setInt16(44 + i * 2, s, true));
    return new Blob([u8], { type: 'audio/wav' });
  };

  class MockClassList {
    constructor() { this._set = new Set(); }
    add(...c) { c.forEach(x => this._set.add(x)); }
    remove(...c) { c.forEach(x => this._set.delete(x)); }
    toggle(c, force) {
      if (force === undefined) { if (this._set.has(c)) { this._set.delete(c); return false; } this._set.add(c); return true; }
      if (force) this._set.add(c); else this._set.delete(c);
      return !!force;
    }
    contains(c) { return this._set.has(c); }
  }

  class MockEl {
    constructor(tag, id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.className = '';
      this.classList = new MockClassList();
      this.dataset = {};
      this.attrs = {};
      this.children = [];
      this.hidden = false;
      this.disabled = false;
      this.checked = false;
      this.value = '';
      this.title = '';
      this.type = '';
      this.href = '';
      this.download = '';
      this._textContent = '';
      this._innerHTML = '';
      this.listeners = new Map();
    }
    get textContent() { return this._textContent; }
    set textContent(v) { this._textContent = String(v); }
    get innerHTML() { return this._innerHTML; }
    set innerHTML(v) { this._innerHTML = String(v); if (v === '') this.children = []; }
    appendChild(child) { this.children.push(child); return child; }
    append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
    remove() {}
    setAttribute(k, v) { this.attrs[k] = String(v); }
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    dispatchEvent(evt) {
      const fn = this['on' + evt.type];
      if (typeof fn === 'function') fn(evt);
      for (const h of this.listeners.get(evt.type) || []) h(evt);
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children) {
          if (sel.startsWith('.') && c.className.split(/\s+/).includes(sel.slice(1))) out.push(c);
          else if (sel === '[data-action="download"]' && c.dataset.action === 'download') out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    focus() {}
  }

  const els = new Map();
  const reg = (sel, tag, id = '') => { const n = new MockEl(tag, id); els.set(sel, n); return n; };

  const goBtn = reg('#go', 'button', 'go');
  const goIcon = new MockEl('span'); goIcon.className = 'ms'; goBtn.appendChild(goIcon); els.set('#go .ms', goIcon);
  const dlBtn = reg('#dl', 'button', 'dl');
  const dlLbl = reg('#dlLbl', 'span', 'dlLbl'); dlBtn.appendChild(dlLbl);
  reg('#exportSplit', 'div', 'exportSplit');
  const exportFmt = reg('#exportFmt', 'select', 'exportFmt');
  exportFmt.value = 'wav';
  reg('#player', 'div', 'player');
  const toggleBtn = reg('#playerToggle', 'button', 'playerToggle');
  toggleBtn.appendChild(Object.assign(new MockEl('span'), { className: 'ms' }));
  reg('#playerReplay', 'button', 'playerReplay');
  reg('#playerWave', 'm3-wave', 'playerWave');
  reg('#playerScrub', 'input', 'playerScrub');
  reg('#playerTime', 'span', 'playerTime');
  reg('#playerMeta', 'p', 'playerMeta');
  reg('#text', 'textarea', 'text');
  reg('#msg', 'p', 'msg');

  const historyToolbar = reg('#historyToolbar', 'div', 'historyToolbar');
  const historyExportFmt = reg('#historyExportFmt', 'select', 'historyExportFmt');
  historyExportFmt.value = 'wav';
  const historyList = reg('#historyList', 'div', 'historyList');
  const historyNotice = reg('#historyNotice', 'p', 'historyNotice');
  historyNotice.hidden = true;
  reg('#historyStatus', 'div', 'historyStatus');
  const downloadHistoryZipBtn = reg('#downloadHistoryZip', 'button', 'downloadHistoryZip');
  const downloadHistoryZipLbl = reg('#downloadHistoryZipLbl', 'span', 'downloadHistoryZipLbl');
  downloadHistoryZipBtn.appendChild(downloadHistoryZipLbl);

  const downloads = [];
  const urlBlobs = new Map();
  let urlSeq = 0;
  const MockURL = {
    createObjectURL(blob) { const u = `blob:hist/${++urlSeq}`; urlBlobs.set(u, blob); return u; },
    revokeObjectURL(u) { urlBlobs.delete(u); }
  };

  const encodeCalls = [];
  const sampleTake = {
    id: 'take-hist-1',
    blob: makeTestWavBlob(),
    text: 'नमस्ते संसार',
    modelId: 'sakhiya-laya',
    modelLabel: 'Sakhiya Laya',
    duration: 1.2,
    bytes: 52,
    createdAt: Date.UTC(2026, 11, 24, 9, 5, 7),
    filename: 'sakhiya-laya-20261224-090507.wav'
  };

  const mockHistory = {
    init: async () => ({ mode: 'idb', fallbackReason: null }),
    list: async () => [sampleTake],
    parseWavPcm16: realH.parseWavPcm16,
    buildZipBlob: realH.buildZipBlob,
    makeFilename: realH.makeFilename,
    makeSnippet: realH.makeSnippet,
    formatBytes: realH.formatBytes
  };

  const env = vm.createContext({
    console, Map, Set, Date, Math, Number, String, Array, Promise, Blob, Uint8Array,
    URL: MockURL,
    setTimeout: () => 0,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    document: {
      createElement(tag) {
        const a = new MockEl(tag);
        a.click = () => downloads.push({ href: a.href, download: a.download, blob: urlBlobs.get(a.href) });
        return a;
      },
      body: { appendChild() {} },
      addEventListener() {}
    },
    window: null,
    $: sel => els.get(sel) || null,
    el: (tag, cls, txt) => { const n = new MockEl(tag); n.className = cls || ''; if (txt !== undefined) n.textContent = txt; return n; },
    TIERS: [{ id: 'sakhiya-laya', label: 'Sakhiya Laya', lang: 'ne', int8_bytes: 1000 }],
    st: { tier: 'sakhiya-laya' },
    playback: null,
    renderTiers: () => {},
    tier: () => env.TIERS[0],
    sliderValues: () => ({ speed: 1 }),
    setBusy: () => {},
    stopPlayback: () => {},
    speak: async () => {},
    Sakhiya: {
      models: { 'sakhiya-laya': { label: 'Sakhiya Laya', bytes: 1000 } },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: false }),
      encodeAudio: async (pcm16, sr, fmt) => {
        encodeCalls.push(fmt);
        if (fmt === 'mp3') {
          return { blob: new Blob([new Uint8Array([0x49, 0x44, 0x33])], { type: 'audio/mpeg' }), format: 'mp3', ext: 'mp3', fallback: false, fallbackReason: null };
        }
        return { blob: sampleTake.blob, format: 'wav', ext: 'wav', fallback: true, fallbackReason: 'WebCodecs AudioEncoder is not supported in this browser' };
      }
    },
    SakhiyaHistory: mockHistory,
    fmtBytes: b => `${b} B`,
    makeWavFilename: (m, ts) => `sakhiya-${m}-${ts}.wav`
  });
  env.window = env;
  env.addEventListener = () => {};
  vm.runInContext(rootFile('docs/studio.js'), env, { filename: 'docs/studio.js' });
  await flush();
  await flush();

  // Verify rendered History card wraps .history-check in <label class="history-head-main">
  const card = historyList.querySelector('.history-item');
  assert.ok(card, 'History take card must render');
  const headMain = card.querySelector('.history-head-main');
  assert.ok(headMain, 'History card must render .history-head-main');
  assert.equal(headMain.tagName, 'LABEL', '.history-head-main must be a <label> wrapping the checkbox');
  const check = headMain.querySelector('.history-check');
  const modelEl = headMain.querySelector('.history-model');
  assert.ok(check && check.tagName === 'INPUT' && check.type === 'checkbox', '<label class="history-head-main"> must wrap .history-check');
  assert.ok(modelEl, '<label class="history-head-main"> must wrap .history-model');
  assert.equal(historyToolbar.hidden, false);

  // Sync valid audio format from #exportFmt -> #historyExportFmt
  exportFmt.value = 'mp3';
  exportFmt.dispatchEvent({ type: 'change' });
  assert.equal(historyExportFmt.value, 'mp3', 'Audio format selected in #exportFmt must mirror to #historyExportFmt');

  // Selecting caption formats in #exportFmt must preserve #historyExportFmt as mp3
  for (const capFmt of ['srt', 'vtt', 'json']) {
    exportFmt.value = capFmt;
    exportFmt.dispatchEvent({ type: 'change' });
    assert.equal(historyExportFmt.value, 'mp3', `Selecting ${capFmt} in #exportFmt must keep #historyExportFmt on mp3`);
    const cardDlBtn = card.querySelector('[data-action="download"]');
    assert.ok(cardDlBtn.title.includes('MP3') && cardDlBtn.title.includes('.mp3'), `History download tooltip must remain MP3 while #exportFmt is ${capFmt}`);
  }

  // Single-take History download while #exportFmt is json must encode mp3 with no fallback error
  const cardDlBtn = card.querySelector('[data-action="download"]');
  await cardDlBtn.onclick();
  assert.deepEqual(encodeCalls, ['mp3'], 'downloadTake() must pass mp3 (never caption formats) to Sakhiya.encodeAudio');
  assert.equal(downloads[downloads.length - 1].download, 'sakhiya-laya-20261224-090507.mp3');
  assert.equal(historyNotice.hidden, true, 'History download must not show a WAV fallback error when #exportFmt is a caption format');
  assert.equal(historyNotice.textContent, '');

  // History ZIP export while #exportFmt is srt must pack mp3 with no fallback error
  exportFmt.value = 'srt';
  exportFmt.dispatchEvent({ type: 'change' });
  check.checked = true;
  check.onchange();
  assert.equal(downloadHistoryZipBtn.disabled, false);
  await downloadHistoryZipBtn.onclick();
  const zipDl = downloads[downloads.length - 1];
  assert.match(zipDl.download, /\.zip$/);
  const zipText = new TextDecoder().decode(new Uint8Array(await zipDl.blob.arrayBuffer()));
  assert.ok(zipText.includes('sakhiya-laya-20261224-090507.mp3'), 'ZIP archive must contain .mp3 entry');
  assert.equal(historyNotice.hidden, true, 'History ZIP export must not show a WAV fallback error when #exportFmt is srt');
  assert.equal(encodeCalls.every(f => f === 'mp3'), true, 'Caption formats must never be passed to Sakhiya.encodeAudio');

  // Switching #historyExportFmt to opus syncs back to #exportFmt, and unavailable Opus still triggers WAV fallback notice
  historyExportFmt.value = 'opus';
  historyExportFmt.dispatchEvent({ type: 'change' });
  assert.equal(exportFmt.value, 'opus', '#historyExportFmt audio changes must sync back to #exportFmt');
  await cardDlBtn.onclick();
  assert.equal(encodeCalls[encodeCalls.length - 1], 'opus');
  assert.equal(downloads[downloads.length - 1].download, 'sakhiya-laya-20261224-090507.wav', 'Unavailable Opus must still fall back to WAV');
  assert.equal(historyNotice.hidden, false, 'Unavailable Opus must still display the WAV fallback notice');
  assert.match(historyNotice.textContent, /OPUS encoding is unavailable/i);

  console.log('PASS: History audio format decoupling, ZIP/take MP3 export under caption selection, Opus fallback, and 44x44px mobile checkbox label');
}

// 6. SDK runtime: binary-search getCurrentChunkIndex boundary accuracy across many chunks and breaks
{
  class MockAudioContext {
    currentTime = 0;
    createBuffer(_, length, rate) {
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
      return {
        buffer: null,
        connect() {},
        start() {},
        stop() {},
        disconnect() {}
      };
    }
    async close() {}
  }

  let speakIdx = 0;
  class MockWorker {
    postMessage(msg) {
      if (msg.type === 'cancel') return;
      if (msg.type === 'init') {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
        return;
      }
      if (msg.type === 'speak') {
        const len = 6000 + ((speakIdx++ % 5) * 3000); // 0.25s..0.75s at 24 kHz
        const wav = new Float32Array(len).fill(0.1);
        queueMicrotask(() => this.onmessage({
          data: { id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text, ms: 5 }
        }));
      }
    }
    terminate() {}
  }

  const env = vm.createContext({
    Worker: MockWorker,
    URL,
    Blob,
    AudioContext: MockAudioContext,
    performance,
    console,
    document: {},
    location: new URL('https://example.org/'),
    setTimeout: queueMicrotask
  });
  env.window = env;
  vm.runInContext(rootFile('docs/sakhiya.js'), env, { filename: 'docs/sakhiya.js' });

  const voice = await env.Sakhiya.load();
  const sentences = ['<break time="400ms" />'];
  for (let i = 0; i < 60; i++) {
    sentences.push(`Sentence ${i + 1} with enough content to form a distinct playback segment. <break time="200ms" />`);
  }
  const pb = voice.play(sentences.join(' '), { lookahead: 100 });
  for (let k = 0; k < 200 && !pb.bufferingComplete; k++) await flush();
  assert.equal(pb.bufferingComplete, true, 'All 60+ chunks should finish buffering');
  pb.pause();

  const segs = pb.segments;
  assert.ok(segs.length >= 60, `Expected at least 60 segments, got ${segs.length}`);

  const linearExpected = t => {
    const clamped = Math.max(0, Math.min(pb.bufferedDuration, t));
    for (let k = 0; k < segs.length; k++) {
      if (clamped < segs[k].startTime + segs[k].duration) return segs[k].index;
    }
    return segs[segs.length - 1].index;
  };

  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    const probes = [
      s.startTime,
      s.startTime + s.duration * 0.5,
      Math.max(0, s.startTime + s.duration - 1e-4),
      s.startTime + s.duration
    ];
    for (const t of probes) {
      pb.seek(t);
      assert.equal(
        pb.currentChunkIndex,
        linearExpected(t),
        `Binary-search getCurrentChunkIndex mismatch at seg ${i}, t=${t}`
      );
    }
  }
  pb.seek(0);
  assert.equal(pb.currentChunkIndex, segs[0].index, 't=0 must map to first segment index');
  pb.seek(pb.bufferedDuration + 5);
  assert.equal(pb.currentChunkIndex, segs[segs.length - 1].index, 't >= bufferedDuration must map to last segment index');

  // Single-chunk playback edge case
  const pbSingle = voice.play('Single sentence.');
  for (let k = 0; k < 20 && !pbSingle.bufferingComplete; k++) await flush();
  pbSingle.pause();
  assert.equal(pbSingle.segments.length, 1);
  pbSingle.seek(0);
  assert.equal(pbSingle.currentChunkIndex, 0);
  pbSingle.seek(pbSingle.bufferedDuration);
  assert.equal(pbSingle.currentChunkIndex, 0);

  pb.stop();
  pbSingle.stop();
  await Promise.all([pb.done, pbSingle.done]);
  voice.dispose();
  console.log('PASS: binary-search getCurrentChunkIndex matches boundary timestamps across 60+ chunks and single-chunk edge cases');
}

// 5. Studio incremental transcript DOM reuse, zero steady-state pb.segments reads, and break-only highlight transitions
{
  class MockClassList {
    constructor() { this._set = new Set(); }
    add(...c) { c.forEach(x => this._set.add(x)); }
    remove(...c) { c.forEach(x => this._set.delete(x)); }
    toggle(c, force) {
      if (force === undefined) { if (this._set.has(c)) { this._set.delete(c); return false; } this._set.add(c); return true; }
      if (force) this._set.add(c); else this._set.delete(c);
      return !!force;
    }
    contains(c) { return this._set.has(c); }
  }

  let scrollIntoViewCalls = [];
  let fragmentCount = 0;

  class MockEl {
    constructor(tag, id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.className = '';
      this.classList = new MockClassList();
      this.dataset = {};
      this.attrs = {};
      this.children = [];
      this.hidden = false;
      this.disabled = false;
      this.open = true;
      this.value = '';
      this.title = '';
      this.lang = '';
      this.type = '';
      this.href = '';
      this.download = '';
      this._textContent = '';
      this.listeners = new Map();
      this.scrollTop = 0;
      this.scrollHeight = 0;
      this.clientHeight = 0;
    }
    get textContent() { return this._textContent; }
    set textContent(v) {
      this._textContent = String(v);
      if (v === '') this.children = [];
    }
    get lastElementChild() { return this.children[this.children.length - 1] || null; }
    appendChild(child) {
      if (child && child._isFragment) {
        for (const c of child.children) this.children.push(c);
        child.children = [];
        return child;
      }
      this.children.push(child);
      return child;
    }
    append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
    remove() {}
    setAttribute(k, v) { this.attrs[k] = String(v); }
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children) {
          if (sel.startsWith('.') && c.className.split(/\s+/).includes(sel.slice(1))) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    scrollIntoView(opts) { scrollIntoViewCalls.push({ el: this, opts }); }
  }

  const els = new Map();
  const reg = (sel, tag, id = '') => { const n = new MockEl(tag, id); els.set(sel, n); return n; };

  const goBtn = reg('#go', 'button', 'go');
  const goIcon = new MockEl('span'); goIcon.className = 'ms'; goBtn.appendChild(goIcon); els.set('#go .ms', goIcon);
  const dlBtn = reg('#dl', 'button', 'dl');
  dlBtn.appendChild(reg('#dlLbl', 'span', 'dlLbl'));
  reg('#exportSplit', 'div', 'exportSplit');
  const exportFmt = reg('#exportFmt', 'select', 'exportFmt'); exportFmt.value = 'wav';
  reg('#player', 'div', 'player');
  const toggleBtn = reg('#playerToggle', 'button', 'playerToggle');
  toggleBtn.appendChild(Object.assign(new MockEl('span'), { className: 'ms' }));
  reg('#playerReplay', 'button', 'playerReplay');
  reg('#playerWave', 'm3-wave', 'playerWave');
  reg('#playerScrub', 'input', 'playerScrub');
  reg('#playerTime', 'span', 'playerTime');
  reg('#playerMeta', 'p', 'playerMeta');
  const transcriptEl = reg('#transcript', 'details', 'transcript'); transcriptEl.hidden = true;
  const transcriptCount = reg('#transcriptCount', 'span', 'transcriptCount');
  const transcriptList = reg('#transcriptList', 'div', 'transcriptList');
  const textEl = reg('#text', 'textarea', 'text'); textEl.value = 'One. Two. Three.';
  reg('#msg', 'p', 'msg');

  let rafCb = null;
  let nextPb = null;
  const studioEnv = vm.createContext({
    console, Map, Set, Date, Math, Number, String, Array, Promise, Blob,
    URL: { createObjectURL: () => 'blob:mock', revokeObjectURL: () => {} },
    Event: class { constructor(type) { this.type = type; } },
    requestAnimationFrame: cb => { rafCb = cb; return 1; },
    cancelAnimationFrame: () => { rafCb = null; },
    document: {
      createElement: tag => new MockEl(tag),
      createDocumentFragment: () => {
        fragmentCount++;
        return { _isFragment: true, children: [], appendChild(c) { this.children.push(c); return c; } };
      },
      body: { appendChild() {} },
      addEventListener() {}
    },
    window: null,
    $: sel => els.get(sel) || null,
    el: (tag, cls, txt) => { const n = new MockEl(tag); n.className = cls || ''; if (txt !== undefined) n.textContent = txt; return n; },
    TIERS: [{ id: 'sakhiya-laya-bi', label: 'Sakhiya Laya Bilingual', lang: 'ne-en', int8_bytes: 1000 }],
    st: { tier: 'sakhiya-laya-bi' },
    playback: null,
    renderTiers: () => {},
    tier: () => studioEnv.TIERS[0],
    htmlLangFor: () => 'en',
    sliderValues: () => ({ speed: 1 }),
    setBusy: () => {},
    stopPlayback: () => {},
    speak: async () => { studioEnv.playback = nextPb; },
    Sakhiya: {
      models: { 'sakhiya-laya-bi': { label: 'Sakhiya Laya Bilingual', bytes: 1000 } },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: true })
    },
    SakhiyaHistory: null,
    fmtBytes: b => `${b} B`,
    makeWavFilename: (m, ts) => `sakhiya-${m}-${ts}.wav`
  });
  studioEnv.window = studioEnv;
  studioEnv.addEventListener = () => {};
  vm.runInContext(rootFile('docs/studio.js'), studioEnv, { filename: 'docs/studio.js' });

  let segReads = 0;
  let chunkIdxReads = 0;
  const makeStreamingPb = ({ omitBufferedChunks = false } = {}) => {
    const handlers = new Map();
    let _curIdx = 0;
    const pb = {
      playing: true,
      paused: false,
      currentTime: 0,
      duration: 0,
      bufferedDuration: 0,
      estimatedDuration: 10,
      totalChunks: 5,
      bufferingComplete: false,
      synthesizing: true,
      _segs: [],
      get currentChunkIndex() { chunkIdxReads++; return _curIdx; },
      set currentChunkIndex(v) { _curIdx = v; },
      get segments() { segReads++; return pb._segs.map(s => ({ ...s })); },
      on(name, fn) { if (!handlers.has(name)) handlers.set(name, []); handlers.get(name).push(fn); return pb; },
      emit(name, payload) { for (const fn of handlers.get(name) || []) fn(payload); },
      stop() { pb.playing = false; },
      cancel() { pb.playing = false; pb.synthesizing = false; },
      pause() { pb.playing = false; pb.paused = true; },
      resume() { pb.playing = true; pb.paused = false; },
      seek(sec) { pb.currentTime = sec; },
      replay() {},
      wavBlob() { return new Blob([''], { type: 'audio/wav' }); }
    };
    if (!omitBufferedChunks) pb.bufferedChunks = 0;
    return pb;
  };

  const pb = makeStreamingPb();
  nextPb = pb;
  await goBtn.onclick();

  // Chunk 0: leading break-only chunk
  pb._segs.push({ index: 0, text: '', norm: '', startTime: 0, endTime: 0, duration: 0.5, speechDuration: 0, pause: 0.5 });
  pb.bufferedChunks = 1;
  pb.bufferedDuration = 0.5;
  pb.currentChunkIndex = 0;
  pb.emit('chunk', { index: 0, total: 5, norm: '', bufferingComplete: false });
  assert.equal(transcriptEl.hidden, true, 'Transcript stays hidden when only break-only chunks have arrived');

  // Chunk 1: first spoken sentence
  pb._segs.push({ index: 1, text: 'First sentence.', norm: 'First sentence.', startTime: 0.5, endTime: 1.5, duration: 1.5, speechDuration: 1.0, pause: 0.5 });
  pb.bufferedChunks = 2;
  pb.bufferedDuration = 2.0;
  pb.currentChunkIndex = 1;
  pb.emit('chunk', { index: 1, total: 5, norm: 'First sentence.', bufferingComplete: false });
  pb.emit('state', { state: 'playing', bufferingComplete: false });

  assert.equal(transcriptEl.hidden, false);
  assert.equal(transcriptCount.textContent, '1 sentence');
  assert.ok(fragmentCount >= 1, 'Should batch appended rows via DocumentFragment when available');
  const btn1 = transcriptList.querySelectorAll('.transcript-seg')[0];
  assert.equal(btn1.getAttribute('aria-current'), 'true');
  assert.equal(btn1.classList.contains('is-active'), true);
  const scrollsAfterChunk1 = scrollIntoViewCalls.length;
  assert.equal(scrollsAfterChunk1, 1);

  // Chunk 2 (break-only) and Chunk 3 (spoken) arrive while currentChunkIndex stays 1
  pb._segs.push({ index: 2, text: '', norm: '', startTime: 2.0, endTime: 2.0, duration: 0.6, speechDuration: 0, pause: 0.6 });
  pb.bufferedChunks = 3;
  pb.bufferedDuration = 2.6;
  pb.emit('chunk', { index: 2, total: 5, norm: '', bufferingComplete: false });

  pb._segs.push({ index: 3, text: 'Second sentence.', norm: 'Second sentence.', startTime: 2.6, endTime: 4.0, duration: 1.6, speechDuration: 1.4, pause: 0.2 });
  pb.bufferedChunks = 4;
  pb.bufferedDuration = 4.2;
  pb.emit('chunk', { index: 3, total: 5, norm: 'Second sentence.', bufferingComplete: false });

  const buttonsAfterChunk3 = transcriptList.querySelectorAll('.transcript-seg');
  assert.equal(buttonsAfterChunk3.length, 2);
  assert.strictEqual(buttonsAfterChunk3[0], btn1, 'Existing transcript button DOM node must be reused across streaming arrivals');
  assert.equal(transcriptCount.textContent, '2 sentences');
  assert.equal(btn1.getAttribute('aria-current'), 'true');
  assert.equal(scrollIntoViewCalls.length, scrollsAfterChunk1, 'Arriving chunks must not trigger redundant scrollIntoView when active chunk is unchanged');
  const btn3 = buttonsAfterChunk3[1];

  // Steady-state rAF frames must NOT read pb.segments and must read currentChunkIndex only once per frame
  segReads = 0;
  chunkIdxReads = 0;
  assert.equal(typeof rafCb, 'function', 'startTick should register a requestAnimationFrame callback');
  for (let f = 0; f < 10; f++) {
    pb.currentTime = 0.6 + f * 0.05;
    rafCb();
  }
  assert.equal(segReads, 0, 'Steady-state renderPlayer frames must not read pb.segments');
  assert.equal(chunkIdxReads, 10, 'renderPlayer must read pb.currentChunkIndex only once per frame');

  // Move active chunk onto break-only chunk 2 -> clears previous highlight without throwing
  pb.currentChunkIndex = 2;
  rafCb();
  assert.equal(btn1.getAttribute('aria-current'), null, 'Moving to break-only chunk must clear aria-current from previous button');
  assert.equal(btn1.classList.contains('is-active'), false, 'Moving to break-only chunk must clear is-active from previous button');
  assert.equal(btn3.getAttribute('aria-current'), null);
  assert.equal(scrollIntoViewCalls.length, scrollsAfterChunk1, 'Break-only chunk must not call scrollIntoView');

  // Move active chunk onto spoken chunk 3 -> highlights btn3 and scrolls once
  pb.currentChunkIndex = 3;
  rafCb();
  assert.equal(btn3.getAttribute('aria-current'), 'true');
  assert.equal(btn3.classList.contains('is-active'), true);
  assert.equal(scrollIntoViewCalls.length, scrollsAfterChunk1 + 1);
  assert.strictEqual(scrollIntoViewCalls[scrollIntoViewCalls.length - 1].el, btn3);

  // Active chunk advances to unbuffered chunk 4 before chunk 4 arrives, then chunk 4 arrives
  pb.currentChunkIndex = 4;
  rafCb();
  assert.equal(btn3.getAttribute('aria-current'), null);
  assert.equal(btn3.classList.contains('is-active'), false);

  pb._segs.push({ index: 4, text: 'Third sentence.', norm: 'Third sentence.', startTime: 4.2, endTime: 5.5, duration: 1.5, speechDuration: 1.3, pause: 0.2 });
  pb.bufferedChunks = 5;
  pb.bufferedDuration = 5.7;
  pb.bufferingComplete = true;
  pb.synthesizing = false;
  pb.emit('chunk', { index: 4, total: 5, norm: 'Third sentence.', bufferingComplete: true });
  const btn4 = transcriptList.querySelectorAll('.transcript-seg')[2];
  assert.equal(btn4.getAttribute('aria-current'), 'true', 'Newly arrived button matching currentChunkIndex must be highlighted immediately');
  assert.equal(btn4.classList.contains('is-active'), true);

  // Fallback when mock pb omits bufferedChunks
  pb.playing = false;
  studioEnv.playback = null;
  const pbNoCount = makeStreamingPb({ omitBufferedChunks: true });
  nextPb = pbNoCount;
  await goBtn.onclick();
  pbNoCount._segs.push({ index: 0, text: 'Mock without bufferedChunks.', norm: 'Mock without bufferedChunks.', startTime: 0, endTime: 1, duration: 1.2, speechDuration: 1, pause: 0.2 });
  pbNoCount.currentChunkIndex = 0;
  pbNoCount.emit('chunk', { index: 0, total: 1, norm: '', bufferingComplete: true });
  const fallbackBtns = transcriptList.querySelectorAll('.transcript-seg');
  assert.equal(fallbackBtns.length, 1, 'Mock pb omitting bufferedChunks must fall back to reading pb.segments');
  assert.equal(fallbackBtns[0].getAttribute('aria-current'), 'true');

  console.log('PASS: incremental transcript DOM reuse, zero steady-state pb.segments reads, break-only highlight transitions, and mock fallbacks');
}

// 7. SDK runtime: Playback.regenerateChunk in-place splicing, timing invariants, resampling, rescheduling, concurrency, and exports
{
  const createdNodes = [];
  class MockAudioContext {
    currentTime = 0;
    createBuffer(_, length, rate) {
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
        startedAt: null,
        startedOffset: 0,
        stopped: false,
        disconnected: false,
        connect() {},
        start(when = 0, offset = 0) { this.startedAt = when; this.startedOffset = offset; },
        stop() { this.stopped = true; },
        disconnect() { this.disconnected = true; }
      };
      createdNodes.push(node);
      return node;
    }
    async close() {}
  }

  let speakCalls = [];
  let customResponder = null;
  const initialSpecs = [
    { len: 12000, amp: 0.1, sr: 24000 }, // 0.5s
    { len: 18000, amp: 0.2, sr: 24000 }, // 0.75s
    { len: 24000, amp: 0.3, sr: 24000 }  // 1.0s
  ];
  let initialIdx = 0;

  class MockWorker {
    postMessage(msg) {
      if (msg.type === 'cancel' || msg.type === 'setPronunciations') return;
      if (msg.type === 'init') {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
        return;
      }
      if (msg.type === 'speak') {
        speakCalls.push(msg);
        if (customResponder) {
          customResponder(msg, data => this.onmessage({ data }));
          return;
        }
        const spec = initialSpecs[initialIdx++] || { len: 12000, amp: 0.15, sr: 24000 };
        const wav = new Float32Array(spec.len).fill(spec.amp);
        queueMicrotask(() => this.onmessage({
          data: { id: msg.id, type: 'audio', sr: spec.sr, wav, norm: msg.text, ms: 8 }
        }));
      }
    }
    terminate() {}
  }

  const env = vm.createContext({
    Worker: MockWorker,
    URL,
    Blob,
    AudioContext: MockAudioContext,
    performance,
    console,
    document: {},
    location: new URL('https://example.org/'),
    setTimeout: queueMicrotask
  });
  env.window = env;
  vm.runInContext(rootFile('docs/sakhiya.js'), env, { filename: 'docs/sakhiya.js' });

  const voice = await env.Sakhiya.load();
  const pb = voice.play('First sentence.\n\nSecond sentence.\n\nThird sentence.');
  const updatedEvents = [];
  const stateEvents = [];
  pb.on('chunkUpdated', evt => updatedEvents.push(evt));
  pb.on('state', st => stateEvents.push(st));

  for (let k = 0; k < 20 && !pb.bufferingComplete; k++) await flush();
  assert.equal(pb.bufferingComplete, true);
  assert.equal(pb.segments.length, 3);

  const beforePcm = pb.getPcm16();
  const origPart0 = beforePcm.parts[0].slice();
  const origPart2 = beforePcm.parts[2].slice();
  const origSeg2Start = pb.segments[2].startTime;
  const origDuration = pb.bufferedDuration;

  // Pause inside chunk 2 (after chunk 1) to test playOffset shift on non-playing state
  pb.pause();
  pb.seek(origSeg2Start + 0.2);
  const pausedBefore = pb.currentTime;

  // Regenerate chunk 1 with new text, speech option, and longer duration (36000 samples = 1.5s)
  customResponder = (msg, reply) => {
    const wav = new Float32Array(36000).fill(0.5);
    queueMicrotask(() => reply({
      id: msg.id,
      type: 'audio',
      sr: 24000,
      wav,
      norm: 'Second sentence normalized.',
      ms: 12
    }));
  };

  const stateCountBefore = stateEvents.length;
  const updatedSeg = await pb.regenerateChunk(1, { text: 'Second sentence fixed.', speed: 1.15 });

  assert.equal(speakCalls[speakCalls.length - 1].text, 'Second sentence fixed.');
  assert.equal(speakCalls[speakCalls.length - 1].opts.speed, 1.15);
  assert.equal(updatedSeg.index, 1);
  assert.equal(updatedSeg.text, 'Second sentence fixed.');
  assert.equal(updatedSeg.norm, 'Second sentence normalized.');

  // Untouched PCM16 chunks must be preserved byte-for-byte
  const afterPcm = pb.getPcm16();
  assert.deepEqual(afterPcm.parts[0], origPart0, 'Chunk 0 PCM16 must remain untouched');
  assert.deepEqual(afterPcm.parts[2], origPart2, 'Chunk 2 PCM16 must remain untouched');
  assert.notEqual(afterPcm.parts[1].length, beforePcm.parts[1].length, 'Chunk 1 PCM16 must be replaced');

  // Cumulative timing invariants across all segments
  const segsAfter = pb.segments;
  let running = 0;
  for (let i = 0; i < segsAfter.length; i++) {
    const s = segsAfter[i];
    assert.ok(Math.abs(s.startTime - running) < 1e-6, `Segment ${i} startTime invariant failed`);
    assert.ok(Math.abs(s.endTime - (s.startTime + s.speechDuration)) < 1e-6, `Segment ${i} endTime invariant failed`);
    assert.ok(Math.abs(s.duration - (s.speechDuration + s.pause)) < 1e-6, `Segment ${i} duration invariant failed`);
    running += s.duration;
  }
  assert.ok(Math.abs(running - pb.bufferedDuration) < 1e-6, 'bufferedDuration must equal sum of segment durations');
  const delta = pb.bufferedDuration - origDuration;
  assert.ok(delta > 0.5, `Expected positive duration delta, got ${delta}`);
  assert.ok(Math.abs((segsAfter[2].startTime - origSeg2Start) - delta) < 1e-6, 'Downstream segment startTime must shift by exact delta');
  assert.ok(Math.abs((pb.currentTime - pausedBefore) - delta) < 1e-6, 'Paused playOffset after modified chunk must shift by delta');

  // chunkUpdated and state events emitted with rebuilt AudioBuffer
  assert.equal(updatedEvents.length, 1);
  assert.equal(updatedEvents[0].index, 1);
  assert.equal(updatedEvents[0].text, 'Second sentence fixed.');
  assert.equal(updatedEvents[0].bufferedDuration, pb.bufferedDuration);
  assert.equal(updatedEvents[0].buffer.length, afterPcm.parts[1].length, 'Lazy buffer getter must rebuild AudioBuffer from new PCM16');
  assert.ok(stateEvents.length > stateCountBefore, 'emitState must fire after regenerateChunk');

  // Exported WAV, exportAudio('wav'), and captions reflect spliced audio and updated timestamps
  const wav = pb.wavBlob();
  assert.equal(wav.size, 44 + afterPcm.totalSamples * 2, 'WAV byte size must match spliced totalSamples');
  const expWav = await pb.exportAudio('wav');
  assert.equal(expWav.blob.size, wav.size);
  const srt = pb.exportCaptions('srt').text;
  const vtt = pb.exportCaptions('vtt').text;
  const json = JSON.parse(pb.exportCaptions('json').text);
  assert.ok(srt.includes('Second sentence fixed.'), 'SRT must contain updated sentence text');
  assert.ok(vtt.includes('Second sentence fixed.'), 'VTT must contain updated sentence text');
  assert.ok(Math.abs(json.duration - pb.bufferedDuration) < 1e-6, 'JSON caption duration must match spliced bufferedDuration');
  assert.equal(json.segments[1].text, 'Second sentence fixed.');

  // Resampling during regenerateChunk when worker returns 16 kHz for a 24 kHz take
  customResponder = (msg, reply) => {
    const wav16k = new Float32Array(8000).fill(0.25); // 0.5s at 16 kHz -> 12000 samples at 24 kHz
    queueMicrotask(() => reply({ id: msg.id, type: 'audio', sr: 16000, wav: wav16k, norm: msg.text, ms: 6 }));
  };
  await pb.regenerateChunk(1, { text: 'Resampled sentence.' });
  assert.equal(pb.getPcm16().sampleRate, 24000, 'Locked sampleRate must remain 24 kHz after resampling');
  assert.ok(Math.abs(pb.segments[1].speechDuration - 0.5) < 0.02, 'Resampled speechDuration should stay ~0.5s');

  // Active playback rescheduling via scheduleFrom when playing inside regenerated chunk
  pb.seek(pb.segments[1].startTime);
  pb.resume();
  await flush();
  const nodesBeforeActiveRegen = createdNodes.length;
  const activeNodesBefore = createdNodes.filter(n => !n.stopped);
  customResponder = (msg, reply) => {
    const wav = new Float32Array(12000).fill(0.4);
    queueMicrotask(() => reply({ id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text, ms: 5 }));
  };
  await pb.regenerateChunk(1, { text: 'Active regen.' });
  assert.ok(activeNodesBefore.every(n => n.stopped), 'Previous active Web Audio nodes must be stopped on reschedule');
  assert.ok(createdNodes.length > nodesBeforeActiveRegen, 'New Web Audio nodes must be scheduled via scheduleFrom');
  pb.pause();

  // Error handling: out-of-range index, empty text, overlapping same index, serialized different indices
  await assert.rejects(() => pb.regenerateChunk(-1), /out of range/i);
  await assert.rejects(() => pb.regenerateChunk(99), /out of range/i);
  await assert.rejects(() => pb.regenerateChunk(1.5), /out of range/i);
  await assert.rejects(() => pb.regenerateChunk(1, { text: '   ' }), /cannot be empty/i);

  const pendingReplies = [];
  customResponder = (msg, reply) => {
    pendingReplies.push(() => reply({ id: msg.id, type: 'audio', sr: 24000, wav: new Float32Array(12000).fill(0.3), norm: msg.text, ms: 5 }));
  };
  const pA = pb.regenerateChunk(0, { text: 'First updated.' });
  await assert.rejects(() => pb.regenerateChunk(0, { text: 'Duplicate.' }), /already regenerating/i);
  const pB = pb.regenerateChunk(2, { text: 'Third updated.' });
  await flush();
  assert.equal(pendingReplies.length, 1, 'Concurrent regenerations on different indices must be serialized');
  pendingReplies.shift()();
  await pA;
  await flush();
  assert.equal(pendingReplies.length, 1, 'Second serialized regeneration should start after first completes');
  pendingReplies.shift()();
  await pB;
  assert.equal(pb.segments[0].text, 'First updated.');
  assert.equal(pb.segments[2].text, 'Third updated.');

  // Unbuffered chunk rejection on a partial streaming playback
  const pendingStream = [];
  customResponder = (msg, reply) => {
    pendingStream.push(() => reply({ id: msg.id, type: 'audio', sr: 24000, wav: new Float32Array(12000).fill(0.2), norm: msg.text, ms: 5 }));
  };
  const pbPartial = voice.play('Alpha.\n\nBeta.');
  await flush();
  assert.equal(pendingStream.length, 1);
  pendingStream.shift()();
  await flush();
  assert.equal(pbPartial.bufferedChunks, 1);
  await assert.rejects(() => pbPartial.regenerateChunk(1), /not buffered/i);
  pbPartial.cancel();

  // Disposed voice rejection
  pb.stop();
  await pb.done;
  voice.dispose();
  await assert.rejects(() => pb.regenerateChunk(0), /disposed/i);

  console.log('PASS: Playback.regenerateChunk splicing, timing invariants, resampling, rescheduling, concurrency, and exports');
}

// 8. Studio DOM: per-row regenerate button, aria-busy state, inline edit, export invalidation, and 44px mobile touch targets
{
  const css = rootFile('docs/styles/workspace.css');
  const mobileMediaRules = [...css.matchAll(/@media\s*\(max-width:839px\),\(pointer:coarse\)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/g)]
    .map(m => m[1])
    .join('\n');
  const mobileAction = mobileMediaRules.match(/\.transcript-action\s*\{([^}]*)\}/);
  assert.ok(mobileAction, 'workspace.css must style .transcript-action inside @media (max-width:839px),(pointer:coarse)');
  assert.match(mobileAction[1], /min-width:\s*44px/, 'workspace.css must enforce min-width:44px on .transcript-action for mobile/coarse pointers');
  assert.match(mobileAction[1], /min-height:\s*44px/, 'workspace.css must enforce min-height:44px on .transcript-action for mobile/coarse pointers');

  class MockClassList {
    constructor() { this._set = new Set(); }
    add(...c) { c.forEach(x => this._set.add(x)); }
    remove(...c) { c.forEach(x => this._set.delete(x)); }
    toggle(c, force) {
      if (force === undefined) { if (this._set.has(c)) { this._set.delete(c); return false; } this._set.add(c); return true; }
      if (force) this._set.add(c); else this._set.delete(c);
      return !!force;
    }
    contains(c) { return this._set.has(c); }
  }

  class MockEl {
    constructor(tag, id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.className = '';
      this.classList = new MockClassList();
      this.dataset = {};
      this.attrs = {};
      this.children = [];
      this.hidden = false;
      this.disabled = false;
      this.open = true;
      this.value = '';
      this.title = '';
      this.lang = '';
      this.type = '';
      this.href = '';
      this.download = '';
      this._textContent = '';
      this.listeners = new Map();
    }
    get textContent() { return this._textContent; }
    set textContent(v) { this._textContent = String(v); if (v === '') this.children = []; }
    get lastElementChild() { return this.children[this.children.length - 1] || null; }
    appendChild(child) { this.children.push(child); return child; }
    append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
    remove() {}
    setAttribute(k, v) { this.attrs[k] = String(v); }
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    dispatchEvent(evt) {
      const fn = this['on' + evt.type];
      if (typeof fn === 'function') fn(evt);
      for (const h of this.listeners.get(evt.type) || []) h(evt);
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children) {
          if (sel.startsWith('.') && c.className.split(/\s+/).includes(sel.slice(1))) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    focus() {}
    scrollIntoView() {}
  }

  const els = new Map();
  const reg = (sel, tag, id = '') => { const n = new MockEl(tag, id); els.set(sel, n); return n; };

  const goBtn = reg('#go', 'button', 'go');
  const goIcon = new MockEl('span'); goIcon.className = 'ms'; goBtn.appendChild(goIcon); els.set('#go .ms', goIcon);
  const dlBtn = reg('#dl', 'button', 'dl');
  dlBtn.appendChild(reg('#dlLbl', 'span', 'dlLbl'));
  reg('#exportSplit', 'div', 'exportSplit');
  const exportFmt = reg('#exportFmt', 'select', 'exportFmt'); exportFmt.value = 'wav';
  const devaPreview = reg('#devaPreview', 'div', 'devaPreview'); devaPreview.hidden = true;
  const devaPreviewText = reg('#devaPreviewText', 'p', 'devaPreviewText');
  reg('#devaPreviewLabel', 'span', 'devaPreviewLabel');
  reg('#player', 'div', 'player');
  const toggleBtn = reg('#playerToggle', 'button', 'playerToggle');
  toggleBtn.appendChild(Object.assign(new MockEl('span'), { className: 'ms' }));
  reg('#playerReplay', 'button', 'playerReplay');
  reg('#playerWave', 'm3-wave', 'playerWave');
  reg('#playerScrub', 'input', 'playerScrub');
  reg('#playerTime', 'span', 'playerTime');
  reg('#playerMeta', 'p', 'playerMeta');
  const transcriptEl = reg('#transcript', 'details', 'transcript'); transcriptEl.hidden = true;
  reg('#transcriptCount', 'span', 'transcriptCount');
  const transcriptList = reg('#transcriptList', 'div', 'transcriptList');
  const textEl = reg('#text', 'textarea', 'text'); textEl.value = 'Hello world. Second line.';
  const msgEl = reg('#msg', 'p', 'msg');

  const downloads = [];
  const urlBlobs = new Map();
  const revokedUrls = [];
  let urlSeq = 0;
  const MockURL = {
    createObjectURL(blob) { const u = `blob:regen/${++urlSeq}`; urlBlobs.set(u, blob); return u; },
    revokeObjectURL(u) { revokedUrls.push(u); urlBlobs.delete(u); }
  };

  const sdkEnv = vm.createContext({ URL, Blob, console, location: new URL('https://example.org/') });
  sdkEnv.window = sdkEnv;
  vm.runInContext(rootFile('docs/sakhiya.js'), sdkEnv, { filename: 'docs/sakhiya.js' });

  let regenCalls = [];
  let pendingRegenResolve = null;
  let cancelCount = 0;
  let seekHistory = [];
  let resumeCount = 0;
  let wavVersion = 1;

  const handlers = new Map();
  const pb = {
    playing: false,
    paused: true,
    currentTime: 0,
    duration: 3.0,
    bufferedDuration: 3.0,
    estimatedDuration: 3.0,
    bufferedChunks: 2,
    totalChunks: 2,
    bufferingComplete: true,
    synthesizing: false,
    currentChunkIndex: 0,
    _segs: [
      { index: 0, text: 'Hello world.', norm: 'Hello world.', startTime: 0, endTime: 1.0, duration: 1.2, speechDuration: 1.0, pause: 0.2 },
      { index: 1, text: 'Second line.', norm: 'Second line.', startTime: 1.2, endTime: 2.8, duration: 1.8, speechDuration: 1.6, pause: 0.2 }
    ],
    get segments() { return pb._segs.map(s => ({ ...s })); },
    on(name, fn) { if (!handlers.has(name)) handlers.set(name, []); handlers.get(name).push(fn); return pb; },
    emit(name, payload) { for (const fn of handlers.get(name) || []) fn(payload); },
    stop() { pb.playing = false; },
    cancel() { cancelCount++; pb.playing = false; pb.synthesizing = false; },
    pause() { pb.playing = false; pb.paused = true; },
    resume() { resumeCount++; pb.playing = true; pb.paused = false; },
    seek(sec) { seekHistory.push(sec); pb.currentTime = sec; },
    replay() {},
    wavBlob() { return new Blob([`wav-v${wavVersion}`], { type: 'audio/wav' }); },
    exportCaptions(fmt) {
      const text = sdkEnv.Sakhiya.formatCaptions(pb.segments, fmt);
      const mime = fmt === 'srt' ? 'application/x-subrip;charset=utf-8' : fmt === 'json' ? 'application/json;charset=utf-8' : 'text/vtt;charset=utf-8';
      return { blob: new Blob([text], { type: mime }), text, format: fmt, mimeType: mime, ext: fmt };
    },
    regenerateChunk(index, overrides) {
      regenCalls.push({ index, overrides });
      return new Promise(res => {
        pendingRegenResolve = ({ text, norm, newDuration }) => {
          wavVersion++;
          const seg = pb._segs[index];
          if (text !== undefined) seg.text = text;
          if (norm !== undefined) seg.norm = norm;
          if (newDuration !== undefined) {
            seg.speechDuration = newDuration - seg.pause;
            seg.duration = newDuration;
          }
          let t = 0;
          for (const s of pb._segs) {
            s.startTime = t;
            s.endTime = t + s.speechDuration;
            t += s.duration;
          }
          pb.bufferedDuration = t;
          pb.duration = t;
          const copy = { ...seg };
          pb.emit('chunkUpdated', { index, norm: seg.norm, text: seg.text, bufferedDuration: t, segment: copy });
          res(copy);
        };
      });
    }
  };

  let currentSliders = { speed: 1.2, pause: 0.9 };
  const studioEnv = vm.createContext({
    console, Map, Set, Date, Math, Number, String, Array, Promise, Blob,
    URL: MockURL,
    Event: class { constructor(type) { this.type = type; } },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    document: {
      createElement(tag) {
        const a = new MockEl(tag);
        a.click = () => downloads.push({ href: a.href, download: a.download, blob: urlBlobs.get(a.href) });
        return a;
      },
      body: { appendChild() {} },
      addEventListener() {}
    },
    window: null,
    $: sel => els.get(sel) || null,
    el: (tag, cls, txt) => { const n = new MockEl(tag); n.className = cls || ''; if (txt !== undefined) n.textContent = txt; return n; },
    TIERS: [{ id: 'sakhiya-laya-bi', label: 'Sakhiya Laya Bilingual', lang: 'ne-en', int8_bytes: 1000 }],
    st: { tier: 'sakhiya-laya-bi' },
    playback: null,
    renderTiers: () => {},
    tier: () => studioEnv.TIERS[0],
    htmlLangFor: () => 'en',
    sliderValues: () => ({ ...currentSliders }),
    setBusy: () => {},
    stopPlayback: () => {},
    speak: async () => { studioEnv.playback = pb; },
    Sakhiya: {
      models: { 'sakhiya-laya-bi': { label: 'Sakhiya Laya Bilingual', bytes: 1000 } },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: true }),
      formatCaptions: sdkEnv.Sakhiya.formatCaptions
    },
    SakhiyaHistory: null,
    fmtBytes: b => `${b} B`,
    makeWavFilename: (m, ts) => `sakhiya-${m}-${ts}.wav`
  });
  studioEnv.window = studioEnv;
  studioEnv.addEventListener = () => {};
  vm.runInContext(rootFile('docs/studio.js'), studioEnv, { filename: 'docs/studio.js' });

  await goBtn.onclick();
  pb.emit('chunk', { index: 0, total: 2, norm: 'Hello world.', bufferingComplete: false });
  pb.emit('chunk', { index: 1, total: 2, norm: 'Second line.', bufferingComplete: true });

  const regenBtns = transcriptList.querySelectorAll('.transcript-regen-btn');
  const editBtns = transcriptList.querySelectorAll('.transcript-edit-btn');
  const segBtns = transcriptList.querySelectorAll('.transcript-seg');
  assert.equal(regenBtns.length, 2, 'Each spoken transcript row must render a regenerate button');
  assert.equal(editBtns.length, 2, 'Each spoken transcript row must render an inline edit button');

  // Trigger a WAV download to cache exportUrls['wav']
  await dlBtn.onclick();
  assert.equal(await downloads[0].blob.text(), 'wav-v1');
  const revokedBefore = revokedUrls.length;

  // Click regenerate on row 0
  const regenPromise = regenBtns[0].onclick();
  assert.equal(regenBtns[0].disabled, true, 'Regenerate button must be disabled while synthesizing');
  assert.equal(regenBtns[0].getAttribute('aria-busy'), 'true', 'Regenerate button must set aria-busy="true" while synthesizing');
  assert.equal(editBtns[0].disabled, true, 'Edit button must be disabled while row is regenerating');
  assert.equal(regenCalls.length, 1);
  assert.equal(regenCalls[0].index, 0);
  assert.equal(regenCalls[0].overrides.speed, 1.2);
  assert.equal(regenCalls[0].overrides.pause, 0.9);

  // Complete regeneration making chunk 0 longer (4.2s) and normalized differently
  pendingRegenResolve({ norm: 'Hello pronounced world.', newDuration: 4.2 });
  await regenPromise;

  assert.equal(regenBtns[0].disabled, false, 'Regenerate button must re-enable after completion');
  assert.equal(regenBtns[0].getAttribute('aria-busy'), null, 'aria-busy must be cleared after completion');
  assert.ok(revokedUrls.length > revokedBefore, 'Cached exportUrls must be invalidated after regeneration');
  assert.equal(devaPreview.hidden, false, '#devaPreview should show updated normalized text');
  assert.ok(devaPreviewText.textContent.includes('Hello pronounced world.'), '#devaPreviewText must update with regenerated norm');
  assert.equal(segBtns[1].querySelector('.transcript-time').textContent, '0:04', 'Downstream row timestamp must update in place');
  assert.equal(resumeCount, 1, 'Regenerating a paused row should resume playback from its start time');
  assert.equal(seekHistory[seekHistory.length - 1], 0);

  // Clicking row 1 now seeks to its updated startTime (4.2), not stale 1.2
  segBtns[1].onclick();
  assert.equal(seekHistory[seekHistory.length - 1], 4.2, 'Row click must seek to updated startTime');

  // Re-downloading WAV must serve v2, not stale cached v1
  await dlBtn.onclick();
  assert.equal(await downloads[downloads.length - 1].blob.text(), 'wav-v2');

  // Inline edit row 1: open, Escape cancels, reopen, edit & confirm
  const editForms = transcriptList.querySelectorAll('.transcript-edit-form');
  const editInputs = transcriptList.querySelectorAll('.transcript-edit-input');
  const editSaves = transcriptList.querySelectorAll('.transcript-edit-save');
  assert.equal(editForms[1].hidden, true);
  editBtns[1].onclick();
  assert.equal(editForms[1].hidden, false, 'Clicking edit trigger must reveal inline edit form');
  assert.equal(editInputs[1].value, 'Second line.');
  assert.equal(editBtns[1].getAttribute('aria-expanded'), 'true');

  // Escape closes without regenerating
  editInputs[1].onkeydown({ key: 'Escape', preventDefault() {} });
  assert.equal(editForms[1].hidden, true, 'Escape must close inline edit form');
  assert.equal(regenCalls.length, 1);

  // Reopen, update text, confirm via Save button
  editBtns[1].onclick();
  editInputs[1].value = 'Second line corrected.';
  const editRegenPromise = editSaves[1].onclick();
  assert.equal(regenCalls.length, 2);
  assert.equal(regenCalls[1].index, 1);
  assert.equal(regenCalls[1].overrides.text, 'Second line corrected.');
  pendingRegenResolve({ text: 'Second line corrected.', norm: 'Second line corrected.', newDuration: 2.0 });
  await editRegenPromise;

  assert.equal(cancelCount, 0, 'Inline edit regeneration must not cancel the active take');
  assert.equal(editForms[1].hidden, true, 'Inline edit form must close after regeneration succeeds');
  assert.strictEqual(transcriptList.querySelectorAll('.transcript-seg')[0], segBtns[0], 'Unaffected transcript row DOM node must be preserved');
  assert.equal(segBtns[1].querySelector('.transcript-text').textContent, 'Second line corrected.');
  assert.equal(msgEl.textContent, '');

  // VTT download reflects updated text and shifted timestamps
  exportFmt.value = 'vtt';
  exportFmt.dispatchEvent({ type: 'change' });
  await dlBtn.onclick();
  const vttBody = await downloads[downloads.length - 1].blob.text();
  assert.ok(vttBody.includes('00:00:04.200 -->'), `VTT must reflect shifted timestamp 4.2s, got:\n${vttBody}`);
  assert.ok(vttBody.includes('Second line corrected.'), 'VTT must reflect inline-edited text');

  console.log('PASS: Studio per-row regenerate, aria-busy, inline edit, export invalidation, and 44px mobile touch targets');
}