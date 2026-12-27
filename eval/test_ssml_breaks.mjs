// Comprehensive tests for inline SSML <break time="..." /> parsing, playback, speak, stream,
// export parity, pause-multiplier independence, and Studio editor helpers.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');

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

const CHUNK_SAMPLES = 2400; // 0.1s of non-zero audio at 24000 Hz
class MockWorker {
  postMessage(msg) {
    sent.push(msg);
    if (msg.type === 'cancel') return;
    if (msg.type === 'init') {
      queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
      return;
    }
    if (msg.type === 'speak') {
      assert.doesNotMatch(msg.text, /<break\b/i, `Raw break tag must never reach worker: ${msg.text}`);
      const wav = new Float32Array(CHUNK_SAMPLES).fill(0.4);
      queueMicrotask(() => this.onmessage({
        data: { id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text, phones: 'p', ms: 5 }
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
  location: new URL('https://example.org/'),
  setTimeout: queueMicrotask,
});
env.window = env;
vm.runInContext(source('sakhiya.js'), env, { filename: 'sakhiya.js' });
const { Sakhiya } = env;

// 1. chunkText parsing: s, ms, clamping [0.05, 3.0], leading/trailing/inline/consecutive/malformed
{
  // Plain text unchanged (no breakAfter property)
  const plain = Sakhiya.chunkText('नमस्ते। म सखिया हुँ।');
  assert.equal(plain.length, 2);
  assert.equal('breakAfter' in plain[0], false);
  assert.equal('breakAfter' in plain[1], false);

  // Inline seconds and milliseconds
  const inline = Sakhiya.chunkText('पहिलो वाक्य। <break time="1.5s" /> दोस्रो वाक्य। <break time=\'750ms\' /> तेस्रो।');
  assert.deepEqual(
    Array.from(inline, c => ({ text: c.text, breakAfter: c.breakAfter })),
    [
      { text: 'पहिलो वाक्य।', breakAfter: 1.5 },
      { text: 'दोस्रो वाक्य।', breakAfter: 0.75 },
      { text: 'तेस्रो।', breakAfter: undefined },
    ]
  );

  // Clamping: < 0.05s -> 0.05s, > 3.0s -> 3.0s
  const clamped = Sakhiya.chunkText('A <break time="10ms" /> B <break time="0.01s" /> C <break time="5s" /> D <break time="9000ms" /> E');
  assert.deepEqual(
    Array.from(clamped, c => c.breakAfter),
    [0.05, 0.05, 3.0, 3.0, undefined]
  );

  // Leading break emits silence-only chunk
  const leading = Sakhiya.chunkText('<break time="1.0s" /> नमस्ते।');
  assert.deepEqual(
    Array.from(leading, c => ({ text: c.text, breakAfter: c.breakAfter })),
    [
      { text: '', breakAfter: 1.0 },
      { text: 'नमस्ते।', breakAfter: undefined },
    ]
  );

  // Trailing break attaches to final chunk
  const trailing = Sakhiya.chunkText('नमस्ते। <break time="2.0s" />');
  assert.deepEqual(
    Array.from(trailing, c => ({ text: c.text, breakAfter: c.breakAfter })),
    [{ text: 'नमस्ते।', breakAfter: 2.0 }]
  );

  // Consecutive breaks: first attaches to preceding chunk, second emits silence-only chunk
  const consecutive = Sakhiya.chunkText('A <break time="1.0s" /><break time="0.5s" /> B');
  assert.deepEqual(
    Array.from(consecutive, c => ({ text: c.text, breakAfter: c.breakAfter })),
    [
      { text: 'A', breakAfter: 1.0 },
      { text: '', breakAfter: 0.5 },
      { text: 'B', breakAfter: undefined },
    ]
  );

  // Break-only script
  const breakOnly = Sakhiya.chunkText('<break time="1.5s" />');
  assert.deepEqual(
    Array.from(breakOnly, c => ({ text: c.text, breakAfter: c.breakAfter })),
    [{ text: '', breakAfter: 1.5 }]
  );

  // Malformed break tags ignored safely without splitting or throwing
  const malformed = Sakhiya.chunkText('Hello <break time="abc" /> <break /> <break time="-2s" /> <break time="0s" /> world.');
  assert.equal(malformed.length, 1);
  assert.equal('breakAfter' in malformed[0], false);
  assert.doesNotMatch(malformed[0].text, /<break/i);

  // Malformed-only script produces empty chunk list
  assert.deepEqual(Array.from(Sakhiya.chunkText('<break time="invalid" />')), []);
}

const voice = await Sakhiya.load();

// 2. Exact silence samples in play, speak, and stream (1.5s at 24000 Hz = 36000 zero samples)
{
  const script = 'आजको समाचार। <break time="1.5s" /> बाँकी विवरण।';
  sent.length = 0;

  // voice.play with default pause=1 and with pause=2.5 must produce identical silence for explicit break
  const pb1 = voice.play(script, { pause: 1.0 });
  await flush(); await flush();
  const pcm1 = pb1.getPcm16();
  pb1.cancel();
  await pb1.done;

  const pb2 = voice.play(script, { pause: 2.5 });
  await flush(); await flush();
  const pcm2 = pb2.getPcm16();
  pb2.cancel();
  await pb2.done;

  const expectedTotal = CHUNK_SAMPLES + 36000 + CHUNK_SAMPLES;
  assert.equal(pcm1.totalSamples, expectedTotal, 'play(pause=1.0) must insert exactly 36000 zero samples for 1.5s break');
  assert.equal(pcm2.totalSamples, expectedTotal, 'play(pause=2.5) must NOT multiply explicit <break> duration');
  // Verify the 36000 gap samples are all zero
  for (let i = CHUNK_SAMPLES; i < CHUNK_SAMPLES + 36000; i++) {
    assert.equal(pcm1.pcm16[i], 0, `Expected zero sample at offset ${i}`);
  }
  // Verify WAV blob size matches (44-byte header + 2 bytes per sample)
  const wav1 = pb1.wavBlob();
  assert.equal(wav1.size, 44 + expectedTotal * 2);

  // voice.speak must match voice.play exact sample count and silence
  const spokenRes = await voice.speak(script, { pause: 2.5 });
  assert.equal(spokenRes.samples.length, expectedTotal, 'speak() must produce matching silence duration to play()');
  assert.equal(spokenRes.sampleRate, 24000);
  assert.equal(spokenRes.blob().size, 44 + expectedTotal * 2);
  for (let i = CHUNK_SAMPLES; i < CHUNK_SAMPLES + 36000; i++) {
    assert.equal(spokenRes.samples[i], 0, `speak() expected zero sample at offset ${i}`);
  }

  // voice.stream must also match exact pause duration
  const pieces = [];
  for await (const piece of voice.stream(script, { pause: 2.5 })) pieces.push(piece);
  assert.equal(pieces.length, 2);
  assert.equal(pieces[0].pause, 1.5);
  assert.equal(pieces[0].samples.length, CHUNK_SAMPLES + 36000);
  assert.equal(pieces[1].pause, 0);
  assert.equal(pieces[1].samples.length, CHUNK_SAMPLES);
}

// 3. Global pause slider still scales punctuation/paragraph gaps while keeping explicit <break> exact
{
  const mixed = 'पहिलो वाक्य। दोस्रो वाक्य। <break time="1.0s" /> तेस्रो वाक्य।';
  const pbLow = voice.play(mixed, { pause: 0.5 });
  await flush(); await flush();
  const nLow = pbLow.getPcm16().totalSamples;
  pbLow.cancel();
  await pbLow.done;

  const pbHigh = voice.play(mixed, { pause: 2.0 });
  await flush(); await flush();
  const nHigh = pbHigh.getPcm16().totalSamples;
  pbHigh.cancel();
  await pbHigh.done;

  // Chunk 0 -> 1 gap is punctuation (0.2s * pause), Chunk 1 -> 2 gap is explicit 1.0s (24000 samples)
  assert.equal(nLow, CHUNK_SAMPLES + Math.round(24000 * 0.2 * 0.5) + CHUNK_SAMPLES + 24000 + CHUNK_SAMPLES);
  assert.equal(nHigh, CHUNK_SAMPLES + Math.round(24000 * 0.2 * 2.0) + CHUNK_SAMPLES + 24000 + CHUNK_SAMPLES);
}

// 4. Leading, trailing, consecutive, break-only, and malformed-only scripts in play() and speak()
{
  // Break-only script: no worker call, exact silence, does not hang
  sent.length = 0;
  const breakOnlyPb = voice.play('<break time="1.5s" />');
  await flush(); await flush();
  assert.equal(sent.filter(m => m.type === 'speak').length, 0, 'Break-only script must not call worker');
  assert.equal(breakOnlyPb.getPcm16().totalSamples, 36000);
  for (const node of [...activeNodes]) node.onended();
  await breakOnlyPb.done;
  assert.equal(breakOnlyPb.playing, false);

  const breakOnlySpeak = await voice.speak('<break time="5.0s" />');
  assert.equal(sent.filter(m => m.type === 'speak').length, 0, 'Clamped break-only speak must not call worker');
  assert.equal(breakOnlySpeak.samples.length, 72000, '5.0s break must clamp to 3.0s (72000 samples)');

  // Malformed-only script: resolves cleanly without hanging or throwing
  const malformedPb = voice.play('<break time="bad" />');
  await malformedPb.done;
  assert.equal(malformedPb.getPcm16().totalSamples, 0);

  const malformedSpeak = await voice.speak('<break />');
  assert.equal(malformedSpeak.samples.length, 0);
  assert.equal(malformedSpeak.duration, 0);

  // Leading + trailing + consecutive breaks
  const complexScript = '<break time="500ms" /> नमस्ते। <break time="1s" /><break time="0.5s" /> धन्यवाद। <break time="250ms" />';
  const complexSpeak = await voice.speak(complexScript);
  const complexPb = voice.play(complexScript);
  await flush(); await flush();
  const complexPcm = complexPb.getPcm16();
  complexPb.cancel();
  await complexPb.done;
  const expectedComplex = 12000 + CHUNK_SAMPLES + 24000 + 12000 + CHUNK_SAMPLES + 6000;
  assert.equal(complexSpeak.samples.length, expectedComplex);
  assert.equal(complexPcm.totalSamples, expectedComplex);
}

voice.dispose();

// 5. Bilingual chunk-prosody check: multi-word chunks before <break> do not append "."
//    and mid-sentence prefix duration differs from period-terminated duration (durC1 < durC1Dot)
{
  const path = await import('node:path');
  const { fileURLToPath } = await import('node:url');
  const { hostWorker } = await import('./worker_host.mjs');
  const docsDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'docs');
  const engine = await hostWorker(docsDir, 'sakhiya-laya-bi');

  const chunks = Sakhiya.chunkText('आजको मौसम <break time="300ms" /> एकदमै रमाइलो छ।');
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].text, 'आजको मौसम');
  assert.equal(chunks[0].breakAfter, 0.3);

  const c1 = await engine.speak(chunks[0].text);
  const c1Dot = await engine.speak(chunks[0].text + '।');
  const durC1 = c1.wav.length / c1.sr;
  const durC1Dot = c1Dot.wav.length / c1Dot.sr;
  assert.ok(durC1 < durC1Dot, `Expected mid-sentence prefix durC1 (${durC1.toFixed(3)}s) < durC1Dot (${durC1Dot.toFixed(3)}s)`);
}

console.log('PASS: inline SSML <break> parsing, clamping, play/speak/stream parity, chunk prosody, and edge cases.');
process.exit(0);

