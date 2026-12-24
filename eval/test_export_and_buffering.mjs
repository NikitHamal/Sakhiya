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
