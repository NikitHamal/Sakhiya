/* Sakhiya client-side audio encoder worker.
   Encodes local PCM16 mono audio to Opus (Ogg Opus via WebCodecs AudioEncoder)
   or MP3 (via lazy-loaded lamejs) entirely inside the browser worker.
   Nothing is uploaded. Started lazily by sakhiya.js on compressed export. */
"use strict";

var DEFAULT_MP3_ENCODER_URL = "https://cdn.jsdelivr.net/npm/lamejs@1.2.1/lame.min.js";
var mp3LoadedUrl = null;

// ---------- Ogg CRC-32 (RFC 3533, poly 0x04c11db7, unreflected) ----------
var OGG_CRC_TABLE = new Uint32Array(256);
(function buildOggCrcTable() {
  for (var i = 0; i < 256; i++) {
    var r = i << 24;
    for (var j = 0; j < 8; j++) {
      r = (r & 0x80000000) ? ((r << 1) ^ 0x04c11db7) : (r << 1);
    }
    OGG_CRC_TABLE[i] = r >>> 0;
  }
})();

function oggCrc(bytes) {
  var crc = 0;
  for (var i = 0; i < bytes.length; i++) {
    crc = ((crc << 8) ^ OGG_CRC_TABLE[((crc >>> 24) ^ bytes[i]) & 0xff]) >>> 0;
  }
  return crc;
}

function makeOggPage(headerType, granulePos, serial, seqNo, packets) {
  var lacing = [];
  var payloadLen = 0;
  for (var p = 0; p < packets.length; p++) {
    var pkt = packets[p];
    var len = pkt.byteLength;
    payloadLen += len;
    var n = len;
    while (n >= 255) {
      lacing.push(255);
      n -= 255;
    }
    lacing.push(n);
  }
  var page = new Uint8Array(27 + lacing.length + payloadLen);
  var view = new DataView(page.buffer);
  // Capture pattern "OggS"
  page[0] = 0x4f; page[1] = 0x67; page[2] = 0x67; page[3] = 0x53;
  page[4] = 0; // stream_structure_version
  page[5] = headerType;
  var gran = Math.max(0, Math.floor(granulePos));
  view.setUint32(6, gran >>> 0, true);
  view.setUint32(10, Math.floor(gran / 0x100000000) >>> 0, true);
  view.setUint32(14, serial >>> 0, true);
  view.setUint32(18, seqNo >>> 0, true);
  view.setUint32(22, 0, true); // CRC placeholder
  page[26] = lacing.length;
  for (var i = 0; i < lacing.length; i++) page[27 + i] = lacing[i];
  var off = 27 + lacing.length;
  for (var k = 0; k < packets.length; k++) {
    page.set(packets[k], off);
    off += packets[k].byteLength;
  }
  view.setUint32(22, oggCrc(page), true);
  return page;
}

function makeOpusHead(channels, preSkip, inputSampleRate) {
  var buf = new Uint8Array(19);
  var v = new DataView(buf.buffer);
  var sig = "OpusHead";
  for (var i = 0; i < 8; i++) buf[i] = sig.charCodeAt(i);
  buf[8] = 1; // version
  buf[9] = channels & 0xff;
  v.setUint16(10, preSkip & 0xffff, true);
  v.setUint32(12, inputSampleRate >>> 0, true);
  v.setInt16(16, 0, true); // output gain
  buf[18] = 0; // channel mapping family 0 (mono/stereo)
  return buf;
}

function makeOpusTags(vendor) {
  var enc = new TextEncoder();
  var vendorBytes = enc.encode(vendor || "Sakhiya");
  var buf = new Uint8Array(8 + 4 + vendorBytes.length + 4);
  var v = new DataView(buf.buffer);
  var sig = "OpusTags";
  for (var i = 0; i < 8; i++) buf[i] = sig.charCodeAt(i);
  v.setUint32(8, vendorBytes.length, true);
  buf.set(vendorBytes, 12);
  v.setUint32(12 + vendorBytes.length, 0, true); // 0 user comments
  return buf;
}

function concatBytes(chunks) {
  var total = 0;
  for (var i = 0; i < chunks.length; i++) total += chunks[i].byteLength;
  var out = new Uint8Array(total);
  var off = 0;
  for (var j = 0; j < chunks.length; j++) {
    out.set(chunks[j], off);
    off += chunks[j].byteLength;
  }
  return out;
}

// Mux raw Opus packets into an RFC 7845 Ogg Opus stream.
// packets: Array<{ data: Uint8Array, samples48k: number }>
function muxOggOpus(packets, inputSampleRate, preSkip, totalSamples48k) {
  var serial = 0x53414b48; // "SAKH"
  var pages = [];
  var seqNo = 0;
  var skip = Number.isFinite(preSkip) ? preSkip : 312;

  pages.push(makeOggPage(0x02, 0, serial, seqNo++, [makeOpusHead(1, skip, inputSampleRate)]));
  pages.push(makeOggPage(0x00, 0, serial, seqNo++, [makeOpusTags("Sakhiya Web SDK")]));

  var gran = 0;
  var batch = [];
  var batchSegments = 0;
  for (var i = 0; i < packets.length; i++) {
    var pkt = packets[i];
    var segs = Math.floor(pkt.data.byteLength / 255) + 1;
    if (batch.length > 0 && (batch.length >= 25 || batchSegments + segs > 250)) {
      pages.push(makeOggPage(0x00, gran, serial, seqNo++, batch));
      batch = [];
      batchSegments = 0;
    }
    batch.push(pkt.data);
    batchSegments += segs;
    gran += pkt.samples48k;
  }
  var finalGran = totalSamples48k > 0 ? Math.min(gran, skip + totalSamples48k) : gran;
  if (batch.length > 0) {
    pages.push(makeOggPage(0x04, finalGran, serial, seqNo++, batch));
  } else {
    // Empty EOS page if no packets were produced
    pages.push(makeOggPage(0x04, finalGran, serial, seqNo++, [new Uint8Array(0)]));
  }
  return concatBytes(pages);
}

function pcm16ToFloat32(pcm16) {
  var n = pcm16.length;
  var out = new Float32Array(n);
  for (var i = 0; i < n; i++) out[i] = pcm16[i] / 32768;
  return out;
}

function resampleLinear(f32, srcRate, dstRate) {
  if (srcRate === dstRate || f32.length === 0) return f32;
  var ratio = dstRate / srcRate;
  var outLen = Math.round(f32.length * ratio);
  var out = new Float32Array(outLen);
  var step = srcRate / dstRate;
  var last = f32.length - 1;
  for (var i = 0; i < outLen; i++) {
    var pos = i * step;
    var idx = pos | 0;
    var frac = pos - idx;
    var a = f32[idx];
    var b = idx < last ? f32[idx + 1] : a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

async function encodeOpus(pcm16, sampleRate, bitrate) {
  if (typeof AudioEncoder !== "function" || typeof AudioData !== "function") {
    throw new Error("WebCodecs AudioEncoder is not supported in this browser");
  }
  var targetRate = sampleRate;
  var cfg = { codec: "opus", sampleRate: targetRate, numberOfChannels: 1, bitrate: bitrate || 64000 };
  var support = await AudioEncoder.isConfigSupported(cfg);
  if (!support || !support.supported) {
    targetRate = 48000;
    cfg = { codec: "opus", sampleRate: targetRate, numberOfChannels: 1, bitrate: bitrate || 64000 };
    support = await AudioEncoder.isConfigSupported(cfg);
    if (!support || !support.supported) {
      throw new Error("Opus encoding is not supported in this browser");
    }
  }

  var f32 = pcm16ToFloat32(pcm16);
  if (targetRate !== sampleRate) f32 = resampleLinear(f32, sampleRate, targetRate);

  var packets = [];
  var preSkip = 312;
  var encError = null;
  var encoder = new AudioEncoder({
    output: function (chunk, metadata) {
      var bytes = new Uint8Array(chunk.byteLength);
      chunk.copyTo(bytes);
      if (metadata && metadata.decoderConfig && metadata.decoderConfig.description) {
        var desc = metadata.decoderConfig.description;
        var dv = desc instanceof ArrayBuffer ? new DataView(desc) : new DataView(desc.buffer, desc.byteOffset, desc.byteLength);
        if (dv.byteLength >= 12 && dv.getUint32(0, false) === 0x4f707573 && dv.getUint32(4, false) === 0x48656164) {
          preSkip = dv.getUint16(10, true);
        }
      }
      var durUs = chunk.duration || 20000;
      var samples48k = Math.max(1, Math.round((durUs * 48) / 1000));
      packets.push({ data: bytes, samples48k: samples48k });
    },
    error: function (err) {
      encError = err || new Error("Opus encoder failed");
    }
  });

  encoder.configure(cfg);
  var frameSize = Math.round(targetRate * 0.02); // 20ms frames
  for (var off = 0; off < f32.length; off += frameSize) {
    if (encError) throw encError;
    var end = Math.min(f32.length, off + frameSize);
    var slice = f32.subarray(off, end);
    var timestampUs = Math.round((off / targetRate) * 1e6);
    var audioData = new AudioData({
      format: "f32",
      sampleRate: targetRate,
      numberOfFrames: slice.length,
      numberOfChannels: 1,
      timestamp: timestampUs,
      data: slice
    });
    encoder.encode(audioData);
    audioData.close();
  }
  await encoder.flush();
  encoder.close();
  if (encError) throw encError;

  var totalSamples48k = Math.round(pcm16.length * (48000 / sampleRate));
  var oggBytes = muxOggOpus(packets, sampleRate, preSkip, totalSamples48k);
  return { buffer: oggBytes.buffer, mimeType: "audio/ogg; codecs=opus", ext: "opus" };
}

function ensureMp3Encoder(mp3EncoderUrl) {
  var url = mp3EncoderUrl || DEFAULT_MP3_ENCODER_URL;
  if (self.lamejs && typeof self.lamejs.Mp3Encoder === "function") return;
  if (mp3LoadedUrl !== url) {
    importScripts(url);
    mp3LoadedUrl = url;
  }
  if (!self.lamejs || typeof self.lamejs.Mp3Encoder !== "function") {
    throw new Error("MP3 encoder failed to load");
  }
}

function encodeMp3(pcm16, sampleRate, bitrate, mp3EncoderUrl) {
  ensureMp3Encoder(mp3EncoderUrl);
  var kbps = Math.max(32, Math.min(320, Math.round((bitrate || 128000) / 1000)));
  var encoder = new self.lamejs.Mp3Encoder(1, sampleRate, kbps);
  var blockSize = 1152;
  var outChunks = [];
  for (var i = 0; i < pcm16.length; i += blockSize) {
    var chunk = pcm16.subarray(i, Math.min(pcm16.length, i + blockSize));
    var mp3buf = encoder.encodeBuffer(chunk);
    if (mp3buf && mp3buf.length > 0) outChunks.push(new Uint8Array(mp3buf));
  }
  var flushBuf = encoder.flush();
  if (flushBuf && flushBuf.length > 0) outChunks.push(new Uint8Array(flushBuf));
  var bytes = concatBytes(outChunks);
  return { buffer: bytes.buffer, mimeType: "audio/mpeg", ext: "mp3" };
}

function normalizePcm16(pcm16, targetDb) {
  if (!pcm16 || !pcm16.length) return new Int16Array(0);
  var peak = 0;
  for (var i = 0; i < pcm16.length; i++) {
    var a = pcm16[i] < 0 ? -pcm16[i] : pcm16[i];
    if (a > peak) peak = a;
  }
  if (peak < 32) return new Int16Array(pcm16);
  var db = (typeof targetDb === "number" && isFinite(targetDb)) ? targetDb : -1;
  var targetPeak = 32767 * Math.pow(10, db / 20);
  var gain = targetPeak / peak;
  var out = new Int16Array(pcm16.length);
  for (var j = 0; j < pcm16.length; j++) {
    var scaled = Math.round(pcm16[j] * gain);
    out[j] = scaled < -32768 ? -32768 : scaled > 32767 ? 32767 : scaled;
  }
  return out;
}

self.SakhiyaAudioEncoder = {
  oggCrc: oggCrc,
  makeOpusHead: makeOpusHead,
  makeOpusTags: makeOpusTags,
  muxOggOpus: muxOggOpus,
  resampleLinear: resampleLinear,
  normalizePcm16: normalizePcm16,
  encodeOpus: encodeOpus,
  encodeMp3: encodeMp3
};

self.onmessage = async function (e) {
  var m = e.data;
  if (!m || m.type !== "encode") return;
  try {
    var pcm16 = m.pcm16 instanceof Int16Array ? m.pcm16 : new Int16Array(m.pcm16);
    if (m.normalize) pcm16 = normalizePcm16(pcm16);
    var sampleRate = Number(m.sampleRate) || 24000;
    var res;
    if (m.format === "opus") {
      res = await encodeOpus(pcm16, sampleRate, m.bitrate);
    } else if (m.format === "mp3") {
      res = encodeMp3(pcm16, sampleRate, m.bitrate, m.mp3EncoderUrl);
    } else {
      throw new Error("Unsupported export format: " + m.format);
    }
    self.postMessage({ id: m.id, type: "encoded", buffer: res.buffer, mimeType: res.mimeType, ext: res.ext }, [res.buffer]);
  } catch (err) {
    self.postMessage({ id: m.id, type: "error", message: String((err && err.message) || err) });
  }
};
