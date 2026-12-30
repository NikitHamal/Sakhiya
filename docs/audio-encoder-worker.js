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

// ---------- PKZIP STORE packaging + slice-by-8 IEEE 802.3 CRC-32 ----------
var ZIP_CHUNK_SIZE = 1024 * 1024; // 1 MB
var IS_LITTLE_ENDIAN = (new Uint8Array(new Uint32Array([1]).buffer)[0] === 1);
var zipCrcTable = null;

function getZipCrcTable() {
  if (zipCrcTable) return zipCrcTable;
  var flat = new Int32Array(2048);
  for (var i = 0; i < 256; i++) {
    var c = i;
    for (var k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    flat[i] = c | 0;
  }
  for (var s = 1; s < 8; s++) {
    var prevOff = (s - 1) * 256;
    var currOff = s * 256;
    for (var j = 0; j < 256; j++) {
      var p = flat[prevOff + j];
      flat[currOff + j] = ((p >>> 8) ^ flat[p & 0xff]) | 0;
    }
  }
  zipCrcTable = flat;
  return zipCrcTable;
}

function crc32Update(crc, bytes) {
  var t = getZipCrcTable();
  var c = crc | 0;
  var i = 0;
  var len = bytes.length;
  if (IS_LITTLE_ENDIAN && bytes instanceof Uint8Array && len >= 16) {
    var align = (4 - (bytes.byteOffset & 3)) & 3;
    while (i < align) {
      c = t[(c ^ bytes[i++]) & 0xff] ^ (c >>> 8);
    }
    var rem = len - i;
    if (rem >= 8) {
      var u32 = new Uint32Array(bytes.buffer, bytes.byteOffset + i, rem >>> 2);
      var u32Limit = u32.length - 1;
      var w = 0;
      while (w < u32Limit) {
        var lo = c ^ u32[w];
        var hi = u32[w + 1];
        c =
          t[1792 + (lo & 0xff)] ^
          t[1536 + ((lo >>> 8) & 0xff)] ^
          t[1280 + ((lo >>> 16) & 0xff)] ^
          t[1024 + (lo >>> 24)] ^
          t[768 + (hi & 0xff)] ^
          t[512 + ((hi >>> 8) & 0xff)] ^
          t[256 + ((hi >>> 16) & 0xff)] ^
          t[hi >>> 24];
        w += 2;
      }
      i += w << 2;
    }
  } else {
    var limit = len - 7;
    while (i < limit) {
      c ^= bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24);
      c =
        t[1792 + (c & 0xff)] ^
        t[1536 + ((c >>> 8) & 0xff)] ^
        t[1280 + ((c >>> 16) & 0xff)] ^
        t[1024 + (c >>> 24)] ^
        t[768 + bytes[i + 4]] ^
        t[512 + bytes[i + 5]] ^
        t[256 + bytes[i + 6]] ^
        t[bytes[i + 7]];
      i += 8;
    }
  }
  while (i < len) {
    c = t[(c ^ bytes[i++]) & 0xff] ^ (c >>> 8);
  }
  return c >>> 0;
}

function crc32(bytes) {
  return (crc32Update(0xffffffff, bytes) ^ 0xffffffff) >>> 0;
}

function encodeUtf8(str) {
  var s = String(str || "");
  if (typeof TextEncoder !== "undefined") {
    return new TextEncoder().encode(s);
  }
  var out = [];
  for (var i = 0; i < s.length; i++) {
    var c = s.charCodeAt(i);
    if (c < 0x80) {
      out.push(c);
    } else if (c < 0x800) {
      out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
    } else if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
      var c2 = s.charCodeAt(++i);
      var cp = 0x10000 + (((c & 0x3ff) << 10) | (c2 & 0x3ff));
      out.push(
        0xf0 | (cp >> 18),
        0x80 | ((cp >> 12) & 0x3f),
        0x80 | ((cp >> 6) & 0x3f),
        0x80 | (cp & 0x3f)
      );
    } else {
      out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
    }
  }
  return new Uint8Array(out);
}

function dosDateTime(ts) {
  var d = ts instanceof Date ? ts : new Date(Number(ts) || Date.now());
  var valid = Number.isFinite(d.getTime()) ? d : new Date();
  var year = Math.max(1980, Math.min(2107, valid.getFullYear()));
  var dosTime =
    ((valid.getHours() & 0x1f) << 11) |
    ((valid.getMinutes() & 0x3f) << 5) |
    ((valid.getSeconds() >> 1) & 0x1f);
  var dosDate =
    (((year - 1980) & 0x7f) << 9) |
    (((valid.getMonth() + 1) & 0x0f) << 5) |
    (valid.getDate() & 0x1f);
  return { dosTime: dosTime, dosDate: dosDate };
}

function isBlobLike(input) {
  return !!(
    input &&
    typeof input === "object" &&
    typeof input.slice === "function" &&
    typeof input.arrayBuffer === "function" &&
    typeof input.size === "number"
  );
}

async function toUint8Array(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input && typeof input.arrayBuffer === "function") {
    return new Uint8Array(await input.arrayBuffer());
  }
  if (typeof input === "string") {
    return encodeUtf8(input);
  }
  throw new Error("Unsupported binary input");
}

async function buildZipBlob(entries, onProgress) {
  var rawList = Array.isArray(entries) ? entries : [];
  var list = [];
  for (var idx = 0; idx < rawList.length; idx++) {
    if (rawList[idx] && rawList[idx].name) list.push(rawList[idx]);
  }
  var total = list.length;
  var localParts = [];
  var centralParts = [];
  var offset = 0;
  var centralSize = 0;

  for (var i = 0; i < total; i++) {
    var entry = list[i];
    var nameBytes = encodeUtf8(entry.name);
    var rawData = entry.data !== undefined ? entry.data : entry.blob;
    var crc;
    var size;
    var payloadPart;

    if (rawData === undefined || rawData === null) {
      payloadPart = new Uint8Array(0);
      size = 0;
      crc = 0;
    } else if (isBlobLike(rawData)) {
      size = rawData.size;
      var running = 0xffffffff;
      for (var pos = 0; pos < size; pos += ZIP_CHUNK_SIZE) {
        var slice = rawData.slice(pos, Math.min(size, pos + ZIP_CHUNK_SIZE));
        var chunkBytes = new Uint8Array(await slice.arrayBuffer());
        running = crc32Update(running, chunkBytes);
      }
      crc = (running ^ 0xffffffff) >>> 0;
      payloadPart = rawData;
    } else {
      var dataBytes = await toUint8Array(rawData);
      size = dataBytes.byteLength;
      crc = crc32(dataBytes);
      payloadPart = dataBytes;
    }

    var dt = dosDateTime(entry.lastModified);
    var localHeader = new ArrayBuffer(30 + nameBytes.length);
    var lv = new DataView(localHeader);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, 0, true);
    lv.setUint16(10, dt.dosTime, true);
    lv.setUint16(12, dt.dosDate, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    new Uint8Array(localHeader, 30).set(nameBytes);

    var centralHeader = new ArrayBuffer(46 + nameBytes.length);
    var cv = new DataView(centralHeader);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, dt.dosTime, true);
    cv.setUint16(14, dt.dosDate, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    new Uint8Array(centralHeader, 46).set(nameBytes);

    localParts.push(localHeader, payloadPart);
    centralParts.push(centralHeader);
    offset += localHeader.byteLength + size;
    centralSize += centralHeader.byteLength;

    if (typeof onProgress === "function") {
      onProgress({ completed: i + 1, total: total });
    }
  }

  var eocd = new ArrayBuffer(22);
  var ev = new DataView(eocd);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, centralParts.length, true);
  ev.setUint16(10, centralParts.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  return new Blob(localParts.concat(centralParts, [eocd]), { type: "application/zip" });
}

self.SakhiyaAudioEncoder = {
  oggCrc: oggCrc,
  makeOpusHead: makeOpusHead,
  makeOpusTags: makeOpusTags,
  muxOggOpus: muxOggOpus,
  resampleLinear: resampleLinear,
  normalizePcm16: normalizePcm16,
  encodeOpus: encodeOpus,
  encodeMp3: encodeMp3,
  crc32: crc32,
  buildZipBlob: buildZipBlob
};

self.onmessage = async function (e) {
  var m = e.data;
  if (!m) return;
  if (m.type === "encode") {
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
    return;
  }
  if (m.type === "zip") {
    try {
      var blob = await buildZipBlob(m.entries, function (progress) {
        self.postMessage({
          id: m.id,
          type: "zip-progress",
          completed: progress.completed,
          total: progress.total
        });
      });
      self.postMessage({ id: m.id, type: "zipped", blob: blob });
    } catch (err) {
      self.postMessage({ id: m.id, type: "error", message: String((err && err.message) || err) });
    }
  }
};
