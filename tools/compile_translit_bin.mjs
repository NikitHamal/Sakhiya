#!/usr/bin/env node
/**
 * Offline compiler for Sakhiya transliterator dictionary assets.
 * Converts docs/translit/lex_ne.tsv -> docs/translit/lex_ne.bin
 * and docs/translit/subword_lm.tsv -> docs/translit/subword_lm.bin.
 *
 * Binary formats (little-endian, 8-byte aligned sections):
 *
 * 1) lex_ne.bin (magic "SLX1", version 1):
 *    Header (16 x uint32 = 64 bytes):
 *      [0]  magic = 0x31584C53 ("SLX1")
 *      [1]  version = 1
 *      [2]  wordCount (N)
 *      [3]  fullCount (Kf)
 *      [4]  nnCount (Kn)
 *      [5]  snapCount (Ks)
 *      [6]  offWordOff       (Uint32Array[N + 1])
 *      [7]  offWordBytes     (Uint8Array[wordBytesLen], followed by pad)
 *      [8]  offWordFreq      (Uint32Array[N])
 *      [9]  offFreqSortedIds (Uint32Array[N], wordIds sorted by UTF-8 bytes)
 *      [10] offFullKeyOff    (Uint32Array[Kf + 1])
 *      [11] offFullKeyBytes  (Uint8Array[fullKeyBytesLen])
 *      [12] offFullBktOff    (Uint32Array[Kf + 1])
 *      [13] offFullWordIds   (Uint32Array[fullIdsLen])
 *      [14] offNnKeyOff      (Uint32Array[Kn + 1])
 *      [15] offNnKeyBytes    (Uint8Array[nnKeyBytesLen])
 *      [16] offNnBktOff      (Uint32Array[Kn + 1])
 *      [17] offNnWordIds     (Uint32Array[nnIdsLen])
 *      [18] offSnapKeyOff    (Uint32Array[Ks + 1])
 *      [19] offSnapKeyBytes  (Uint8Array[snapKeyBytesLen])
 *      [20] offSnapWordIds   (Uint32Array[Ks])
 *      [21] totalBytes
 *    (Header padded to 96 bytes = 24 x uint32)
 *
 * 2) subword_lm.bin (magic "SLM1", version 1):
 *    Header (80 bytes):
 *      byte 0..3:   magic = 0x314D4C53 ("SLM1")
 *      byte 4..7:   version = 1
 *      byte 8..15:  float64 N
 *      byte 16..23: float64 NB
 *      byte 24..31: float64 d
 *      byte 32..35: uint32 sufCount
 *      byte 36..39: uint32 uCount
 *      byte 40..43: uint32 bCount
 *      byte 44..47: uint32 offSufKeyOff   (Uint32Array[sufCount + 1])
 *      byte 48..51: uint32 offSufKeyBytes (Uint8Array)
 *      byte 52..55: uint32 offSufVals     (Float64Array[sufCount])
 *      byte 56..59: uint32 offUKeyOff     (Uint32Array[uCount + 1])
 *      byte 60..63: uint32 offUKeyBytes   (Uint8Array)
 *      byte 64..67: uint32 offUVals       (Float64Array[uCount * 3])
 *      byte 68..71: uint32 offBKeyOff     (Uint32Array[bCount + 1])
 *      byte 72..75: uint32 offBKeyBytes   (Uint8Array)
 *      byte 76..79: uint32 offBVals       (Float64Array[bCount])
 *      byte 80..83: uint32 totalBytes
 *    (Header padded to 88 bytes)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { dkey, hdkey } from '../docs/translit/tlm.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const enc = new TextEncoder();

const align8 = (n) => (n + 7) & ~7;
const nokey = (k) => k.replaceAll('n', '');

function cmpBytes(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    if (d !== 0) return d;
  }
  return a.length - b.length;
}

function packStrings(byteArrays) {
  const off = new Uint32Array(byteArrays.length + 1);
  let total = 0;
  for (let i = 0; i < byteArrays.length; i++) {
    off[i] = total;
    total += byteArrays[i].length;
  }
  off[byteArrays.length] = total;
  const bytes = new Uint8Array(total);
  for (let i = 0; i < byteArrays.length; i++) {
    bytes.set(byteArrays[i], off[i]);
  }
  return { off, bytes };
}

function compileLexicon(tsvPath, binPath) {
  const text = fs.readFileSync(tsvPath, 'utf8');
  const freqMap = new Map();
  const rows = [];
  for (const l of text.split('\n')) {
    const p = l.split('\t');
    if (p.length < 2) continue;
    const c = parseInt(p[1], 10);
    freqMap.set(p[0], c);
    rows.push([p[0], c]);
  }
  rows.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

  const N = rows.length;
  const wordByteList = new Array(N);
  const wordFreq = new Uint32Array(N);
  const fullMap = new Map();
  const nnMap = new Map();
  const snapMap = new Map();

  const push = (m, k, id) => {
    const a = m.get(k);
    if (a) a.push(id);
    else m.set(k, [id]);
  };

  for (let id = 0; id < N; id++) {
    const w = rows[id][0];
    wordByteList[id] = enc.encode(w);
    wordFreq[id] = freqMap.get(w);
    const k = dkey(w);
    push(fullMap, k, id);
    push(nnMap, nokey(k), id);
    const h = hdkey(w);
    if (!snapMap.has(h)) snapMap.set(h, id);
  }

  const wordsPacked = packStrings(wordByteList);

  // Word IDs sorted by UTF-8 byte order for O(log N) freq.get/has.
  // If a duplicate word ever existed, keep the last occurrence (matching Map.set).
  const uniqueIds = [];
  const seenW = new Set();
  for (let id = N - 1; id >= 0; id--) {
    const w = rows[id][0];
    if (!seenW.has(w)) {
      seenW.add(w);
      uniqueIds.push(id);
    }
  }
  uniqueIds.sort((a, b) => cmpBytes(wordByteList[a], wordByteList[b]));
  const freqSortedIds = Uint32Array.from(uniqueIds);

  function packBuckets(bucketMap) {
    const entries = [...bucketMap.entries()].map(([k, ids]) => [enc.encode(k), ids]);
    entries.sort((a, b) => cmpBytes(a[0], b[0]));
    const keysPacked = packStrings(entries.map((e) => e[0]));
    const bktOff = new Uint32Array(entries.length + 1);
    let totalIds = 0;
    for (let i = 0; i < entries.length; i++) {
      bktOff[i] = totalIds;
      totalIds += entries[i][1].length;
    }
    bktOff[entries.length] = totalIds;
    const wordIds = new Uint32Array(totalIds);
    for (let i = 0; i < entries.length; i++) {
      wordIds.set(entries[i][1], bktOff[i]);
    }
    return { count: entries.length, keyOff: keysPacked.off, keyBytes: keysPacked.bytes, bktOff, wordIds };
  }

  const fullP = packBuckets(fullMap);
  const nnP = packBuckets(nnMap);

  const snapEntries = [...snapMap.entries()].map(([k, id]) => [enc.encode(k), id]);
  snapEntries.sort((a, b) => cmpBytes(a[0], b[0]));
  const snapKeysPacked = packStrings(snapEntries.map((e) => e[0]));
  const snapWordIds = Uint32Array.from(snapEntries, (e) => e[1]);

  const sections = [
    wordsPacked.off,
    wordsPacked.bytes,
    wordFreq,
    freqSortedIds,
    fullP.keyOff,
    fullP.keyBytes,
    fullP.bktOff,
    fullP.wordIds,
    nnP.keyOff,
    nnP.keyBytes,
    nnP.bktOff,
    nnP.wordIds,
    snapKeysPacked.off,
    snapKeysPacked.bytes,
    snapWordIds,
  ];

  const HEADER_SIZE = 96; // 24 * 4 bytes, 8-byte aligned
  let cur = HEADER_SIZE;
  const offsets = [];
  for (const s of sections) {
    offsets.push(cur);
    cur = align8(cur + s.byteLength);
  }
  const totalBytes = cur;

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x31584c53, true); // "SLX1"
  dv.setUint32(4, 1, true);          // version 1
  dv.setUint32(8, N, true);
  dv.setUint32(12, fullP.count, true);
  dv.setUint32(16, nnP.count, true);
  dv.setUint32(20, snapEntries.length, true);
  for (let i = 0; i < offsets.length; i++) {
    dv.setUint32(24 + i * 4, offsets[i], true);
  }
  dv.setUint32(24 + offsets.length * 4, totalBytes, true);
  dv.setUint32(24 + (offsets.length + 1) * 4, freqSortedIds.length, true);

  for (let i = 0; i < sections.length; i++) {
    const s = sections[i];
    out.set(new Uint8Array(s.buffer, s.byteOffset, s.byteLength), offsets[i]);
  }

  fs.writeFileSync(binPath, out);
  return { words: N, fullKeys: fullP.count, nnKeys: nnP.count, snapKeys: snapEntries.length, bytes: totalBytes };
}

function compileCompactLM(tsvPath, binPath) {
  const text = fs.readFileSync(tsvPath, 'utf8');
  let N = 0, NB = 0, d = 0;
  const suf = [];
  const uMap = new Map();
  const bMap = new Map();
  let sec = '';

  for (const ln of text.split('\n')) {
    if (!ln) continue;
    if (ln.startsWith('#H')) {
      const p = ln.split('\t');
      N = parseFloat(p[1]);
      NB = parseFloat(p[2]);
      d = parseFloat(p[3]);
      continue;
    }
    if (ln.startsWith('#S')) {
      const p = ln.split('\t');
      suf.push([p[1], parseInt(p[2], 10) / 100]);
      continue;
    }
    if (ln === '#U' || ln === '#B') {
      sec = ln;
      continue;
    }
    const p = ln.split('\t');
    if (sec === '#U') uMap.set(p[0], [parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
    else bMap.set(p[0] + '\t' + p[1], parseFloat(p[2]));
  }
  suf.sort((a, b) => b[0].length - a[0].length);

  const sufKeysPacked = packStrings(suf.map((x) => enc.encode(x[0])));
  const sufVals = Float64Array.from(suf, (x) => x[1]);

  const uEntries = [...uMap.entries()].map(([k, v]) => [enc.encode(k), v]);
  uEntries.sort((a, b) => cmpBytes(a[0], b[0]));
  const uKeysPacked = packStrings(uEntries.map((e) => e[0]));
  const uVals = new Float64Array(uEntries.length * 3);
  for (let i = 0; i < uEntries.length; i++) {
    const v = uEntries[i][1];
    uVals[i * 3] = v[0];
    uVals[i * 3 + 1] = v[1];
    uVals[i * 3 + 2] = v[2];
  }

  const bEntries = [...bMap.entries()].map(([k, v]) => [enc.encode(k), v]);
  bEntries.sort((a, b) => cmpBytes(a[0], b[0]));
  const bKeysPacked = packStrings(bEntries.map((e) => e[0]));
  const bVals = Float64Array.from(bEntries, (e) => e[1]);

  const sections = [
    sufKeysPacked.off,
    sufKeysPacked.bytes,
    sufVals,
    uKeysPacked.off,
    uKeysPacked.bytes,
    uVals,
    bKeysPacked.off,
    bKeysPacked.bytes,
    bVals,
  ];

  const HEADER_SIZE = 88; // 8-byte aligned
  let cur = HEADER_SIZE;
  const offsets = [];
  for (const s of sections) {
    offsets.push(cur);
    cur = align8(cur + s.byteLength);
  }
  const totalBytes = cur;

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x314d4c53, true); // "SLM1"
  dv.setUint32(4, 1, true);          // version 1
  dv.setFloat64(8, N, true);
  dv.setFloat64(16, NB, true);
  dv.setFloat64(24, d, true);
  dv.setUint32(32, suf.length, true);
  dv.setUint32(36, uEntries.length, true);
  dv.setUint32(40, bEntries.length, true);
  for (let i = 0; i < offsets.length; i++) {
    dv.setUint32(44 + i * 4, offsets[i], true);
  }
  dv.setUint32(80, totalBytes, true);

  for (let i = 0; i < sections.length; i++) {
    const s = sections[i];
    out.set(new Uint8Array(s.buffer, s.byteOffset, s.byteLength), offsets[i]);
  }

  fs.writeFileSync(binPath, out);
  return { suf: suf.length, unigrams: uEntries.length, bigrams: bEntries.length, bytes: totalBytes };
}

const translitDir = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.resolve(__dirname, '../docs/translit');

const t0 = performance.now();
const lexInfo = compileLexicon(path.join(translitDir, 'lex_ne.tsv'), path.join(translitDir, 'lex_ne.bin'));
const lmInfo = compileCompactLM(path.join(translitDir, 'subword_lm.tsv'), path.join(translitDir, 'subword_lm.bin'));
const ms = (performance.now() - t0).toFixed(1);

console.log(`Compiled translit binaries in ${ms} ms (${translitDir}):`);
console.log(`  lex_ne.bin:     ${(lexInfo.bytes / 1048576).toFixed(2)} MB (${lexInfo.words} words, ${lexInfo.fullKeys} dkeys, ${lexInfo.nnKeys} nokeys, ${lexInfo.snapKeys} hdkeys)`);
console.log(`  subword_lm.bin: ${(lmInfo.bytes / 1048576).toFixed(2)} MB (${lmInfo.suf} suffixes, ${lmInfo.unigrams} unigrams, ${lmInfo.bigrams} bigrams)`);
