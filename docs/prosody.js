// Per-token prosody controls (tempo, emphasis, pause hierarchy) used by the Sakhiya v2b family.
(function () {
  const SK = window.SK || (window.SK = {});
  const S = a => new Set(a), FUNC = S(["अनि", "अनुसार", "उस", "एक", "का", "कि", "की", "को", "गरेका", "गरेको", "गर्दा", "गर्ने", "छ", "छन्", "छु", "छैन", "छैनन्", "छौ", "त", "तथा", "तल", "त्यो", "थिए", "थिएन", "थियो", "देखि", "द्वारा", "नि", "नै", "पनि", "पो", "बाट", "बारे", "बिच", "बीच", "भए", "भएका", "भएको", "भएपछि", "भने", "भन्दा", "भन्ने", "मध्ये", "मा", "मात्र", "माथि", "मार्फत", "यस", "यो", "र", "रहेका", "रहेको", "लाई", "लागि", "लाग्ने", "ले", "वा", "सँग", "संग", "सम्म", "हुँदा", "हुने", "हुन्", "हुन्छ", "हुन्छन्", "हो"]), FINITE = S(["आयो", "गयो", "गरे", "गर्छ", "गर्छन्", "गर्यो", "छ", "छन्", "छु", "छैन", "छैनन्", "छौ", "थिए", "थियो", "दियो", "पर्छ", "भए", "भनेका", "भन्यो", "भयो", "रहेका", "रहेको", "लियो", "सकिन्छ", "सकिन्छन्", "सक्छ", "हुन्", "हुन्छ", "हुन्छन्", "हो"]), PIVOT = S(["अझ", "केवल", "जबकि", "तथापि", "तर", "तैपनि", "परन्तु", "बरु", "यद्यपि", "सबैभन्दा"]), UP = S(["उकालो", "बढेका", "बढेको", "बढ्दै", "बढ्यो", "वृद्धि", "वृद्धिदर", "सुधार"]), DOWN = S(["ओरालो", "कमी", "गिरावट", "गिरेको", "घटेका", "घटेको", "घट्दै", "घट्यो", "ह्रास"]), NUMW = S(["अठार", "अर्ब", "असी", "आठ", "उन्नाइस", "एक", "एघार", "करोड", "खर्ब", "चार", "चालीस", "चौध", "तीन", "तीस", "तेह्र", "दश", "दशमलव", "दुई", "नब्बे", "नौ", "पचपन्न", "पचास", "पन्ध्र", "पाँच", "पैँतालीस", "पैंतालीस", "बाह्र", "बीस", "लाख", "शून्य", "सत्तरी", "सत्र", "सय", "साठी", "सात", "सोह्र", "हजार"]), UNITS = S(["अर्ब", "करोड", "किलो", "किलोमिटर", "घण्टा", "जना", "डलर", "डिग्री", "प्रतिशत", "महिना", "मिटर", "मिनेट", "मेगावाट", "रुपैया", "रुपैयाँ", "लाख", "वटा", "वर्ष", "सेल्सियस"]), TECH = S(["अनलाइन", "इन्टरनेट", "एआई", "एट", "एप", "ओपन", "कोड", "क्यूआर", "गुगल", "च्याट", "जीपीटी", "जेमिनाई", "टू", "टेन", "डिजिटल", "थ्री", "नाइन", "नियोन", "पोइन्ट", "फाइभ", "फोर", "बैंकिङ", "माइक्रोसफ्ट", "मोडेल", "मोडेलहरू", "मोबाइल", "वर्ल्ड", "वान", "वालेट", "वेब", "सफ्टवेयर", "सिक्स", "सेभेन", "सेयर"]), GREET = S(["अभिवादन", "धन्यवाद", "नमस्कार", "नमस्ते", "शुभकामना", "शुभरात्रि", "शुभरात्री", "स्वागत", "हार्दिक"]), EMPATHY = S(["कठिन", "क्षति", "गम्भीर", "चिन्ता", "चुनौती", "तनाव", "दुःखद", "दुर्घटना", "पीडा", "संकट", "समस्या"]), EXCITE = S(["अद्भुत", "उत्कृष्ट", "उत्साह", "ऐतिहासिक", "क्रान्ति", "खुसी", "गर्व", "चमत्कार", "बधाई", "महत्त्वपूर्ण", "महत्वाकांक्षी", "सफलता"]), WH = S(["कति", "कसरी", "कसलाई", "कसले", "कस्तो", "कहाँ", "कहिले", "किन", "कुन", "के"]), CLAUSE_END = S(["आउँदा", "आउन", "आएर", "खोज्न", "गई", "गरेपछि", "गरेर", "गर्दा", "गर्न", "घटाउन", "चलाउन", "जाँदा", "जान", "दिएर", "दिन", "पुगेर", "पुग्न", "बढाउन", "बनाउन", "बनाएर", "बुझ्न", "भएपछि", "भएर", "भनेर", "राखेर", "राख्न", "लिएर", "लिन", "लेख्न", "सिक्न", "हुँदा", "हेरेर", "हेर्न"]);
  const CHUNK = new Set([...NUMW, ...TECH]);
  const VOW = S(["ʌ", "a", "i", "u", "e", "o", "ɛ", "ɔ", "ʌ̃", "ã", "ĩ", "ũ", "ẽ", "õ", "ɛ̃", "ɔ̃", "ʌ\u0303", "a\u0303", "i\u0303", "u\u0303", "e\u0303", "o\u0303", "ɛ\u0303", "ɔ\u0303"]);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  function H(word, i) {   // FNV-1a over UTF-16 code units, identical to prosody._h
    let h = 2166136261;
    for (let k = 0; k < word.length; k++) { h ^= word.charCodeAt(k); h = Math.imul(h, 16777619) >>> 0; }
    h = (h ^ Number((BigInt(i) * 2654435761n) & 0xFFFFFFFFn)) >>> 0; h = Math.imul(h, 16777619) >>> 0;
    return (h % 20001) / 10000 - 1;
  }
  function planTokens(sym, words, sentIndex) {
    const n = sym.length, dm = new Array(n).fill(1), pa = new Array(n).fill(0), ea = new Array(n).fill(0), nw = words.length;
    const wt = words.map(w => w[0]), nxt = words.map(w => (w[2] < n ? sym[w[2]] : "</s>"));
    const vi = (a, b) => { const o = []; for (let k = a; k < b; k++) if (VOW.has(sym[k])) o.push(k); return o; };
    const inRun = new Array(nw).fill(false), runLast = new Array(nw).fill(false);
    for (let i = 0; i < nw;) {
      if (CHUNK.has(wt[i])) { let j = i; while (j + 1 < nw && CHUNK.has(wt[j + 1]) && nxt[j] === "|") j++; if (j > i) { for (let k = i; k <= j; k++) inRun[k] = true; runLast[j] = true; } i = j + 1; } else i++;
    }
    const lastWord = nw - 1;
    for (let i = 0; i < nw; i++) {
      const [w, a, b] = words[i]; let mult = 1 + 0.045 * H(w, i + 7 * sentIndex), energy = 0;
      const vs = vi(a, b), wlen = Array.from(w).length;
      if (FUNC.has(w) && !inRun[i]) { mult *= 0.82; energy -= 0.14; }
      else if (wlen >= 8) { for (let k = a; k < b; k++) dm[k] *= VOW.has(sym[k]) ? 1.06 : 0.93; }
      else if (wlen >= 7) mult *= 1.02;
      if (inRun[i]) { mult *= runLast[i] ? 1 : 0.90; if (b < n && sym[b] === "|" && !runLast[i]) dm[b] = 0.30; for (const k of vs) pa[k] += runLast[i] ? -0.015 : 0.035; }
      if (GREET.has(w)) { mult *= 1.08; energy += 0.12; for (const k of vs) pa[k] += 0.045; if (i === lastWord) for (let k = Math.max(a, b - 2); k < b; k++) dm[k] *= 1.12; }
      else if (EMPATHY.has(w)) { mult *= 1.06; energy -= 0.12; for (const k of vs) pa[k] -= 0.035; }
      else if (EXCITE.has(w)) { mult *= 1.04; energy += 0.18; for (const k of vs) pa[k] += 0.055; }
      else if (WH.has(w)) { energy += 0.16; for (const k of vs) pa[k] += 0.07; }
      let emph = 0;
      if (PIVOT.has(w)) { emph = 1; if (b < n && sym[b] === "|") dm[b] = 1.35; }
      if (i + 1 < nw && CHUNK.has(w) && UNITS.has(wt[i + 1]) && (runLast[i] || !inRun[i])) emph = Math.max(emph, 0.8);
      if (UNITS.has(w) && i > 0 && CHUNK.has(wt[i - 1])) emph = Math.max(emph, 0.6);
      if (UP.has(w)) { emph = Math.max(emph, 0.9); for (const k of vs) pa[k] += 0.05; }
      if (DOWN.has(w)) { emph = Math.max(emph, 0.9); for (const k of vs) pa[k] -= 0.015; }
      if (emph > 0) { mult *= 1 + 0.10 * emph; energy += 0.26 * emph; for (const k of vs) pa[k] += 0.075 * emph; }
      for (let k = a; k < b; k++) { dm[k] *= mult; ea[k] += energy; }
      if (b < n && sym[b] === ",") for (const k of vs.slice(-2)) pa[k] += 0.05;
      else if (i + 1 < nw && wt[i + 1] === "र" && i + 2 < nw) for (const k of vs.slice(-1)) pa[k] += 0.03;
      else if (CLAUSE_END.has(w) && i + 2 < nw && b < n && sym[b] === "|") { for (const k of vs.slice(-1)) { pa[k] += 0.04; dm[k] *= 1.08; } dm[b] = Math.max(dm[b], 1.40); }
    }
    if (nw) {
      const [w, a, b] = words[nw - 1], endTok = b < n ? sym[b] : "</s>", style = Math.floor((H("end", sentIndex) + 1) * 1.5) % 3, fin = FINITE.has(w), vs = vi(a, b);
      if (endTok === "." || endTok === "</s>" || endTok === "!" || b >= n - 1) {
        if (fin) {
          if (style === 0) for (const k of vs) pa[k] += 0.06; else if (style === 1) for (const k of vs) pa[k] += 0.03;
          else { for (let k = a; k < b; k++) { dm[k] *= 1.08; ea[k] -= 0.10; } for (const k of vs) pa[k] += 0.015; }
          if (nw > 1) { const [w2, a2, b2] = words[nw - 2]; if (!FUNC.has(w2)) { for (const k of vi(a2, b2).slice(0, 2)) pa[k] += 0.025; for (let k = a2; k < b2; k++) ea[k] += 0.08; } }
        } else for (const k of vs.slice(-1)) pa[k] += 0.025;
        for (let k = Math.max(a, b - 3); k < b; k++) dm[k] *= 1.12;
        if (b < n) dm[b] *= 1.35;
        dm[n - 1] *= 1.5;
      } else if (endTok === "?") for (const k of vs.slice(-1)) pa[k] += 0.04;
    }
    for (let k = 0; k < n; k++) { if (sym[k] === "," && dm[k] === 1) dm[k] = 0.92; else if (sym[k] === ";") dm[k] = Math.max(dm[k], 1.12); }
    return { dm: dm.map(v => clamp(v, 0.2, 2)), pa: pa.map(v => clamp(v, -0.10, 0.18)), ea: ea.map(v => clamp(v, -0.4, 0.6)) };
  }
  function sentenceShift(k, n, first, last) {
    const pos = n > 1 ? k / Math.max(1, n - 1) : 0; let off = 0.035 - 0.05 * pos + 0.012 * H("shift", k), rate = 1 + 0.03 * H("rate", k);
    if (first) off += 0.012; if (last && n > 1) { off -= 0.03; rate *= 0.97; }
    return [off, rate];
  }
  function pauseMs(kind, prevWords, k) {
    let b = ({ sent: 250, q: 300, excl: 270, line: 520, para: 900 })[kind] || 250; b *= 1 + 0.12 * H("pause", k);
    if (["sent", "q", "excl"].includes(kind) && prevWords >= 14) b += 70; return b;
  }
  const _ABBR = /(?:^|[\s(\["'“‘])(?:रु|रू|ने\.रु|कि\.मि|वि\.सं|ई\.सं|डा|प्रो|स्व|पं|rs|npr|dr|mr|mrs|ms|prof|sr|jr|st|no|vs)\.$/i;
  function splitLineSents(line) {
    const t = line.trim(), out = []; let st = 0, i = 0;
    while (i < t.length) {
      const c = t[i];
      if (c === "।" || c === "॥" || c === "?" || c === "!") {
        const s = t.slice(st, i + 1).trim(); if (s) out.push(s);
        while (i + 1 < t.length && /\s/.test(t[i + 1])) i++;
        st = i + 1;
      } else if (c === "." && i + 1 < t.length && /\s/.test(t[i + 1]) && !(i > 0 && t[i - 1] === ".") && !_ABBR.test(t.slice(st, i + 1))) {
        const s = t.slice(st, i + 1).trim(); if (s) out.push(s);
        while (i + 1 < t.length && /\s/.test(t[i + 1])) i++;
        st = i + 1;
      }
      i++;
    }
    const tail = t.slice(st).trim(); if (tail) out.push(tail);
    return out;
  }
  function splitText(text) {   // paragraphs -> [[sentence, kind]]
    const paras = [];
    for (const block of String(text).trim().split(/\n\s*\n/)) {
      const sents = [];
      block.split("\n").filter(l => l.trim()).forEach((line, li) => {
        splitLineSents(line).forEach((s, si) => {
          const kind = s.endsWith("?") ? "q" : (s.endsWith("!") ? "excl" : "sent");
          if (li > 0 && si === 0 && sents.length) sents[sents.length - 1][1] = "line";
          sents.push([s, kind]);
        });
      });
      if (sents.length) paras.push(sents);
    }
    return paras;
  }
  function noise(n, seed, lp) {   // deterministic coloured noise (one-pole low-pass)
    const o = new Float32Array(n); let s = seed >>> 0 || 1, y = 0;
    for (let i = 0; i < n; i++) { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; const x = (s / 2147483648) - 1; y += lp * (x - y); o[i] = y; }
    return o;
  }
  function audioContract(sr, evalClean, scope) {
    return {
      schema_version: "audio-contract.v1",
      sample_rate_hz: sr,
      channels: 1,
      amplitude_range: [-1, 1],
      eval_clean: !!evalClean,
      scope: scope || "long_form",
      peak_norm: evalClean ? null : (scope === "chunk" ? 0.90 : 0.89),
      rms_leveling_target: evalClean ? null : (scope === "long_form" ? 0.085 : null),
      room_tone_db: evalClean ? null : (scope === "long_form" ? -62 : null),
      breath_noise: !evalClean && scope === "long_form",
    };
  }
  // long-form assembly: pause hierarchy, breath, room tone, held tails, continuous gain (bypassed when opt.eval_clean is true)
  async function sayLong(tts, text, opt) {
    const o = opt || {}, evalClean = !!o.eval_clean;
    const sr = tts.cfg.sample_rate, paras = splitText(text), pieces = []; let k = 0, gPrev = null, tot = 0;
    for (let pi = 0; pi < paras.length; pi++) for (let si = 0; si < paras[pi].length; si++) {
      const [s, kind] = paras[pi][si], [off, rm] = sentenceShift(si, paras[pi].length, si === 0, si === paras[pi].length - 1);
      const r = await tts.say(s, Object.assign({}, o, { _long: false, eval_clean: evalClean, plan_index: k, rate: (o.rate || 1.12) * rm, pitch_shift: (o.pitch_shift || -0.02) + off }));
      let w = r.wav, a0 = 0, a1 = w.length; let pk0 = 1e-6; for (let i = 0; i < w.length; i++) { const v = Math.abs(w[i]); if (v > pk0) pk0 = v; } const pk = pk0 * 0.01;
      while (a0 < a1 && Math.abs(w[a0]) < pk) a0++; while (a1 > a0 && Math.abs(w[a1 - 1]) < pk) a1--;
      a0 = Math.max(0, a0 - Math.round(0.025 * sr)); a1 = Math.min(w.length, a1 + Math.round(0.09 * sr)); w = w.slice(a0, a1);
      if (!evalClean) {
        let e = 0; for (let i = 0; i < w.length; i++) e += w[i] * w[i]; const rms = Math.sqrt(e / Math.max(1, w.length)) + 1e-9, g = clamp(0.085 / rms, 0.6, 1.6);
        gPrev = gPrev === null ? g : 0.45 * gPrev + 0.55 * g;
        for (let i = 0; i < w.length; i++) w[i] *= gPrev;
      }
      const nf = Math.min(Math.round(0.045 * sr), w.length >> 1), ni = Math.min(Math.round(0.006 * sr), w.length >> 1);
      for (let i = 0; i < nf; i++) w[w.length - 1 - i] *= 0.5 - 0.5 * Math.cos(Math.PI * i / nf); for (let i = 0; i < ni; i++) w[i] *= 0.5 - 0.5 * Math.cos(Math.PI * i / ni);
      pieces.push(w); tot += w.length;
      const lastS = pi === paras.length - 1 && si === paras[pi].length - 1;
      if (!lastS) {
        const para = si === paras[pi].length - 1, gk = para ? "para" : kind, gap = Math.round(pauseMs(gk, s.split(/\s+/).length, k) * (o.pause_scale || 1) * sr / 1000), seg = new Float32Array(gap);
        if (!evalClean && (para || gk === "line" || s.split(/\s+/).length >= 13 || H("br", k) > 0.45)) {
          const bl = Math.round(0.34 * sr), amp = Math.pow(10, (-40 + 3 * H("bl", k)) / 20) * 3.2, nz = noise(bl, 17 + k, 0.35), st = gap - bl - Math.round(0.08 * sr);
          if (st > 0) for (let i = 0; i < bl; i++) { const t = i / bl, env = Math.pow(t < 0.55 ? 0.5 - 0.5 * Math.cos(Math.PI * t / 0.55) : 0.5 + 0.5 * Math.cos(Math.PI * (t - 0.55) / 0.45), 1.5); seg[st + i] += nz[i] * env * amp; }
        }
        pieces.push(seg); tot += gap;
      }
      k++;
    }
    const lead = Math.round(0.12 * sr), tail = Math.round(0.45 * sr), out = new Float32Array(lead + tot + tail); let p = lead;
    for (const w of pieces) { out.set(w, p); p += w.length; }
    if (!evalClean) {
      const rt = noise(out.length, 11, 0.06), ra = Math.pow(10, -62 / 20) * 6; for (let i = 0; i < out.length; i++) out[i] += rt[i] * ra;
      let pkk = 1e-6; for (let i = 0; i < out.length; i++) pkk = Math.max(pkk, Math.abs(out[i])); const sc = 0.89 / pkk; for (let i = 0; i < out.length; i++) out[i] = clamp(out[i] * sc, -1, 1);
    } else {
      for (let i = 0; i < out.length; i++) out[i] = clamp(out[i], -1, 1);
    }
    return { wav: out, sr, norm: text, phones: "", ms: 0, rtf: 0, mel: [], audio_contract: audioContract(sr, evalClean, "long_form") };
  }
  SK.planTokens = planTokens; SK.sentenceShift = sentenceShift; SK.pauseMs = pauseMs; SK.splitText = splitText; SK.sayLong = sayLong; SK.audioContract = audioContract;
})();
