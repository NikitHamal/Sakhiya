// Sakhiya front-end in JS: number expansion, Roman->Devanagari (lexicon skeleton snap + Tharu dialect lexicons), Nepali G2P.
// Faithful port of sakhiya/{numbers,translit,g2p}.py (tables come from data/frontend.json).
const SK = {};
const HAL = "्", ANU = "ं", CHAN = "ँ", VIS = "ः", NUK = "़";
const C = {"क":"k","ख":"kʰ","ग":"g","घ":"gʱ","ङ":"ŋ","च":"ts","छ":"tsʰ","ज":"dz","झ":"dzʱ","ञ":"ɲ","ट":"ʈ","ळ":"l","ठ":"ʈʰ","ड":"ɖ","ढ":"ɖʱ","ण":"ɳ","त":"t̪","थ":"t̪ʰ","द":"d̪","ध":"d̪ʱ","न":"n","प":"p","फ":"pʰ","ब":"b","भ":"bʱ","म":"m","य":"j","र":"r","ल":"l","व":"w","श":"ʃ","ष":"ʃ","स":"s","ह":"h"};
const NUKTA = {"ड":"ɽ","ढ":"ɽʱ","ज":"dz","फ":"pʰ","क":"k","ख":"kʰ","ग":"g"};
const IV = {"अ":"ʌ","आ":"a","इ":"i","ई":"i","उ":"u","ऊ":"u","ए":"e","ओ":"o","ऑ":"o"}, IV2 = {"ऐ":["ʌ","i"],"औ":["ʌ","u"],"ऋ":["r","i"]};
const MATRA = {"ा":"a","ि":"i","ी":"i","ु":"u","ू":"u","े":"e","ो":"o","ॉ":"o"}, MATRA2 = {"ै":["ʌ","i"],"ौ":["ʌ","u"],"ृ":["r","i"]};
const NASAL = {"क":"ŋ","ख":"ŋ","ग":"ŋ","घ":"ŋ","च":"n","छ":"n","ज":"n","झ":"n","ट":"n","ठ":"n","ड":"n","ढ":"n","त":"n","थ":"n","द":"n","ध":"n","प":"m","फ":"m","ब":"m","भ":"m"};
// romanisation
const RC = {chh:"छ",ch:"च",kh:"ख",gh:"घ",jh:"झ",th:"थ",dh:"ध",ph:"फ",bh:"भ",sh:"श",k:"क",g:"ग",c:"क",j:"ज",t:"त",d:"द",n:"न",p:"प",b:"ब",m:"म",y:"य",r:"र",l:"ल",w:"व",v:"व",s:"स",h:"ह",f:"फ",z:"ज",q:"क",x:"छ"};
const RV = ["aa","ai","au","ee","ii","oo","uu","a","i","u","e","o"];
const IND = {a:"अ",aa:"आ",i:"इ",ii:"ई",ee:"ई",u:"उ",uu:"ऊ",oo:"ऊ",e:"ए",ai:"ऐ",o:"ओ",au:"औ"}, MAT = {a:"",aa:"ा",i:"ि",ii:"ी",ee:"ी",u:"ु",uu:"ू",oo:"ू",e:"े",ai:"ै",o:"ो",au:"ौ"};
const KEYMAP = {"ʈ":"t̪","ʈʰ":"t̪ʰ","ɖ":"d̪","ɖʱ":"d̪ʱ","ɳ":"n","ŋ":"n","ɲ":"n","ʃ":"s","w":"b","ɽ":"r","ɽʱ":"r","ɔ":"o","ɛ":"e","z":"dz","f":"pʰ"};
const DIG = {"०":0,"१":1,"२":2,"३":3,"४":4,"५":5,"६":6,"७":7,"८":8,"९":9};
let F = null;
SK.load = async (url = "data/frontend.json") => { F = await (await fetch(url)).json(); SK.F = F; return F; };

// ---------- numbers
const BIG = [[1e11,"खर्ब"],[1e9,"अर्ब"],[1e7,"करोड"],[1e5,"लाख"],[1000,"हजार"],[100,"सय"]];
const numWords = n => { if (n < 100) return F.num_u[n]; for (const [v, w] of BIG) if (n >= v) { const q = Math.floor(n / v), r = n % v; return numWords(q) + " " + w + (r ? " " + numWords(r) : ""); } return ""; };
const digitsWords = s => [...s].map(c => F.num_u[+c]).join(" ");
const yearWords = y => numWords(Math.floor(y / 100)) + " सय" + (y % 100 ? " " + numWords(y % 100) : "");
const numTok = t => { t = t.replace(/,/g, ""); if (t.includes(".")) { const [a, b] = t.split("."); return numWords(+(a || 0)) + " दशमलव " + digitsWords(b); } if (t.length > 1 && t[0] === "0") return digitsWords(t); if (t.length > 13) return digitsWords(t); return numWords(+t); };
const NUM = "\\d[\\d,]*(?:\\.\\d+)?";
// Standard Nepali abbreviations, read as words. Mirrors sakhiya/numbers.py _NE_ABBREVS.
const NE_ABBREVS = [["जि\\.\\s*प्र\\.\\s*का\\.","जिल्ला प्रशासन कार्यालय"],["प्रा\\.\\s*डा\\.","प्राध्यापक डाक्टर"],["डा\\.","डाक्टर"],["प्र\\.\\s*म\\.","प्रधानमन्त्री"],
  ["[वब]ि\\.\\s*सं\\.","विक्रम संवत्"],["[ईइ]\\.\\s*सं\\.","ईस्वी संवत्"],["कि\\.\\s*ग्रा\\.","किलोग्राम"],["से\\.\\s*म[िी]\\.","सेन्टिमिटर"],["मि\\.\\s*म[िी]\\.","मिलिमिटर"],
  ["मि\\.\\s*लि\\.","मिलिलिटर"],["नं\\.","नम्बर"],
  ["मे\\.\\s*वा\\.","मेगावाट"],["कि\\.\\s*वा\\.","किलोवाट"],["त्रि\\.\\s*वि\\.","त्रिभुवन विश्वविद्यालय"],["उ\\.\\s*म\\.\\s*न\\.\\s*पा\\.","उपमहानगरपालिका"],["म\\.\\s*न\\.\\s*पा\\.","महानगरपालिका"],["न\\.\\s*पा\\.","नगरपालिका"],
  ["गा\\.\\s*पा\\.","गाउँपालिका"],["प्र\\.\\s*जि\\.\\s*अ\\.","प्रमुख जिल्ला अधिकारी"],["क्र\\.\\s*सं\\.","क्रम संख्या"],["फो\\.\\s*नं\\.","फोन नम्बर"],["मो\\.\\s*नं\\.","मोबाइल नम्बर"]].map(([p, w]) => [new RegExp("(^|[^\\u0900-\\u097F])" + p + "(?!\\.)", "g"), w]);
const ordinalWord = (n, sfx) => { const w = numTok(n), c = w.charCodeAt(w.length - 1); return (c >= 0x915 && c <= 0x939) ? w + "\u094C" + (sfx.includes("ँ") ? "\u0901" : "\u0902") : w + sfx; };   // २६औँ -> छब्बिसौँ
function expandNumbersOnly(text) {
  let t = text.replace(/[०-९]/g, c => DIG[c]).replace(/₹\s*(?=\d)/g, "रु ");
  t = t.replace(/(^|[^\d.:])(\d{1,2})ः([0-5]\d)(?!\d)/g, "$1$2:$3").replace(/(^|[^\d.:])(\d{1,2})\.([0-5]\d)(?=\s*बजे(?![\u0900-\u0963\u0966-\u097F]))/g, "$1$2:$3");   // ९ः३०, ९.३० बजे
  // Read a leading sign before punctuation is discarded. Leave dates, ranges and phone separators intact.
  t = t.replace(/(^|[\s(=:])[-−]\s*(?=\d)/g, "$1माइनस ");
  const units = { "km/h": "किलोमिटर प्रति घण्टा", "m/s": "मिटर प्रति सेकेन्ड", mg: "मिलिग्राम", g: "ग्राम", kg: "किलोग्राम", "µg": "माइक्रोग्राम", "μg": "माइक्रोग्राम", mcg: "माइक्रोग्राम", ml: "मिलिलिटर", l: "लिटर", cm: "सेन्टिमिटर", mm: "मिलिमिटर", tb: "टिबी", gb: "जिबी", mb: "एमबी", kb: "केबी", ghz: "गिगाहर्ज", mhz: "मेगाहर्ज", khz: "किलोहर्ज", hz: "हर्ज" };
  t = t.replace(/(\d[\d,]*(?:\.\d+)?)\s*(km\/h|m\/s|ghz|mhz|khz|hz|mg|kg|[µμ]g|mcg|ml|cm|mm|tb|gb|mb|kb|g|l)\b/gi, (_, n, unit) => numTok(n) + " " + units[unit.toLowerCase()]);
  for (const [re, w] of NE_ABBREVS) t = t.replace(re, (m, p) => p + w);
  t = t.replace(/(^|[\s(+\-])\.(\d+)/g, "$10.$2");
  t = t.replace(/\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b/g, (m, y, mo, d) => (mo >= 1 && mo <= 12 && d >= 1 && d <= 32) ? `${numWords(+y)} साल ${F.months[mo - 1]} ${numWords(+d)} गते` : m);
  // 8:30 / 8:30 बजे / 8:30 baje -> "आठ बजेर तिस मिनेट" (a following बजे/baje is absorbed, never doubled)
  t = t.replace(/\b(\d{1,2}):(\d{2})\b(?:\s*(?:बजे(?![\u0900-\u0963\u0966-\u097F])|baje\b))?/gi, (m, h, mi) => +mi ? `${numWords(+h)} बजेर ${numWords(+mi)} मिनेट` : `${numWords(+h)} बजे`);
  // currency before the number; रु/रू must start a word (मानिसहरू ५ is not "five rupees")
  t = t.replace(new RegExp(`(^|[^\\u0900-\\u097FA-Za-z])ने\\.\\s*(?:रु|रू)\\.?\\s*(${NUM})`, "g"), (m, p, n) => p + numTok(n) + " नेपाली रुपैयाँ");
  t = t.replace(new RegExp(`(^|[^\\u0900-\\u097FA-Za-z])(?:रु\\.?|रू\\.?|Rs\\.?|NPR)\\s*(${NUM})`, "g"), (m, p, n) => p + numTok(n) + " रुपैयाँ");
  t = t.replace(new RegExp(`(${NUM})\\s*(?:रु|रू)\\.?(?![\\u0900-\\u097F])`, "g"), (m, n) => numTok(n) + " रुपैयाँ");
  t = t.replace(new RegExp(`\\$\\s*(${NUM})`, "g"), (m, n) => numTok(n) + " डलर");
  // Nepali mobile numbers are read digit by digit
  t = t.replace(/(^|\D)(9[678]\d{8})(?!\d)/g, (m, p, n) => p + digitsWords(n));
  t = t.replace(/\+\s*(\d{1,4})(?=[\s\-]|$)/g, (m, n) => digitsWords(n));
  t = t.replace(/(^|\D)(0\d{1,2})[-\s]?(\d{6,8})(?!\d)/g, (m, p, a, b) => p + digitsWords(a) + ", " + digitsWords(b));
  // years 1100-1999 the way people say them: सन् १९९० -> उन्नाइस सय नब्बे
  t = t.replace(/(सन्\s*)(1[1-9]\d\d)(?!\d)/g, (m, p, y) => p + yearWords(+y));
  t = t.replace(/(^|\D)(1[1-9]\d\d)(?=\s*(?:साल|ई\.|मा(?![\u0900-\u097F])|को\s+दशक))/g, (m, p, y) => p + yearWords(+y));
  t = t.replace(new RegExp(`(${NUM})\\s*%`, "g"), (m, n) => numTok(n) + " प्रतिशत");
  t = t.replace(new RegExp(`(${NUM})\\s*(?:कि\\.?\\s*मि\\.?|किमी(?![\\u0900-\\u097F])|km\\b)`, "g"), (m, n) => numTok(n) + " किलोमिटर");
  t = t.replace(new RegExp(`(${NUM})\\s*(?:°\\s*[Cc]|℃)`, "g"), (m, n) => numTok(n) + " डिग्री सेल्सियस");
  t = t.replace(new RegExp(`(${NUM})\\s*(?:°\\s*[Ff]|℉)`, "g"), (m, n) => numTok(n) + " डिग्री फरेनहाइट");
  t = t.replace(new RegExp(`(${NUM})\\s*°`, "g"), (m, n) => numTok(n) + " डिग्री");
  // ordinals: २६औँ / २६औं -> छब्बिसौँ
  t = t.replace(/(\d[\d,]*)\s*(औँ|औं)/g, (m, n, sfx) => ordinalWord(n, sfx));
  // ranges: २८-३० -> अट्ठाइस देखि तिस
  t = t.replace(/(^|[^\d/\-.,:])([1-9]\d{0,3})\s*[-–]\s*([1-9]\d{0,3})(?![\d/\-])/g, (m, p, a, b) => p + numTok(a) + " देखि " + numTok(b));
  return t.replace(new RegExp(NUM, "g"), m => numTok(m.replace(/,+$/, "")));
}
function expandNumbers(text) {
  return expandNumbersOnly(text)
    .replace(/\bA\.I\.(?!\w)/gi, "ए आई")
    .replace(/\bOpenAI\b/gi, "ओपनएआई")
    .replace(/\bAI(?:'s|s)\b/g, "ए आईज")
    .replace(/\b([A-Z]{2,5})\b/g, (m, a) => [...a.toLowerCase()].map(c => F.letters[c]).join(" "));
}

// ---------- roman -> devanagari
function rtok(r) { r = r.toLowerCase(); const out = []; let i = 0; while (i < r.length) { let hit = false; for (const L of [3, 2, 1]) { const s = r.substr(i, L); if ((L === 3 && s === "chh") || (L <= 2 && (s in RC || RV.includes(s))) || (L === 1 && (s in RC || RV.includes(s)))) { out.push(s); i += L; hit = true; break; } } if (!hit) i++; } return out; }
function romanKey(r) {
  const toks = rtok(r.replace(/~/g, "")), k = [];
  toks.forEach((t, idx) => {
    if (t in RC) { const ph = C[RC[t]]; k.push(KEYMAP[ph] || ph); }
    else if (["i","ii","ee"].includes(t)) k.push("i"); else if (["u","uu","oo"].includes(t)) k.push("u");
    else if (t === "au") k.push("au"); else if (t === "e") k.push("e"); else if (t === "ai") k.push("ai"); else if (t === "o") k.push("o");
    else if ((t === "a" || t === "aa") && (idx === 0 || idx === toks.length - 1)) k.push("a");
  });
  return k.join(" ");
}
function rules(r) { let out = "", pc = false; for (const t of rtok(r)) { if (t in RC) { if (pc) out += HAL; out += RC[t]; pc = true; } else { out += pc ? MAT[t] : IND[t]; pc = false; } } return out; }
function tharu(lang) { return { thr: "thr_dangaura", thr_dangaura: "thr_dangaura", thr_rana: "thr_rana", thr_chitwania: "thr_chitwania", thr_chit: "thr_chitwania" }[lang]; }
function lookup(w, k, t) { if (t) { const h = F.thr[t].exact[w] || F.thr[t].key[k]; if (h) return h; } if (F.direct[w]) return F.direct[w]; return k ? F.ne[k] : undefined; }
function romanToDeva(word, lang = "ne") {
  if (/[\u0900-\u097F]/.test(word)) return word;
  const hasTilde = word.includes("~"), t = tharu(lang), w = word.toLowerCase().replace(/[^a-z]/g, ""), k = romanKey(w);
  const split = () => { for (const sf of Object.keys(F.sfx).sort((a, b) => b.length - a.length)) if (w.endsWith(sf) && w.length - sf.length >= 2) { const st = w.slice(0, -sf.length); let h = lookup(st, romanKey(st), t); if (h) { if (hasTilde && word.slice(0, -sf.length).includes("~") && !h.endsWith("ँ")) h += "ँ"; return h + F.sfx[sf]; } } };
  let out = (t ? (F.thr[t].exact[w] || F.thr[t].exact[word.toLowerCase()] || split() || lookup(w, k, t)) : (lookup(w, k, t) || split())) || rules(w);
  if (hasTilde && !out.includes("ँ") && !out.includes("ं")) out += "ँ";
  return out;
}

// ---------- G2P
function parse(w) {
  const out = []; let i = 0; const n = w.length;
  const nasalize = () => {
    for (let k = out.length - 1; k >= 0; k--) if ("VS".includes(out[k][1])) {
      const ph = out[k][0] === "ʌ?" ? "ʌ" : out[k][0];
      out[k] = [ph.endsWith("̃") ? ph : ph + "̃", "V"];
      if (["i","u","ĩ","ũ"].includes(ph) && k >= 1 && "VS".includes(out[k - 1][1])) {
        const p0 = out[k - 1][0] === "ʌ?" ? "ʌ" : out[k - 1][0];
        if (["ʌ","a","o","e"].includes(p0)) out[k - 1] = [p0 + "̃", "V"];
      }
      return;
    }
  };
  while (i < n) {
    const ch = w[i];
    if (ch in C) {
      let ph = C[ch]; if (w[i + 1] === NUK) { ph = NUKTA[ch] || ph; i++; }
      out.push([ph, "C"]); i++;
      if (w[i] === HAL) i++;
      else if (w[i] in MATRA) { out.push([MATRA[w[i]], "V"]); i++; }
      else if (w[i] in MATRA2) { MATRA2[w[i]].forEach(p => out.push([p, "V"])); i++; }
      else out.push(["ʌ?", "S"]);
    } else if (ch in IV) {
      const vPh = IV[ch];
      if (i > 0 && out.length && out[out.length - 1][1] === "V" && out[out.length - 1][0].replace("̃", "") === vPh) out.push([vPh === "a" ? "|" : "j", "C"]);
      out.push([vPh, "V"]); i++;
    }
    else if (ch in IV2) {
      let seq = IV2[ch];
      if ((ch === "औ" || ch === "ऐ") && out.length && out[out.length - 1][1] === "V" && ["a", "ã"].includes(out[out.length - 1][0])) seq = seq.slice(1);
      seq.forEach(p => out.push([p, p === "r" ? "C" : "V"])); i++;
    }
    else if (ch === CHAN) { nasalize(); i++; }
    else if (ch === ANU) { const nx = w[i + 1] || ""; if (nx in NASAL) { if (out.length && out[out.length - 1][1] === "S") out[out.length - 1] = ["ʌ", "V"]; out.push([NASAL[nx], "C"]); } else nasalize(); i++; }
    else if (ch === "ॐ") { out.push(["o", "V"], ["m", "C"]); i++; }
    else if (ch === VIS) { if (out.length && out[out.length - 1][1] === "S") out[out.length - 1] = ["ʌ", "V"]; out.push(["h", "C"]); i++; }
    else i++;
  }
  return out;
}
const KEEP_FINAL = new Set(["आज","गत","विगत","अर्क","सतर्क","बाट","सँग","संग","तल","तर","तिर","जब","तब","अब","अझ","वर","पर","सुख","दुख","दुःख","बाहिर","भित्र","हेर","गर","भन","सुन","पढ","लेख","राख","छैन","होइन","सय","समय","निर्णय","प्राय","समुदाय","उपाय","बिहान","सकल","रुन","पख","साँझपख","विषय","परिचय","आशय","हृदय","महोदय","न्याय","अध्याय","खान","जान","लिन","हुन","रहन","नदिन","आउन","पाउन","गाउन","लाउन","धाउन","छाउन","गरेर","भनेर","हेरेर","आएर","गएर","खाएर","लिएर","दिएर","बसेर","सुनेर","पढेर"]);
const G2P_LEX = {
  "काठमाडौँ":["k","a","ʈʰ","m","a","ɖ","ʌ̃","ũ"],"काठमाडौं":["k","a","ʈʰ","m","a","ɖ","ʌ̃","ũ"],"माछापुच्छ्रे":["m","a","tsʰ","a","p","u","ts","tsʰ","r","e"],"साँझपख":["s","ã","dzʱ","ʌ","p","ʌ","kʰ","ʌ"],"सुनजस्तै":["s","u","n","dz","ʌ","s","t̪","ʌ","i"],"तहले":["t̪","ʌ","h","ʌ","l","e"],"चम्किरहेको":["ts","ʌ","m","k","i","r","ʌ","h","e","k","o"],"खेतबारीमा":["kʰ","e","t̪","b","a","r","i","m","a"],"थामिएपछि":["t̪ʰ","a","m","i","e","p","ʌ","tsʰ","i"],"पहाडको":["p","ʌ","h","a","ɖ","k","o"],"टुप्पोबाट":["ʈ","u","p","o","b","a","ʈ","ʌ"],"प्रयोगकर्ता":["p","r","ʌ","j","o","g","k","ʌ","r","t̪","a"],"एप्लिकेसन":["e","p","l","i","k","e","s","ʌ","n"],"मोबाइल":["m","o","b","a","i","l"],"वृद्धि":["b","r","i","d̪","d̪ʱ","i"],"वृद्ध":["b","r","i","d̪","d̪ʱ","ʌ"],"बृहत":["b","r","i","h","ʌ","t̪"],"बृहत्":["b","r","i","h","ʌ","t̪"],"कृत्रिम":["k","r","i","t̪","r","i","m"],"हजार":["h","ʌ","dz","a","r"],
  "मोडेल":["m","o","ɖ","e","l"],"कोड":["k","o","ɖ"],"ओपन":["o","p","ʌ","n"],"पोइन्ट":["p","o","i","n","ʈ"],"अनलाइन":["ʌ","n","l","a","i","n"],"वालेट":["w","a","l","e","ʈ"],"सेयर":["s","e","j","ʌ","r"],"शेयर":["ʃ","e","j","ʌ","r"],"बजार":["b","ʌ","dz","a","r"],"कारोबार":["k","a","r","o","b","a","r"],"करिब":["k","ʌ","r","i","b"],"गिरावट":["g","i","r","a","w","ʌ","ʈ"],"समेत":["s","ʌ","m","e","t̪"],"उतारचढाव":["u","t̪","a","r","ts","ʌ","ɖʱ","a","w"],"अनुसार":["ʌ","n","u","s","a","r"],"डलर":["ɖ","ʌ","l","ʌ","r"],"अर्थात":["ʌ","r","t̪ʰ","a","t̪"],"अर्थात्":["ʌ","r","t̪ʰ","a","t̪"],"हरेक":["h","ʌ","r","e","k"],"दिन":["d̪","i","n"],"दैनिक":["d̪","ʌ","i","n","i","k"],"जीवन":["dz","i","w","ʌ","n"],"प्रभाव":["p","r","ʌ","bʱ","a","w"],
  "भएका":["bʱ","ʌ","e","k","a"],"भएको":["bʱ","ʌ","e","k","o"],"भएकी":["bʱ","ʌ","e","k","i"],"भइरहेको":["bʱ","ʌ","i","r","ʌ","h","e","k","o"],"भइरहेका":["bʱ","ʌ","i","r","ʌ","h","e","k","a"],"भइरहेकी":["bʱ","ʌ","i","r","ʌ","h","e","k","i"],"लिइरहेको":["l","i","j","i","r","ʌ","h","e","k","o"],"दिइरहेको":["d̪","i","j","i","r","ʌ","h","e","k","o"],
  "मामकाः":["m","a","m","ʌ","k","a","h"],"युयुत्सवः":["j","u","j","u","t̪","s","ʌ","w","ʌ","h"],"प्रायः":["p","r","a","j","ʌ","h"],"क्रमशः":["k","r","ʌ","m","ʌ","ʃ","ʌ","h"],"अतः":["ʌ","t̪","ʌ","h"],"दुःख":["d̪","u","h","kʰ","ʌ"],
  "च्याटजिपिटी":["ts","j","a","ʈ","dz","i","p","i","ʈ","i"],"जीपीटी":["dz","i","p","i","ʈ","i"],"एन्थ्रोपिक":["e","n","t̪ʰ","r","o","p","i","k"],"एन्थ्रोपिकको":["e","n","t̪ʰ","r","o","p","i","k","k","o"],
  "तपाईं":["t̪","ʌ","p","a","ĩ"],"तपाईंको":["t̪","ʌ","p","a","ĩ","k","o"],"तपाईंलाई":["t̪","ʌ","p","a","ĩ","l","a","i"],"तपाईंले":["t̪","ʌ","p","a","ĩ","l","e"],
  "चौध":["ts","ʌ","u","d̪ʱ","ʌ"],"सत्र":["s","ʌ","t̪","r","ʌ"],"तर्क":["t̪","ʌ","r","k","ʌ"],"सम्पर्क":["s","ʌ","m","p","ʌ","r","k","ʌ"],
  "छब्बीस":["tsʰ","ʌ","b","b","i","s"],"छब्बिस":["tsʰ","ʌ","b","b","i","s"],"पन्ध्र":["p","ʌ","n","d̪ʱ","r","ʌ"],"आएका":["a","j","e","k","a"],"झरना":["dzʱ","ʌ","r","n","a"],"झरनाको":["dzʱ","ʌ","r","n","a","k","o"],"शिविर":["ʃ","i","b","i","r"],"बचा":["b","ʌ","ts","a"],"बच्चा":["b","ʌ","ts","ts","a"],"वाह":["w","a"],"आआफ्नो":["a","|","a","pʰ","n","o"],"आआफ्ना":["a","|","a","pʰ","n","a"],"आआफ्नै":["a","|","a","pʰ","n","ʌ","i"],"राजधानी":["r","a","dz","d̪ʱ","a","n","i"],
  "प्रधानमन्त्री":["p","r","ʌ","d̪ʱ","a","n","m","ʌ","n","t̪","r","i"],"सगरमाथा":["s","ʌ","g","ʌ","r","m","a","t̪ʰ","a"],"सुदूरपश्चिम":["s","u","d̪","u","r","p","ʌ","ʃ","ts","i","m"],
  "लगभग":["l","ʌ","g","bʱ","ʌ","g"],"फुटबल":["pʰ","u","ʈ","b","ʌ","l"],"इन्टरनेट":["i","n","ʈ","ʌ","r","n","e","ʈ"],"बसपार्क":["b","ʌ","s","p","a","r","k"],
  "वेबसाइट":["w","e","b","s","a","i","ʈ"],"रेलवे":["r","e","l","w","e"],"देवराज":["d̪","e","w","r","a","dz"],"डडेलधुरा":["ɖ","ʌ","ɖ","e","l","d̪ʱ","u","r","a"],
  "सिलसिला":["s","i","l","s","i","l","a"],"कोबोर्ड":["k","o","b","o","r","ɖ"],"किचकवध":["k","i","ts","ʌ","k","w","ʌ","d̪ʱ"],"सुरतगढ":["s","u","r","ʌ","t̪","g","ʌ","ɖʱ"],
  "किमडाँडा":["k","i","m","ɖ","ã","ɖ","a"],"अर्घाखाँची":["ʌ","r","gʱ","a","kʰ","ã","ts","i"],"फिल्मसम्बन्धि":["pʰ","i","l","m","s","ʌ","m","b","ʌ","n","d̪ʱ","i"],"फ्रान्स":["pʰ","r","a","n","s"],"एण्ड":["e","n","ɖ"],
  "एकदम":["e","k","d̪","ʌ","m"],"कलकल":["k","ʌ","l","k","ʌ","l"],"चिरबिर":["ts","i","r","b","i","r"],"किनमेल":["k","i","n","m","e","l"],"फलफूल":["pʰ","ʌ","l","pʰ","u","l"],
  "कागजात":["k","a","g","dz","a","t̪"],"जनसंख्या":["dz","ʌ","n","s","ʌ","ŋ","kʰ","j","a"],"तापक्रम":["t̪","a","p","k","r","ʌ","m"],"अधिकतम":["ʌ","d̪ʱ","i","k","t̪","ʌ","m"],
  "अठहत्तर":["ʌ","ʈʰ","h","ʌ","t̪","t̪","ʌ","r"],"नेक्स्टजेन":["n","e","k","s","ʈ","dz","e","n"],
  "कति":["k","ʌ","t̪","i"],"कत्ति":["k","ʌ","t̪","t̪","i"],"पकै":["p","ʌ","k","ʌ","i"],"पक्कै":["p","ʌ","k","k","ʌ","i"],
  "चिटिक्क":["ts","i","ʈ","i","k","k","ʌ"],"ठ्ठयाक्कै":["ʈʰ","ʈʰ","j","a","k","k","ʌ","i"],"ठ्याक्कै":["ʈʰ","j","a","k","k","ʌ","i"],
  "सक्कली":["s","ʌ","k","k","ʌ","l","i"],"अड्डा":["ʌ","ɖ","ɖ","a"],"अड्डाका":["ʌ","ɖ","ɖ","a","k","a"],"छक्क":["tsʰ","ʌ","k","k","ʌ"],
  "सफा":["s","ʌ","pʰ","a"],"चिसो":["ts","i","s","o"],"सास":["s","a","s"],"शान्ति":["ʃ","a","n","t̪","i"],"छाता":["tsʰ","a","t̪","a"],
  "प्रविधि":["p","r","ʌ","b","i","d̪ʱ","i"],"अर्थतन्त्र":["ʌ","r","t̪ʰ","ʌ","t̪","ʌ","n","t̪","r","ʌ"],
  "अन्तर्राष्ट्रिय":["ʌ","n","t̪","ʌ","r","r","a","ʃ","ʈ","r","i","j","ʌ"],"प्रतिशत":["p","r","ʌ","t̪","i","ʃ","ʌ","t̪"],"प्रतिशतले":["p","r","ʌ","t̪","i","ʃ","ʌ","t̪","l","e"],
  "डिजिटल":["ɖ","i","dz","i","ʈ","ʌ","l"],"सफ्टवेयर":["s","ʌ","pʰ","ʈ","w","e","j","ʌ","r"],"कम्प्युटर":["k","ʌ","m","p","j","u","ʈ","ʌ","r"],
  "वेब":["w","e","b"],"वर्ल्ड":["w","ʌ","r","l","ɖ"],"वाचक":["w","a","ts","ʌ","k"],"विश्व":["w","i","ʃ","w","ʌ"],"विश्वभर":["w","i","ʃ","w","ʌ","bʱ","ʌ","r"],
  "विशेष":["w","i","ʃ","e","ʃ"],"विकास":["w","i","k","a","s"],"व्यवसाय":["w","j","ʌ","w","ʌ","s","a","j"],"व्यवसायमा":["w","j","ʌ","w","ʌ","s","a","j","m","a"],
  "संवेदनशील":["s","ʌ̃","w","e","d̪","ʌ","n","ʃ","i","l"],"बुद्धिमत्ता":["b","u","d̪","d̪ʱ","i","m","ʌ","t̪","t̪","a"],"उल्लेखनीय":["u","l","l","e","kʰ","ʌ","n","i","j","ʌ"],
  "गर्नेछौँ":["g","ʌ","r","n","e","tsʰ","ʌ̃","ũ"],"गर्नेछौं":["g","ʌ","r","n","e","tsʰ","ʌ̃","ũ"],"लागौँ":["l","a","g","ʌ̃","ũ"],"लागौं":["l","a","g","ʌ̃","ũ"],
  "चलौँ":["ts","ʌ","l","ʌ̃","ũ"],"चलौं":["ts","ʌ","l","ʌ̃","ũ"],"पाँचौँ":["p","ã","ts","ʌ̃","ũ"],"अर्बौँ":["ʌ","r","b","ʌ̃","ũ"],"ल्याउँदै":["l","j","ã","ũ","d̪","ʌ","i"],
  "अनुसन्धानात्मक":["ʌ","n","u","s","ʌ","n","d̪ʱ","a","n","a","t̪","m","ʌ","k"],"प्रयोगकर्ताको":["p","r","ʌ","j","o","g","k","ʌ","r","t̪","a","k","o"],
  "लगानीकर्ताहरूको":["l","ʌ","g","a","n","i","k","ʌ","r","t̪","a","h","ʌ","r","u","k","o"],"त्रैमासिकमा":["t̪","r","ʌ","i","m","a","s","i","k","m","a"],
  "उपलब्धिहरू":["u","p","ʌ","l","ʌ","b","d̪ʱ","i","h","ʌ","r","u"],"विश्लेषकहरूका":["w","i","ʃ","l","e","ʃ","ʌ","k","h","ʌ","r","u","k","a"],
  "पूर्वाधारमा":["p","u","r","w","a","d̪ʱ","a","r","m","a"],"नवीनतम":["n","ʌ","w","i","n","t̪","ʌ","m"],"प्राविधिक":["p","r","a","w","i","d̪ʱ","i","k"],
  "विस्तृत":["w","i","s","t̪","r","i","t̪"],"सुरक्षित":["s","u","r","ʌ","k","ʃ","i","t̪"],"संस्करणहरू":["s","ʌ̃","s","k","ʌ","r","ʌ","ɳ","h","ʌ","r","u"],
  "जेमिनाई":["dz","e","m","i","n","a","i"],"फोर":["pʰ","o","r"],"नियोन":["n","i","j","o","n"],"जिपिटी":["dz","i","p","i","ʈ","i"],
  "सिक्स":["s","i","k","s"],"टु":["ʈ","u"],
  "एआई":["e","a","i"],"एआईका":["e","a","i","k","a"],"एआईको":["e","a","i","k","o"],
  "एआईले":["e","a","i","l","e"],"एआईमा":["e","a","i","m","a"],"एआईलाई":["e","a","i","l","a","i"],
  "एआईबाट":["e","a","i","b","a","ʈ","ʌ"],"एआईसँग":["e","a","i","s","ʌ̃","g","ʌ"],"एआईहरू":["e","a","i","h","ʌ","r","u"],
  "ओपनएआई":["o","p","ʌ","n","|","e","a","i"],"ओपनएआईले":["o","p","ʌ","n","|","e","a","i","l","e"],
  "ओपनएआईको":["o","p","ʌ","n","|","e","a","i","k","o"],"क्यारेक्टरएआई":["k","j","a","r","e","k","ʈ","ʌ","r","|","e","a","i"],
  "गत":["g","ʌ","t̪","ʌ"],"विगत":["b","i","g","ʌ","t̪","ʌ"],
  "गजेट":["g","j","a","dz","e","ʈ"],"ग्याजेट":["g","j","a","dz","e","ʈ"],"ग्याजेटको":["g","j","a","dz","e","ʈ","k","o"],
  "सीईओ":["s","i","|","i","|","o"],"आईओएस":["a","i","|","o","|","e","s"],"भिपिएन":["bʱ","i","p","i","e","n"],
  "एलएलएम":["e","l","|","e","l","|","e","m"],"एलएलएमको":["e","l","|","e","l","|","e","m","k","o"],
  "एमएल":["e","m","|","e","l"],"एमएलले":["e","m","|","e","l","l","e"],
  "एसएसडी":["e","s","|","e","s","|","ɖ","i"],"एसएसडीबाट":["e","s","|","e","s","|","ɖ","i","b","a","ʈ","ʌ"],
  "एफसीसी":["e","pʰ","|","s","i","|","s","i"],"एफसीसीले":["e","pʰ","|","s","i","|","s","i","l","e"],
  "एपिआई":["e","p","i","a","i"],"सिपियु":["s","i","p","i","j","u"],
  "स्टारमाइन्ड":["s","ʈ","a","r","m","a","i","n","ɖ"],"स्टारलिङ्क":["s","ʈ","a","r","l","i","ŋ","k"],"स्टारलिङ्कसँग":["s","ʈ","a","r","l","i","ŋ","k","s","ʌ̃","g","ʌ"],
  "स्पेसएक्स":["s","p","e","s","e","k","s"],"स्पेसएक्सलाई":["s","p","e","s","e","k","s","l","a","i"],
  "एनभिडिया":["e","n","bʱ","i","ɖ","i","j","a"],"एनभिडियाको":["e","n","bʱ","i","ɖ","i","j","a","k","o"],"एनभिडियाले":["e","n","bʱ","i","ɖ","i","j","a","l","e"],
  "कमब्याक":["k","ʌ","m","b","j","a","k"],"कमब्याकसँगै":["k","ʌ","m","b","j","a","k","s","ʌ̃","g","ʌ","i"],
  "क्लड":["k","l","ʌ","ɖ"],"सिप":["ʃ","i","p"],"लन्च":["l","ʌ","n","ts"],"हेल्थ":["h","e","l","t̪ʰ"],"प्रिज्म":["p","r","i","dz","m"],
  "न्युयोर्क":["n","j","u","j","o","r","k"],"न्युयोर्कले":["n","j","u","j","o","r","k","l","e"],
  "वालमार्ट":["w","a","l","m","a","r","ʈ"],"वालमार्टले":["w","a","l","m","a","r","ʈ","l","e"],
  "अनामनगर":["ʌ","n","a","m","n","ʌ","g","ʌ","r"],"अनामनगरमा":["ʌ","n","a","m","n","ʌ","g","ʌ","r","m","a"],
  "रोलआउट":["r","o","l","a","u","ʈ"],"इयरबड्स":["i","j","ʌ","r","b","ʌ","ɖ","s"],"फायरफक्स":["pʰ","a","j","ʌ","r","pʰ","ʌ","k","s"],
  "च्याटबट":["ts","j","a","ʈ","b","ʌ","ʈ"],"फिनसेन":["pʰ","i","n","s","e","n"],"फिनसेनका":["pʰ","i","n","s","e","n","k","a"],
  "सरकार":["s","ʌ","r","k","a","r"],"सरकारले":["s","ʌ","r","k","a","r","l","e"],
  "सरोकारवाला":["s","ʌ","r","o","k","a","r","w","a","l","a"],"सरोकारवालासँग":["s","ʌ","r","o","k","a","r","w","a","l","a","s","ʌ̃","g","ʌ"],
  "छलफल":["tsʰ","ʌ","l","pʰ","ʌ","l"],"छोटकरीमा":["tsʰ","o","ʈ","k","ʌ","r","i","m","a"],
  "बालबालिकाको":["b","a","l","b","a","l","i","k","a","k","o"],"दक्षिणपूर्वी":["d̪","ʌ","k","ʃ","i","ɳ","p","u","r","w","i"],
  "शुक्रबार":["ʃ","u","k","r","ʌ","b","a","r"],"शनिबार":["ʃ","ʌ","n","i","b","a","r"],"बिहीबार":["b","i","h","i","b","a","r"],
  "भटमास":["bʱ","ʌ","ʈ","m","a","s"],"कमजोर":["k","ʌ","m","dz","o","r"],"मजबुत":["m","ʌ","dz","b","u","t̪"],"मजबूत":["m","ʌ","dz","b","u","t̪"]
};
const LOAN_NO_SCHWA = new Set(["टेक्स्ट","टेस्ट","पोस्ट","स्पीच","फास्ट","लिस्ट","कन्टेन्ट","प्रिन्ट","ब्रान्ड","वर्ल्ड","फिल्म","इन्टेलिजेन्स","एम्बुलेन्स","जेम्स","फ्रान्स","पार्क","बसपार्क","मार्क","क्लर्क","नेटवर्क","वर्क","शार्क","वार्ड","कार्ड","बोर्ड","एण्ड","सरपंच","लन्च","हेल्थ","प्रिज्म","भिपिएन","न्युयोर्क","वालमार्ट","सेल्फ","इयरबड्स","सोर्स"]), LOAN_FINAL_CL = ["क्स्ट","स्ट","स्ड","स्क","स्प","क्स","ल्ड","र्ल्ड","न्ड","न्ट","क्ट","न्स","ल्म","म्स","र्ड","र्क","र्ट","न्च","ल्थ","ज्म","फ्ट","ल्फ","ड्स","र्स","न्ज","र्च","ल्भ","र्भ","न्क","ङ्क"];
const NEG_VERBS_EN = new Set(["भएन","गएन","आएन","पाएन","दिएन","लिएन","थिएन","खाएन","छोडेन","मानेन","जानेन","सकेन","बुझेन","देखेन","भेटेन"]);
// Generalised Nepali negative past '-ेन/-एन' (चलेन, लागेन, गरेन, बिग्रेन; आएन, धोएन) -> spoken '-ena'. Mirrors sakhiya/g2p.py _is_neg_en_verb.
const NEG_EN_EXCEPT = new Set(["हुसेन","हुस्सेन","फिनसेन","लेनदेन","सेभेन","इलेभेन","हेलेन","एलेन","स्टिफेन","स्टेफेन","इथेन","मेथेन","प्रोपेन","ब्युटेन","हाइड्रोजेन","अक्सिजेन","नाइट्रोजेन","कार्बोहाइड्रेन","बायोजेन","जापानीजेन","ग्लुटेन","किचेन","चिकेन","टोकेन","ओपेन","हाइफेन","स्क्रिनसेन","सिडेन","स्विडेन","डेनमार्कसेन","मसेन","जोसेन","हायडेन","युक्रेन","हुक्रेन"]);
const NEG_EN_RE = /^(.*?)([\u0915-\u0939\u0958-\u095F](?:\u094D[\u0915-\u0939\u0958-\u095F])*)\u0947\u0928$/;
function isNegEnVerb(w) {
  if (!w || NEG_EN_EXCEPT.has(w) || w.length < 3) return false;
  if (NEG_VERBS_EN.has(w) || w.endsWith("\u090F\u0928")) return true;
  const m = NEG_EN_RE.exec(w);
  return !!(m && /[\u0905-\u0914\u0915-\u0939\u0958-\u095F]/.test(m[1]) && NEG_EN_STEMS.has(m[1] + m[2]));   // names/loans (भीमसेन, क्याप्टेन) stay '-en'
}
// verb stems (stem+ेको/ेर/्नु/्छ/्यो/... attested in the 110k lexicon): identical copy of sakhiya/data/neg_en_stems.txt
const NEG_EN_STEMS = new Set("अँगाल अंगाल अट अड अपनाउनुपर अर्जाप अल्झ अहिल आइपर आइपुग आइरह आइलाग आइसक आईपुग आईरह आउन आउनुपर आफ आम आय उकास उक्लिरह उखेल उचाल उछिन उठ उठिन उठ्नुपर उड उडिरह उतार उत्र उन उफार उफ्र उब्ज उभिनुपर उमाल उम्र उरुग्व उसिन एनिम एमाल ओकल ओगट ओढ ओर्ल ओसार कट कस काँप काट काढ काभ्र काम किट किन किन्नुपर कुँद कुट कुद कुर कोतर कोर कोरल खन खप खस खसाल खाइरह खान खानुपर खिच खुल खुवाउनुपर खेद खेप खेल खेलाईन खेलिन खेलिरह खेलिसक खेल्नुपर खोक खोज खोजिरह खोज्नुपर खोप खोल खोल्नुपर खोस गइरह गइसक गत गन गय गर गररिह गराइरह गराउनुपर गरिदिनुपर गरिन गरिनुपर गरिरह गरिसक गरिसक्नुपर गरीरह गर्न गर्नसक गर्नुपर गर्नुहुन गर्नैपर गल गाँस गाउँल गाउनुपर गाड गाभ गार गाल गास गिर गुजर गुड गुम गैरह गोताम गोर्ख घट घटाइन घटाउनुपर घस घिमिर घुम घुमिरह घुल घुस घेर घोक घोच घोट घोल चड चढ चम्क चर चर्क चल चलाइरह चलाईरह चलाउनुपर चलिरह चाख चाट चाल चालिस चाह चाहार चिन चिनाउनुपर चिम्ल चिर चुँड चुक चुन चुम चुस चोर च्यात च्याप छर छर्क छल छाड छाड्नुपर छान छाप छाम छिचोल छिन छिर छुट छेक छेड छोड छोड्नुपर छोप छोप्नुपर छ्याप जनाइसक जन्म जप जम जल जाँच जाइन जाग जान जानुपर जानुहुन जित जितिसक जिम्बाब्व जिम्बाव जीत जुट जुध जुर जोड जोड्नुपर जोत जोर झर झार झिक झुक झेल टर टल्क टाँग टाँस टार टाल टिक टिप टुट टेक टोक ठग ठहर ठाकर ठान ठोक डढ डस डाँफ डाक डुब डुल ढल ढल्क ढाक ढाल ढाल्नुपर ढोग तर ताक तात तान ताप तार तिर तिर्नुपर तोक तोड त्याग थप थाक थाप थाम थाल थालिसक थिच थुन थुपार थेच थोपर दगुर दल दाँज दिइन दिइरह दिइसक दिन दिनुपर दिनुहुन दुख देख देखाइसक देखापर देखिन देखिरह दौड दौडिरह धकेल धन धान धिक्कार धेर नकार नखुल नखेल नखोल नगन नगर नघट नचल नचाह नचिन नछाड नछोड नजम नजान नझुक नतिर नदेख नपर नपाक नपार नपुग नफाल नफुल नबढ नबन नबस नबुझ नबोल नभन नमान नमार नमिल नरह नराख नर्व नलाग नलेख नसक नसर नसुन नसोच नहार नहेर नाँच नाघ नाच नाचिन नाचिरह नाप निकाल निक्ल निखार निफन निभ नियाल निल निस्क नुपर पक्र पखाल पगाल पग्ल पच पछार पछ्याउनुपर पठाइन पड पढ पढिन पढिरह पढिसक पढेलेख पढ्नुपर पर परिरह परिसक पर्ख पर्खनुपर पर्खाइरह पर्खिरह पर्नसक पल्ट पस पहिल पाँड पाइरह पाइसक पाउन पाउनुपर पाउनुहुन पाक पाण्ड पार पाराग्व पारिरह पाल पिंध पिट पिन पिस पुकार पुग पुगिसक पुग्नुपर पुछ पुज पुर पूज पोख पोत पोल फर्क फर्कनुपर फल फस फाट फाल फिट फिर फुक फुट फुल फूल फेर फेरिरह फेर्नुपर फैल फोर फ्याँक फ्याक बग बगिरह बच बज बटुल बड बढ बढाइरह बढाउनुपर बढिरह बढ्नुपर बदल बदल्नुपर बन बनाइन बनाइरह बनाइसक बनाउनुपर बनिरह बनिसक बन्नुपर बल बस बसाल बसिरह बस्नुपर बाँच बाँचिरह बाँच्नुपर बाँड बाँध बाच बाज बाट बाड बाध बार बाल बास बिक बिगार बिग्र बित बिताइरह बितिसक बिथोल बियोन्स बिर्स बिह बुझ बुझाउनुपर बुझ्नुपर बुन बेच बेच्नुपर बेर बेहोर बेहोर्नुपर बोक बोक्नुपर बोल बोलिन बोल्नुपर ब्युँझ भइरह भइरहन भइसक भइहाल भईरह भईसक भन भनिन भन्नुपर भय भर भाँच भाग भिज भिड भिर भुट भुल भेट भैरह भैसक भोग भोगिरह भोग्नुपर मथ मध्य मन मनपर मनिन मर माग माझ मान मानिन मानिनुपर मानिस मान्छ मान्नुपर मार माल मास मिच मिल मिल्नुपर मुछ मेट मोड मोर मोल याइरह रख रगड रच रह रहन रहनुपर रहिरह रहिरहन रहिसक राख राख्नुपर रुच रेट रेलव रोक रोक्नुपर रोज रोप लखेट लग लगाउनुपर लड लडिरह लड्नुपर लाग लागिपर लागिरह लागिसक लाग्न लाग्नुपर लामखुट्ट लामिछान लिइरह लिइसक लिन लिनुपर लिप लिय लुक लुट लेख लेखिन लेखिरह लेख्नुपर लैजानुपर ल्याउनुपर वन वस व्यहोर सक सकिन सकिरह सक्नुपर सक्नुहुन सड समात समाल समेट समेट्नुपर सम्झ सम्झनुपर सम्हाल सर सराप सह साँच साट सान सार सिक सिक्नुपर सिस सुक सुत सुतिरह सुधार सुन सुम्प सेक सोच सोध सोध्नुपर सोस सोहोर स्विकार स्वीकार हट हटाउनुपर हडप हर हराइसक हाँस हान हामफाल हार हाल हिँड हिँडिरह हिँड्न हिँड्नुपर हिंड हिड हुन हुनथाल हुनपुग हुनसक हुनुपर हुनुहुन हुनेगर हुनैपर हुर्क हेर हेरिरह हेर्नुपर".split(" "));
function keepFinalSchwa(w, u, idx, nsyl) {
  if (w && KEEP_FINAL.has(w)) return true;
  if (w && (LOAN_NO_SCHWA.has(w) || LOAN_FINAL_CL.some(s => w.endsWith(s)))) return false;
  if (nsyl === 1) return true;
  if (idx >= 2 && u[idx - 1][1] === "C" && u[idx - 2][1] === "C") return true;
  if (!w) return false;
  if (w.endsWith("छ") || ["बाट","सँग","संग","तिर","तल","बाहिर","भित्र","ीय","प्रिय","ष्ट्रिय","लय","दय","शय","पख"].some(s => w.endsWith(s))) return true;
  if (w.length >= 3 && (["उन","एर","ेर","दैन","छैन","हैन","होइन","िएन","एनन्"].some(s => w.endsWith(s)) || isNegEnVerb(w))) return true;
  return false;
}
function resolve(u, w = "") {
  const nsyl = u.filter(x => "VS".includes(x[1])).length, res = [];
  u.forEach(([ph, k], idx) => {
    if (k !== "S") { res.push(ph); return; }
    const last = u.slice(idx + 1).every(x => x[1] === "C") && idx === u.length - 1;
    if (!last || keepFinalSchwa(w, u, idx, nsyl)) res.push("ʌ");
  });
  return res;
}
function honorificGlide(ph) { const out = []; ph.forEach((p, i) => { if (p === "e" && i >= 3 && ph[i - 3] === "u" && ph[i - 2] === "bʱ" && ph[i - 1] === "ʌ") out.push("j"); out.push(p); }); return out; }
function wordCore(w) { const ph = resolve(parse(w), w); return w.includes("नुभ") ? honorificGlide(ph) : ph; }
const HEAVY_SFX = new Set(["हरूसहित","हरुसहित","सहित","मार्फत","अनुसार","अन्तर्गत","विरुद्ध","सम्बन्धी","लगायत","बाट","बाटै"]);
const EXTRA_SFX = ["भन्दा","मार्फत","अन्तर्गत","लगायत","पालिका","शाला","वाला","करी","नगर","पुर","गढ","कोट","चोक","टोल","बजार","ग्राम","बार"];
const NUM_FOLLOWERS = ["प्रतिशत","जना","बजे","लाख","हजार","करोड","अर्ब","खर्ब","सय","महिना","वर्ष","दिन","हप्ता","साता","घण्टा","मिनेट","सेकेन्ड","वटा","पटक","चोटि","तारिख","तारीख","गते","दशमलव","पोइन्ट","डिग्री","जिबी","मेगाबाइट","किलोमिटर","मिटर","रुपैयाँ","डलर","देश","राज्य"];
const ACRO_MAP = {
  "एन":["e","n"],"आर":["a","r"],"एफ":["e","pʰ"],"एल":["e","l"],
  "एम":["e","m"],"एस":["e","s"],"एच":["e","ts"],"एक्स":["e","k","s"],
  "वाई":["w","a","i"],"वाइ":["w","a","i"],"क्यू":["k","j","u"],"क्यु":["k","j","u"],
  "जी":["dz","i"],"जि":["dz","i"],"सी":["s","i"],"सि":["s","i"],
  "डी":["ɖ","i"],"डि":["ɖ","i"],"पी":["p","i"],"पि":["p","i"],
  "टी":["ʈ","i"],"टि":["ʈ","i"],"भी":["bʱ","i"],"भि":["bʱ","i"],
  "बी":["b","i"],"बि":["b","i"],"के":["k","e"],"जे":["dz","e"],
  "यू":["j","u"],"यु":["j","u"],"ओ":["o"],"आई":["a","i"],"आइ":["a","i"],
  "ई":["i"],"इ":["i"],"ए":["e"],"जेड":["dz","e","ɖ"]
};
const ACRO_KEYS = Object.keys(ACRO_MAP).sort((a, b) => b.length - a.length);
const ACRO_UNAMBIG = new Set(["एन","आर","एफ","एल","एम","एस","एच","एक्स","वाई","वाइ","क्यू","क्यु","जी","सी","डी","पी","टी","भी","यू","आई","जेड"]);
function splitAcronymWord(w) {
  const toks = []; let i = 0;
  while (i < w.length) {
    const hit = ACRO_KEYS.find(k => w.startsWith(k, i));
    if (!hit) return null;
    toks.push(hit); i += hit.length;
  }
  if (toks.length < 2 || toks.filter(t => ACRO_UNAMBIG.has(t)).length < 2) return null;
  const out = [];
  toks.forEach((t, j) => { if (j > 0) out.push("|"); out.push(...ACRO_MAP[t]); });
  return out;
}
// ---- Sentence-context pronunciation (mirror of sakhiya/g2p.py context_phones), applied per standalone token ----
// दिन is the noun "day" (din) and the infinitive "to give" (dina, like लिन/जान/खान). Default noun; infinitive only on clear cues.
const DIN_NOUN_PREV = new Set(`शून्य एक दुई तीन चार पाँच छ सात आठ नौ दश दस केही धेरै थोरै कति यो त्यो यस त्यस उक्त सोही यही त्यही जुन कुन
हरेक प्रत्येक सबै कुनै अर्को पहिलो दोस्रो तेस्रो चौथो अन्तिम आज भोलि हिजो पर्सि पूरा पुरा पूरै आधा शुभ राम्रो नराम्रो खराब
लामो छोटो विशेष ऐतिहासिक सुनौलो कालो दिन रात बिदा विश्व राष्ट्रिय अन्तर्राष्ट्रिय`.split(/\s+/));
const DIN_INF_NEXT = ["माग","लाग्","लागे","सक्","सकिन्छ","सकेन","सकेको","सकिने","सकिँदैन","सकिएन","चाह","थाल","खोज","मिल्","मिलेन","मान्","माने","हुँदैन","हुन्न","नहुने","नपर","नसक","नचाह","नमान","नमिल","आग्रह","अनुरोध","निर्देशन","आदेश","अनुमति","इन्कार","अस्वीकार","तयार","बाध्य","जरुरी","आवश्यक","सिफारिस","सहमत","हिचकिच","भने","भन्यो","भन्नु","भनें","पर्छ","पर्‍यो","पर्यो","पर्ने","पर्दछ","पर्दैन","पर्थ्यो","पर्नेछ"];
const CONJ = new Set(["र","वा","तथा","अनि","अथवा"]), BARE_FINAL_SCHWA = new Set(["एघार","अठार"]);
const isInfinitive = w => !!w && (w.endsWith("्न") || w.endsWith("उन") || ["लिन","जान","खान","हुन","रहन","नदिन"].includes(w));
function dinIsInfinitive(prev = "", nxt = "", prev2 = "", nxt2 = "") {
  if (DIN_NOUN_PREV.has(prev) || ["ौँ","ौं","औँ","औं","को","का","की"].some(x => prev.endsWith(x))) return false;
  if (nxt && DIN_INF_NEXT.some(x => nxt.startsWith(x))) return true;
  if (prev.endsWith("लाई")) return true;
  return (CONJ.has(nxt) && isInfinitive(nxt2)) || (CONJ.has(prev) && isInfinitive(prev2));
}
function contextPhones(w, ph, prev = "", nxt = "", prev2 = "", nxt2 = "") {
  if (!ph.length || ph[ph.length - 1] === "ʌ") return ph;
  return (BARE_FINAL_SCHWA.has(w) || (w === "दिन" && dinIsInfinitive(prev, nxt, prev2, nxt2))) ? ph.concat(["ʌ"]) : ph;
}
const ctxWords = toks => toks.map(t => (t && t[0] >= "ऀ" && t[0] <= "ॿ" && t !== "।" && t !== "॥") ? t : "");
function wordToPhones(w) {
  w = w.normalize("NFC");
  if (w in G2P_LEX) return G2P_LEX[w].slice();
  const acro = splitAcronymWord(w);
  if (acro) return acro;
  const sfList = F && F.suffixes ? F.suffixes.concat(EXTRA_SFX) : EXTRA_SFX;
  for (const sfx of sfList) if (w.length > sfx.length && w.endsWith(sfx) && sfx[0] in C) { const stem = w.slice(0, -sfx.length); if (stem in G2P_LEX || splitAcronymWord(stem) || stem[stem.length - 1] in C || stem.endsWith("हरू") || stem.endsWith("हरु") || stem.endsWith("ज्यू") || stem.endsWith("ज्यु") || stem.endsWith("बाजी") || stem.endsWith("कर्ता")) return wordToPhones(stem).concat(HEAVY_SFX.has(sfx) ? ["|"] : [], wordToPhones(sfx)); }
  return wordCore(w);
}
const PUNC = {",":",",".":".","।":".","॥":".","?":"?","!":"!",";":";",":":",","—":",","-":","};
function normalize(text, lang) { let t = text.normalize("NFC").replace(/[\u200d\u200c]/g, ""); t = expandNumbers(t); return t.replace(/[A-Za-z][A-Za-z'~]*/g, m => romanToDeva(m, lang)); }
function textToPhones(text, lang = "ne", wordFn = null) {
  if (lang === "sa" && window.SA) return window.SA.textToPhones(text);
  const t = normalize(text, lang), ph = [], toks = t.match(/[,.?!;।॥]|[\u0900-\u0963\u0966-\u097F]+|[A-Za-z][A-Za-z'~]*|\S/gu) || [];
  const cw = ctxWords(toks);
  for (let idx = 0; idx < toks.length; idx++) {
    const m = toks[idx];
    if (m.length === 1 && m in PUNC) { if (ph.length && ph[ph.length - 1] === "|") ph.pop(); ph.push(PUNC[m], "|"); continue; }
    if (!(m[0] >= "\u0900" && m[0] <= "\u097F")) continue;
    const p = contextPhones(m, (wordFn || wordToPhones)(m).filter((x, i, a) => !(x === "h" && i > 0 && a[i - 1] === "h")), cw[idx - 1] || "", cw[idx + 1] || "", cw[idx - 2] || "", cw[idx + 2] || "");
    if (p.length) {
      const nx = toks[idx + 1] || "";
      if (m === "छ" && nx && (NUM_FOLLOWERS.some(u => nx.startsWith(u)) || (F && F.num_u && F.num_u.includes(nx)))) { ph.push(...p); continue; }
      ph.push(...p, "|");
      if ((m.endsWith("नुहोस्") || m.endsWith("नोस्")) && ["र", "अनि", "तर", "वा"].includes(nx)) { ph.pop(); ph.push(",", "|"); }
    }
  }
  if (ph.length && ph[ph.length - 1] === "|") ph.pop();
  if (!ph.length || ![".", "?", "!"].includes(ph[ph.length - 1])) ph.push(".");
  return ph;
}
// Tharu: only trust verified dialect-lexicon hits (exact word or stem+clitic); everything else goes to the neural transliterator.
SK.strong = (word, lang) => { const t = tharu(lang); if (!t) return undefined; const hasTilde = word.includes("~"), w = word.toLowerCase().replace(/[^a-z]/g, "");
  let h = F.thr[t].exact[word.toLowerCase()] || F.thr[t].exact[w]; if (h) return (hasTilde && !h.includes("ँ") && !h.includes("ं")) ? h + "ँ" : h;
  for (const sf of Object.keys(F.sfx).sort((a, b) => b.length - a.length)) if (w.endsWith(sf) && w.length - sf.length >= 2) { const st = w.slice(0, -sf.length); let x = F.thr[t].exact[st]; if (x) { if (hasTilde && word.slice(0, -sf.length).includes("~") && !x.endsWith("ँ")) x += "ँ"; return x + F.sfx[sf]; } } return undefined; };
const END_TOK = new Set(["|", ".", ",", "?", "!", ";"]), VOW_SET = new Set(["ʌ","a","i","u","e","o","ɛ","ɔ","ʌ̃","ã","ĩ","ũ","ẽ","õ","ɛ̃","ɔ̃"]);
const PLACE = {}; Object.entries({ ret: "ʈ ʈʰ ɖ ɖʱ", den: "t̪ t̪ʰ d̪ d̪ʱ", vel: "k kʰ g gʱ", lab: "p pʰ b bʱ", aff: "ts tsʰ dz dzʱ" }).forEach(([k, v]) => v.split(" ").forEach(x => PLACE[x] = k));
function phoneDm(ph) {
  const n = ph.length, dm = new Array(n).fill(1.0);
  for (let i = 0; i < n; i++) {
    const p = ph[i];
    if (p === ",") dm[i] = 1.25;
    else if (p === "!" || p === "?") dm[i] = 1.32;
    else if (p === "a" && i >= 1 && ph[i - 1] === "w" && i + 2 < n && ph[i + 1] === "h" && (ph[i + 2] === "!" || ph[i + 2] === "|")) {
      dm[i] = 1.38; dm[i + 1] = 0.72;
    }
  }
  return dm;
}
function textToPhonesAcc(text, lang = "ne", wordFn = null) {
  if (lang === "sa" && window.SA) return window.SA.textToPhonesAcc(text);
  const ph = textToPhones(text, lang, wordFn), n = ph.length, off = new Array(n).fill(0.0);
  const isV = p => ["ʌ","a","i","u","e","o"].includes(p[0]);
  let cStart = 0;
  for (let i = 0; i < n; i++) {
    const p = ph[i];
    if ([",", ".", "?", "!", ";"].includes(p)) {
      const vs = []; for (let j = cStart; j < i; j++) if (isV(ph[j])) vs.push(j);
      const nv = vs.length;
      if (p === "!") {
        vs.forEach((j, k) => { off[j] = Math.round((0.95 * Math.sin(Math.PI * (k + 0.5) / Math.max(nv, 1)) + 0.30) * 10000) / 10000; });
        if (nv === 1) off[vs[0]] = 1.35;
        else if (nv >= 2) { off[vs[0]] = Math.max(off[vs[0]], 1.15); off[vs[nv - 1]] = 0.55; }
      } else if (p === "?") {
        vs.forEach((j, k) => { off[j] = Math.round((-0.20 + 0.35 * (k / Math.max(nv - 1, 1))) * 10000) / 10000; });
        if (nv >= 1) off[vs[nv - 1]] = 1.25;
        if (nv >= 2) off[vs[nv - 2]] = 0.68;
      } else if (p === ",") {
        if (nv >= 1) off[vs[nv - 1]] = 0.24;
        if (nv >= 2) off[vs[nv - 2]] = 0.12;
      }
      cStart = i + 1;
    }
  }
  const sm = off.slice();
  for (let i = 0; i < n; i++) {
    const p = ph[i];
    if (![",", ".", "?", "!", ";", "|"].includes(p) && !isV(p)) {
      const lv = i > 0 ? off[i - 1] : 0.0, rv = i + 1 < n ? off[i + 1] : 0.0;
      sm[i] = Math.round(0.5 * (lv + rv) * 10000) / 10000;
    }
  }
  return { ph, off: sm, dm: phoneDm(ph) };
}
SK.expand = (text) => expandNumbers(text.normalize("NFC").replace(/[\u200d\u200c]/g, ""));
SK.expandNumbers = (text) => expandNumbersOnly(text.normalize("NFC").replace(/[\u200d\u200c]/g, ""));
SK.contextPhones = contextPhones; SK.inLexicon = w => Object.prototype.hasOwnProperty.call(G2P_LEX, w); SK.splitAcronymWord = splitAcronymWord; SK.textToPhones = textToPhones; SK.textToPhonesAcc = textToPhonesAcc; SK.phoneDm = phoneDm; SK.normalize = normalize; SK.wordToPhones = wordToPhones; SK.encode = ph => ph.map(p => F.symbols.indexOf(p)).filter(i => i >= 0);
window.SK = SK;
