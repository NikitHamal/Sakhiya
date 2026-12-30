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
const numTok = t => { t = t.replace(/,/g, ""); if (t.includes(".")) { const [a, b] = t.split("."); return numWords(+(a || 0)) + " दशमलव " + digitsWords(b); } if (t.length === 3 && t[0] === "0" && t[1] !== "0") return F.num_u[0] + " " + numWords(+t); if (t.length > 1 && t[0] === "0") return digitsWords(t); if (t.length > 13) return digitsWords(t); return numWords(+t); };
// commas belong to a number only when they group its digits (१,५०० or ५,००,०००, but not १,२,३ or "मे ५, २०२६")
const NUM = "(?:\\d+(?:,\\d{2,3})*,\\d{3}(?!\\d)|\\d+)(?:\\.\\d+)?";
// रु 2.5 करोड -> दुई दशमलव पाँच करोड रुपैयाँ: the money word comes after लाख and करोड, and takes their ending (करोडको -> करोड रुपैयाँको)
const SCALES = {"हजार":"हजार","लाख":"लाख","करोड":"करोड","अर्ब":"अर्ब","खर्ब":"खर्ब","मिलियन":"मिलियन","बिलियन":"बिलियन","ट्रिलियन":"ट्रिलियन","thousand":"हजार","lakhs":"लाख","lakh":"लाख","crores":"करोड","crore":"करोड","million":"मिलियन","billion":"बिलियन","trillion":"ट्रिलियन","mn":"मिलियन","bn":"बिलियन"};
const SCALE = "(?:" + Object.keys(SCALES).join("|") + ")", ENDING = "(?:को|का|की|मा|ले|लाई|बाट|सम्म|भन्दा|देखि|सहित|बराबर)", END = "(?![\\u0900-\\u097FA-Za-z])";
const AMOUNT = `(${NUM})(?:((?:\\s*${SCALE}\\s+${NUM})*\\s*${SCALE})(${ENDING})?${END}(?:\\s*(?:रुपैयाँ|डलर)(?!ँ))?)?`;
const money = (n, scale, ending, word) => numTok(n) + (scale ? scale.replace(new RegExp(SCALE, "gi"), w => " " + SCALES[w.toLowerCase()] + " ").replace(new RegExp(NUM, "g"), m => numTok(m)).replace(/\s+/g, " ").trimEnd() : "") + " " + word + (ending || "");
// Standard Nepali abbreviations, read as words. Mirrors sakhiya/numbers.py _NE_ABBREVS.
const NE_ABBREVS = [["जि\\.\\s*प्र\\.\\s*का\\.","जिल्ला प्रशासन कार्यालय"],["प्रा\\.\\s*डा\\.","प्राध्यापक डाक्टर"],["डा\\.","डाक्टर"],["प्र\\.\\s*म\\.","प्रधानमन्त्री"],
  ["[वब]ि\\.\\s*सं\\.","विक्रम संवत्"],["[ईइ]\\.\\s*सं\\.","ईस्वी संवत्"],["कि\\.\\s*ग्रा\\.","किलोग्राम"],["से\\.\\s*म[िी]\\.","सेन्टिमिटर"],["मि\\.\\s*म[िी]\\.","मिलिमिटर"],
  ["मि\\.\\s*लि\\.","मिलिलिटर"],["नं\\.","नम्बर"],
  ["मे\\.\\s*वा\\.","मेगावाट"],["कि\\.\\s*वा\\.","किलोवाट"],["त्रि\\.\\s*वि\\.","त्रिभुवन विश्वविद्यालय"],["उ\\.\\s*म\\.\\s*न\\.\\s*पा\\.","उपमहानगरपालिका"],["म\\.\\s*न\\.\\s*पा\\.","महानगरपालिका"],["न\\.\\s*पा\\.","नगरपालिका"],
  ["गा\\.\\s*पा\\.","गाउँपालिका"],["प्र\\.\\s*जि\\.\\s*अ\\.","प्रमुख जिल्ला अधिकारी"],["क्र\\.\\s*सं\\.","क्रम संख्या"],["फो\\.\\s*नं\\.","फोन नम्बर"],["मो\\.\\s*नं\\.","मोबाइल नम्बर"]].map(([p, w]) => [new RegExp("(^|[^\\u0900-\\u097F])" + p + "(?!\\.)", "g"), w]);
// What pages and typists really write -> what they mean. Made from nvda/addon/synthDrivers/sakhiya/text/tidy.py by nvda/tools/build_text.py.
const TIDY = [["¥(?=[यह])", "र्"], ["अा", "आ"], ["आे|अाे", "ओ"], ["आै", "औ"], ["एे", "ऐ"], ["ाे", "ो"], ["ाै", "ौ"], ["र्इ", "ई"], ["([ा-्ँ-ः])\\1+", "$1"], ["(^|\\s)छः", "$1छ"], ["(^|\\s)(पूर्णत|अन्तत|स्वत|सम्भवत|संभवत|मुख्यत|मूलत|अत|सामान्यत|परिणामत|विशेषत|साधारणत|अंशत|स्पष्टत|कानुनत|कानूनत|संविधानत|फलत|वस्तुत|प्रथमत|स्वभावत|सिद्धान्तत|नियमत|निश्चितत|यत|तत|शत|क्रमश|अक्षरश|शब्दश|कोटिश|शतश|प्राय|निराशप्राय|मृतप्राय|पुन|पून|नम|दु|नि|अन्त|प्रात|मन|यश|तप|ॐ)ः(?=[\\s,।:]|$)", "$1$2\u0001"], ["([ऀ-ॣॱ-ॿ])ः(?=[\\s]|$)", "$1 : "], ["\u0001", "ः"], ["([ऀ-ॣॱ-ॿ])\\s*\\|(?=\\s|$)", "$1 ।"], ["(^|[^\\d०-९])([\\d०-९]{4})([।.])([\\d०-९]{1,2})\\3([\\d०-९]{1,2})(?![\\d०-९])", "$1$2-$4-$5"], ["प्रा\\s*[.।]\\s*ल[िी](?:\\s*[.।]|(?![ऀ-ॣॱ-ॿ]))\\s*(?=((?:को|का|की|कै|ले|लाई|मा|मै|बाट|देखि|देखी|सम्म|सँग|संग|हरू|हरु|भन्दा|तिर|पछि|अघि|नै|औँ|औं)(?![ऀ-ॣॱ-ॿ]))?)", "प्राइभेट लिमिटेड "], ["([ऀ-ॣॱ-ॿ]\\s+)लि\\.", "$1लिमिटेड "], ["लिमिटेड (?=(?:को|का|की|कै|ले|लाई|मा|मै|बाट|देखि|देखी|सम्म|सँग|संग|हरू|हरु|भन्दा|तिर|पछि|अघि|नै|औँ|औं)(?![ऀ-ॣॱ-ॿ]))", "लिमिटेड"], ["(^|[^ऀ-ॣॱ-ॿ.])नि\\.\\s*मा\\.\\s*वि\\.", "$1निम्न माध्यमिक विद्यालय "], ["(^|[^ऀ-ॣॱ-ॿ.])मा\\.\\s*वि\\.", "$1माध्यमिक विद्यालय "], ["(^|[^ऀ-ॣॱ-ॿ.])प्रा\\.\\s*वि\\.", "$1प्राथमिक विद्यालय "], ["(^|[^ऀ-ॣॱ-ॿ.])आ\\.\\s*[वब]\\.", "$1आर्थिक वर्ष "], ["(^|[^ऀ-ॣॱ-ॿ.])का\\.\\s*मु\\.", "$1कायम मुकायम "], ["(^|[^ऀ-ॣॱ-ॿ.])पो\\.\\s*ब\\.\\s*न[ं]?\\.", "$1पोस्ट बक्स नम्बर "], ["(^|[^ऀ-ॣॱ-ॿ.])भू\\.\\s*पू\\.", "$1भूतपूर्व "], ["(^|[^ऀ-ॣॱ-ॿ.])का\\.\\s*म\\.\\s*न\\.\\s*पा\\.", "$1काठमाडौँ महानगरपालिका "], ["(^|[^ऀ-ॣॱ-ॿ.])[वब]ि\\.\\s*स\\.(?=\\s*[\\d०-९])", "$1विक्रम संवत् "], ["(^|[^ऀ-ॣॱ-ॿ.])नि\\.\\s*नं\\.", "$1निर्णय नम्बर "], ["(^|[^ऀ-ॣॱ-ॿ.])पृ\\.\\s*(?=[\\d०-९])", "$1पृष्ठ "], ["(^|[^ऀ-ॣॱ-ॿ.])न\\.\\s*(?=(?:[-–:]\\s*)?[\\d०-९])", "$1नम्बर "], ["(^|[^ऀ-ॣॱ-ॿ.])मो\\.\\s*(?=[\\d०-९])", "$1मोबाइल "], ["(^|[^ऀ-ॣॱ-ॿ.])(डा|प्रा|प्रो|स्व|नं|पं|इ|श्री)\\.(?=[ऄ-ह])(?![ऄ-ह][ऺ-्]?\\.)", "$1$2. "], ["([\\d०-९]\\s*)म[िी]\\.(?!\\s*[मल][िी])", "$1मिटर "], ["([\\d०-९])\\s*[×xX]\\s*(?=[\\d०-९])", "$1 गुणा "], ["(^|[^ऀ-ॣॱ-ॿ.])(ए|बी|सी|डी|ई|एफ|जी|एच|आई|जे|के|एल|एम|एन|पी|क्यु|क्यू|आर|एस|टी|यु|यू|भी|वी|डब्लु|डब्लू|एक्स|वाई|जेड)\\.\\s+(?=[ऄ-ह])", "$1$2 "], ["(^|[^ऀ-ॣॱ-ॿ.])(ए|बी|सी|डी|ई|एफ|जी|एच|आई|जे|के|एल|एम|एन|पी|क्यु|क्यू|आर|एस|टी|यु|यू|भी|वी|डब्लु|डब्लू|एक्स|वाई|जेड)\\.\\s+(?=[ऄ-ह])", "$1$2 "], ["([ऀ-ॣॱ-ॿ.:])\\s*[-–]\\s+(?=[\\d०-९])", "$1 , "], ["(^|[^\\dA-Za-z०-९])2G(?![A-Za-z])", "$1टु जी"], ["(^|[^\\dA-Za-z०-९])3G(?![A-Za-z])", "$1थ्री जी"], ["(^|[^\\dA-Za-z०-९])4G(?![A-Za-z])", "$1फोर जी"], ["(^|[^\\dA-Za-z०-९])5G(?![A-Za-z])", "$1फाइभ जी"], ["(^|[^\\dA-Za-z०-९])[2२]\\s?जी(?![ऀ-ॣॱ-ॿ])", "$1टु जी"], ["(^|[^\\dA-Za-z०-९])[3३]\\s?जी(?![ऀ-ॣॱ-ॿ])", "$1थ्री जी"], ["(^|[^\\dA-Za-z०-९])[4४]\\s?जी(?![ऀ-ॣॱ-ॿ])", "$1फोर जी"], ["(^|[^\\dA-Za-z०-९])[5५]\\s?जी(?![ऀ-ॣॱ-ॿ])", "$1फाइभ जी"], ["([\\d०-९])(?=[ऄ-ह])(?!(?:को|का|की|कै|ले|लाई|मा|मै|बाट|देखि|देखी|सम्म|सँग|संग|हरू|हरु|भन्दा|तिर|पछि|अघि|नै|औँ|औं)(?![ऀ-ॣॱ-ॿ]))", "$1 "], ["([ऀ-ंऄ-ॣ])(?=[\\d०-९])", "$1 "], ["(^|[^\\d०-९])([9९][678६७८][\\d०-९]{2})[ -](?=[\\d०-९]{6}(?![\\d०-९]))", "$1$2"], ["(^|[^\\d०-९])([9९][678६७८][\\d०-९]{3})[ -](?=[\\d०-९]{5}(?![\\d०-९]))", "$1$2"]];
const TIDY_RX = TIDY.map(([a, b]) => [new RegExp(a, "g"), b]);
function tidy(text) {
  if (/[\u0900-\u097F]/.test(text)) for (const [rx, by] of TIDY_RX) text = text.replace(rx, by);
  return text;
}
const AD_MONTHS = ["जनवरी","फेब्रुअरी","मार्च","अप्रिल","मे","जुन","जुलाई","अगस्ट","सेप्टेम्बर","अक्टोबर","नोभेम्बर","डिसेम्बर"];
const EN_ORD_IRREG = { 1: "पहिलो", 2: "दोस्रो", 3: "तेस्रो", 4: "चौथो", 6: "छैटौँ", 9: "नवौँ" };
const enOrdinalToNe = n => EN_ORD_IRREG[+n] || ordinalWord(n, "औँ");
const ordinalWord = (n, sfx) => { const w = numTok(n), c = w.charCodeAt(w.length - 1); return (c >= 0x915 && c <= 0x939) ? w + "\u094C" + (sfx.includes("ँ") ? "\u0901" : "\u0902") : w + sfx; };   // २६औँ -> छब्बिसौँ
function expandNumbersOnly(text) {
  let t = tidy(text).replace(/[०-९]/g, c => DIG[c]).replace(/₹\s*(?=\d)/g, "रु ");
  t = t.replace(/(^|[^\d.:])(\d{1,2})ः([0-5]\d)(?!\d)/g, "$1$2:$3").replace(/(^|[^\d.:])(\d{1,2})\.([0-5]\d)(?=\s*बजे)/g, "$1$2:$3");   // ९ः३०, ९.३० बजे
  // Read a leading sign before punctuation is discarded. Leave dates, ranges and phone separators intact.
  t = t.replace(/(^|[\s(=:])[-−](?=\d)/g, "$1माइनस ");
  const units = { "km/h": "किलोमिटर प्रति घण्टा", "m/s": "मिटर प्रति सेकेन्ड", mg: "मिलिग्राम", g: "ग्राम", kg: "किलोग्राम", "µg": "माइक्रोग्राम", "μg": "माइक्रोग्राम", mcg: "माइक्रोग्राम", ml: "मिलिलिटर", l: "लिटर", cm: "सेन्टिमिटर", mm: "मिलिमिटर", tb: "टिबी", gb: "जिबी", mb: "एमबी", kb: "केबी", ghz: "गिगाहर्ज", mhz: "मेगाहर्ज", khz: "किलोहर्ज", hz: "हर्ज" };
  t = t.replace(new RegExp(`(${NUM})\\s*(km/h|m/s|ghz|mhz|khz|hz|mg|kg|[µμ]g|mcg|ml|cm|mm|tb|gb|mb|kb|g|l)\\b`, "gi"), (_, n, unit) => numTok(n) + " " + units[unit.toLowerCase()]);
  for (const [re, w] of NE_ABBREVS) t = t.replace(re, (m, p) => p + w);
  t = t.replace(/(^|[^A-Za-z.])No\.\s*(?=\d)/gi, "$1नम्बर ");
  t = t.replace(/(^|[^A-Za-z.])Dr\.(?!\.)\s*(?=[\u0900-\u097FA-Za-z])/gi, "$1डाक्टर ");
  t = t.replace(/(^|[^A-Za-z.])St\.(?!\.)\s+(?=[\u0900-\u097FA-Za-z])/g, "$1सेन्ट ");
  t = t.replace(/(^|[\s(+\-])\.(\d+)/g, "$10.$2");
  t = t.replace(/\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b/g, (m, y, mo, d) => {
    const yv = +y, mv = +mo, dv = +d;
    if (mv >= 1 && mv <= 12) {
      if (yv < 2050 && dv >= 1 && dv <= 31) return `${numWords(yv)} ${AD_MONTHS[mv - 1]} ${numWords(dv)}`;
      if (yv >= 2050 && dv >= 1 && dv <= 32) return `${numWords(yv)} साल ${F.months[mv - 1]} ${numWords(dv)} गते`;
    }
    return m;
  });
  // 8:30 / 8:30 बजे / 8:30 baje -> "आठ बजेर तिस मिनेट" (a following बजे/baje is absorbed, never doubled)
  t = t.replace(/\b(\d{1,2}):(\d{2})\b(?:\s*(?:बजे|baje\b))?/gi, (m, h, mi) => +mi ? `${numWords(+h)} बजेर ${numWords(+mi)} मिनेट` : `${numWords(+h)} बजे`);
  // currency before the number; रु/रू must start a word (मानिसहरू ५ is not "five rupees")
  t = t.replace(new RegExp(`(^|[^\\u0900-\\u097FA-Za-z])ने\\.\\s*(?:रु|रू)\\.?\\s*${AMOUNT}`, "gi"), (m, p, n, x, e) => p + money(n, x, e, "नेपाली रुपैयाँ"));
  t = t.replace(new RegExp(`(^|[^\\u0900-\\u097FA-Za-z])(?:रु\\.?|रू\\.?|Rs\\.?|NPR)\\s*${AMOUNT}`, "gi"), (m, p, n, x, e) => p + money(n, x, e, "रुपैयाँ"));
  t = t.replace(new RegExp(`(${NUM})\\s*(?:रु|रू)\\.?(?![\\u0900-\\u097F])`, "g"), (m, n) => numTok(n) + " रुपैयाँ");
  t = t.replace(new RegExp(`([$€£])\\s*${AMOUNT}`, "gi"), (m, sign, n, x, e) => money(n, x, e, { $: "डलर", "€": "युरो", "£": "पाउन्ड" }[sign]));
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
  // ordinals: २६औँ / २६औं -> छब्बिसौँ; 1st..21st -> पहिलो..एक्काइसौँ
  t = t.replace(new RegExp(`(${NUM})\\s*(औँ|औं)`, "g"), (m, n, sfx) => ordinalWord(n, sfx));
  t = t.replace(/\b(\d+)(?:st|nd|rd|th)\b/gi, (_, n) => enOrdinalToNe(n));
  // the second half of a year: २०८१/०८२
  t = t.replace(/(\d{2})[/÷\\](0)([1-9]\d)(?!\d)/g, "$1/$3");
  // ranges: २८-३० -> अट्ठाइस देखि तिस; but not in a score (३-१), a year (२०३५-३६) or a guess (१५-१६ जना)
  t = t.replace(new RegExp(`(^|[^\\d/\\-.,:])((?=[1-9])${NUM})\\s*[-–]\\s*((?=[1-9])${NUM})(?![\\d/\\-–])`, "g"), (m, p, a, b) => p + numTok(a) + (+b.replace(/,/g, "") > +a.replace(/,/g, "") + 1 ? " देखि " : " ") + numTok(b));
  t = t.replace(/(\d)\s*\+\s*(?=\d)/g, "$1 प्लस ").replace(/(\d)\s*=\s*(?=\d)/g, "$1 बराबर ");
  // fractions: १/२ -> आधा, ३/४ -> तीन चौथाइ, २/५ -> दुई बटा पाँच (not dates, fiscal years, or URL paths)
  const FRACTIONS = { "1/2": "आधा", "1/4": "एक चौथाइ", "3/4": "तीन चौथाइ", "1/3": "एक तिहाइ", "2/3": "दुई तिहाइ" };
  t = t.replace(/(^|[^\d/.A-Za-z])([1-9]\d?)\/([1-9]\d{0,2})(?![\d/.A-Za-z])/g, (m, p, a, b) => {
    const key = `${a}/${b}`;
    if (key in FRACTIONS) return p + FRACTIONS[key];
    const av = +a, bv = +b;
    if (bv >= 2 && bv <= 100 && !(av >= 50 && bv === av + 1) && (av < bv || (av <= 20 && bv <= 20))) {
      return `${p}${numTok(a)} बटा ${numTok(b)}`;
    }
    return m;
  });
  // नेपाल-कोरिया and २०८१/८२ are two words
  return t.replace(new RegExp(NUM, "g"), m => numTok(m)).replace(/([\u0900-\u0963\u0971-\u097F])[-\/:()\[\]"“”]+(?=[\u0900-\u0963\u0971-\u097F])/g, "$1 ");
}
function expandNumbers(text) {
  return expandNumbersOnly(text)
    .replace(/\bA\.I\.(?!\w)/gi, "ए आई")
    .replace(/\bOpenAI\b/gi, "ओपनएआई")
    .replace(/\bAI(?:'s|s)\b/g, "ए आईज")
    .replace(/\b([A-Z]{2,5})(?:'s|s)\b/g, (m, a) => [...a.toLowerCase()].map(c => F.letters[c]).join(" ") + "ज")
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
// names as they are written in English letters (Shrestha, Chitwan); from nvda/tools/names.txt, copied here by nvda/tools/build_text.py
const NAMES = "\naaitabar\tआइतबार\naakash\tआकाश\naamsanchar\tआमसञ्चार\naana\tआना\naarati\tआरती\naarif\tआरिफ\naawaj\tआवाज\naayush\tआयुष\naayusha\tआयुषा\nabhishek\tअभिषेक\nabhiyan\tअभियान\nabinash\tअविनाश\nachar\tअचार\nacharjee\tआचार्य\nacharya\tआचार्य\nachham\tअछाम\nadarsha\tआदर्श\nadeel\tआदिल\nadhikari\tअधिकारी\nagni\tअग्नि\nairee\tऐरी\najako\tआजको\najay\tअजय\najit\tअजित\nakash\tआकाश\nakhtiyar\tअख्तियार\namatya\tअमात्य\namit\tअमित\namrit\tअमृत\namrita\tअमृता\nananda\tआनन्द\nananta\tअनन्त\nananya\tअनन्य\nanil\tअनिल\nanish\tअनिश\nanjali\tअञ्जली\nanjana\tअञ्जना\nankha\tआंखा\nankit\tअंकित\nannapurna\tअन्नपूर्ण\nanu\tअनु\nanuja\tअनुजा\nanup\tअनुप\nanupama\tअनुपमा\naparadh\tअपराध\naraniko\tअरनिको\narati\tआरती\narghakhanchi\tअर्घाखाँची\narjun\tअर्जुन\nartha\tअर्थ\narun\tअरुण\narunachal\tअरुणाचल\narya\tआर्य\naryal\tअर्याल\naryan\tआर्यन\narzu\tआरजु\nasar\tअसार\nashadh\tआषाढ\nashambhav\tअसम्भव\nashish\tआशिष\nashoj\tअसोज\nashok\tअशोक\nashta\tअष्ट\nashwin\tआश्विन\nasim\tअसीम\nasmita\tअस्मिता\nattariya\tअत्तरिया\nawadhesh\tअवधेश\nawasthi\tअवस्थी\nayer\tऐर\nayush\tआयुष\nbaahrakhari\tबाह्रखरी\nbabita\tबबिता\nbaburam\tबाबुराम\nbadhshala\tबधशाला\nbadi\tबडी\nbadri\tबद्री\nbaglamukhi\tबगलामुखी\nbaglung\tबाग्लुङ\nbagmati\tबाग्मती\nbahadur\tबहादुर\nbahini\tबहिनी\nbahun\tबाहुन\nbaireni\tबैरेनी\nbaisakh\tवैशाख\nbaishakh\tवैशाख\nbaitadi\tबैतडी\nbajhang\tबझाङ\nbajracharya\tबज्राचार्य\nbajura\tबाजुरा\nbalaju\tबालाजु\nbalbir\tबलवीर\nbalen\tबालेन्\nbalendra\tबालेन्द्र\nbalkawa\tबल्कवा\nbaluwatar\tबालुवाटार\nbanasthali\tवनस्थली\nbandh\tबन्ध\nbanepa\tबनेपा\nbaneshwar\tबानेश्वर\nbaneshwor\tबानेश्वर\nbaniya\tबानियाँ\nbanjade\tबञ्जाडे\nbanke\tबाँके\nbaral\tबराल\nbarbardiya\tबारबर्दिया\nbardewa\tबर्देवा\nbardibas\tबर्दिबास\nbardiya\tबर्दिया\nbartaula\tबर्तौला\nbartika\tवर्तिका\nbasanta\tवसन्त\nbaskota\tबास्कोटा\nbasnet\tबस्नेत\nbasnyat\tबस्न्यात\nbasudev\tवासुदेव\nbasukala\tबासुकला\nbato\tबाटो\nbelbari\tबेलबारी\nbhadra\tभाद्र\nbhagavad\tभगवद्\nbhagbanda\tभागबन्डा\nbhagwati\tभगवती\nbhai\tभाइ\nbhairahawa\tभैरहवा\nbhaisepati\tभैंसेपाटी\nbhajani\tभजनी\nbhakunde\tभकुण्डे\nbhandari\tभण्डारी\nbhanubhakta\tभानुभक्त\nbharat\tभारत\nbharati\tभारती\nbharatpur\tभरतपुर\nbhaskar\tभास्कर\nbhat\tभात\nbhatbhateni\tभाट्भटेनी\nbhatta\tभट्ट\nbhattarai\tभट्टराई\nbhet\tभेट\nbhim\tभीम\nbhimsen\tभीमसेन\nbhitrako\tभित्रको\nbhojpur\tभोजपुर\nbhrikuti\tभृकुटी\nbhrikutimandap\tभृकुटीमण्डप\nbhujel\tभुजेल\nbhurtel\tभुर्तेल\nbhusal\tभुसाल\nbhuwan\tभुवन\nbibek\tविवेक\nbibidh\tविविध\nbichar\tविचार\nbidur\tविदुर\nbidya\tविद्या\nbigha\tबिघा\nbigyan\tविज्ञान\nbihanai\tबिहानै\nbihani\tबिहानी\nbihibar\tबिहीबार\nbijay\tविजय\nbijaya\tविजय\nbikas\tविकास\nbikash\tविकास\nbikram\tविक्रम\nbimal\tविमल\nbimala\tविमला\nbinit\tविनीत\nbinita\tविनिता\nbinod\tविनोद\nbipin\tविपिन\nbiraj\tविराज\nbiratnagar\tविराटनगर\nbirendra\tवीरेन्द्र\nbirendranagar\tवीरेन्द्रनगर\nbirgunj\tवीरगन्ज\nbirtamod\tबिर्तामोड\nbirtamode\tबिर्तामोड\nbiryani\tबिरयानी\nbishal\tविशाल\nbishnu\tविष्णु\nbishnumati\tविष्णुमती\nbisht\tविष्ट\nbishwakarma\tविश्वकर्मा\nbista\tविष्ट\nbiswas\tविश्वास\nbiswokarma\tविश्वकर्मा\nbivek\tविवेक\nbohara\tबोहरा\nbohora\tबोहोरा\nbomjan\tबम्जन\nbouddha\tबौद्ध\nboudha\tबौद्ध\nbuddhi\tबुद्धि\nbuddhist\tबुद्धिस्ट\nbudha\tबुढा\nbudhabar\tबुधबार\nbudhanilkantha\tबुढानीलकण्ठ\nbudhathoki\tबुढाथोकी\nbunu\tबुनु\nbutwal\tबुटवल\nchabahil\tचाबहिल\nchaitra\tचैत्र\nchakra\tचक्र\nchalise\tचालिसे\nchalkhel\tचल्खेल\nchampadevi\tचम्पादेवी\nchandan\tचन्दन\nchandra\tचन्द्र\nchandragiri\tचन्द्रागिरि\nchandrapur\tचन्द्रपुर\nchapagain\tचापागाईँ\nchaudhari\tचौधरी\nchaudhary\tचौधरी\nchautari\tचौतारी\nchettri\tछेत्री\nchhabilal\tछविलाल\nchhada\tछँदा\nchhahare\tछहरे\nchhath\tछठ\nchhaya\tछाया\nchhetri\tछेत्री\nchhurpi\tछुर्पी\nchhyang\tछ्याङ\nchintan\tचिन्तन\nchitwan\tचित्वन\nchiya\tचिया\nchoudhary\tचौधरी\nchulachuli\tचुलाचुली\nchure\tचुरे\ndadeldhura\tडडेलधुरा\ndadhi\tदाढी\ndafa\tदफा\ndagaura\tडगौरा\ndahal\tदाहाल\ndailekh\tदैलेख\ndainik\tदैनिक\ndainikee\tदैनिकी\ndal\tदाल\ndalit\tदलित\ndamai\tदमाई\ndamak\tदमक\ndamauli\tदमौली\ndamodar\tदामोदर\ndanga\tदङ्गा\ndangaura\tडंगौरा\ndangol\tडंगोल\ndaraz\tदराज\ndarchula\tदार्चुला\ndarpan\tदर्पण\ndashain\tदसैँ\ndasharath\tदशरथ\ndaura\tदौरा\ndawadi\tदवाडी\ndayahang\tदयाहाङ\ndeepa\tदीपा\ndeepak\tदीपक\ndesh\tदेश\ndeuba\tदेउवा\ndevghat\tदेवघाट\ndevi\tदेवी\ndevkota\tदेव्कोटा\ndevraj\tदेवराज\ndevta\tदेवता\ndhading\tधादिङ\ndhakal\tढकाल\ndham\tधाम\ndhamala\tधमला\ndhami\tधामी\ndhan\tधन\ndhangadhi\tधन्गढी\ndhangadi\tधन्गढी\ndhani\tधनी\ndhankuta\tधन्कुटा\ndhanush\tधनुष\ndhanusha\tधनुषा\ndhanyabad\tधन्यवाद\ndharahara\tधरहरा\ndharan\tधरान\ndharke\tधर्के\ndhaulagiri\tधौलागिरी\ndhindo\tढिँडो\ndhirendra\tधीरेन्द्र\ndhol\tढोल\ndhruba\tध्रुव\ndhruva\tध्रुव\ndhulikhel\tधुलिखेल\ndhumbarahi\tधुम्बाराही\ndhunche\tधुन्चे\ndhungana\tढुङ्गाना\ndhungel\tढुङ्गेल\ndidi\tदिदी\ndil\tदिल\ndilip\tदिलीप\ndinesh\tदिनेश\ndipak\tदीपक\ndipankar\tदीपङ्कर\ndipen\tदिपेन\ndipendra\tदीपेन्द्र\ndipesh\tदिपेश\ndipika\tदीपिका\ndiwas\tदिवस\ndixit\tदीक्षित\ndolakha\tदोलखा\ndolpa\tडोल्पा\ndoma\tदोमा\ndoti\tडोटी\ndurbar\tदरबार\ndurbarmarg\tदरबारमार्ग\ndurga\tदुर्गा\nduwadi\tदुवाडी\nekantipur\tइकान्तिपुर\nfalgun\tफाल्गुन\nfutsal\tफुट्सल\ngafgaaf\tगफगाफ\ngagan\tगगन\ngaidakot\tगैडाकोट\ngaijatra\tगाईजात्रा\ngairidhara\tगैरीधारा\ngaja\tगाँजा\ngajal\tगजल\ngajurel\tगजुरेल\ngajuri\tगजुरी\ngalchhi\tगल्छी\ngandaki\tगण्डकी\nganesh\tगणेश\ngaun\tगाउँ\ngaur\tगौर\ngaurav\tगौरव\ngauri\tगौरी\ngaurighat\tगौरीघाट\ngaushala\tगौशाला\ngautam\tगौतम\ngeeta\tगीता\nghale\tघले\nghamka\tघामका\nghanashyam\tघनश्याम\nghandruk\tघान्द्रुक\nghar\tघर\ngharti\tघर्ती\nghee\tघी\nghimire\tघिमिरे\nghising\tघिसिङ\nghorahi\tघोराही\ngiri\tगिरी\ngita\tगीता\ngnawali\tज्ञवाली\ngobinda\tगोविन्द\ngodawari\tगोदावरी\ngokarna\tगोकर्ण\ngokarneshwar\tगोकर्णेश्वर\ngokul\tगोकुल\ngolaghat\tगोलाघाट\ngongabu\tगोंगबु\ngopal\tगोपाल\ngorkha\tगोर्खा\ngorkhapatra\tगोर्खापत्र\ngosaikunda\tगोसाइँकुण्ड\ngovind\tगोविन्द\ngovinda\tगोविन्द\ngulariya\tगुलरिया\ngulmi\tगुल्मी\ngundruk\tगुन्द्रुक\ngundu\tगुण्डु\ngurau\tगुरौ\ngurung\tगुरुङ\nguthi\tगुठी\ngyanendra\tज्ञानेन्द्र\ngyawali\tज्ञवाली\nhamal\tहमाल\nhami\tहामी\nhamro\tहाम्रो\nhareram\tहरेराम\nhari\tहरि\nharibansha\tहरिवंश\nharihar\tहरिहर\nhariram\tहरिराम\nharka\tहर्क\nhasina\tहसिना\nhatti\tहात्ती\nhemant\tहेमन्त\nhemanta\tहेमन्त\nhetauda\tहेटौँडा\nhikmat\tहिक्मत\nhima\tहिमा\nhimal\tहिमाल\nhimalayan\tहिमालयन\nhira\tहिरा\nholi\tहोली\nhomnath\tहोमनाथ\nhulaki\tहुलाकी\nhumla\tहुम्ला\nilam\tइलाम\ninaruwa\tइनरुवा\nindra\tइन्द्र\nindrajatra\tइन्द्रजात्रा\nindu\tइन्दु\nishaan\tईशान\nishan\tईशान\nishwar\tईश्वर\nishwari\tईश्वरी\nishwor\tईश्वर\nitahari\tइटहरी\nityadi\tइत्यादि\njagadish\tजगदीश\njagat\tजगत\njajarkot\tजाजर्कोट\njalapa\tजालपा\njaleshwar\tजलेश्वर\njamaat\tजमात\njanai\tजनै\njanajati\tजनजाति\njanakpur\tजनकपुर\njanamukti\tजनमुक्ति\njanmat\tजनमत\njanuka\tजानुका\njatra\tजात्रा\njawahar\tजवाहर\njayaprakash\tजयप्रकाश\njeevan\tजीवन\njestha\tजेष्ठ\njha\tझा\njhala\tझल\njhamel\tझमेल\njhamsikhel\tझम्सिखेल\njhapa\tझापा\njitendra\tजितेन्द्र\njiwan\tजीवन\njorpati\tजोरपाटी\njoshee\tजोशी\njoshi\tजोशी\njulebi\tजुलेबी\njumla\tजुम्ला\njwala\tज्वाला\njyoti\tज्योति\nkabir\tकबीर\nkabita\tकविता\nkafle\tकाफ्ले\nkailali\tकैलाली\nkailash\tकैलाश\nkakani\tककनी\nkakarbhitta\tकाँकडभिट्टा\nkalam\tकलम\nkalanki\tकलंकी\nkaligandaki\tकालीगण्डकी\nkalika\tकालिका\nkalikot\tकालिकोट\nkalpana\tकल्पना\nkalpit\tकल्पित\nkamal\tकमल\nkamala\tकमला\nkamalesh\tकमलेश\nkanchan\tकञ्चन\nkanchanpur\tकञ्चनपुर\nkandel\tकँडेल\nkanta\tकान्त\nkanti\tकान्ति\nkantipur\tकान्तिपुर\nkapali\tकपाली\nkapilbastu\tकपिल्वस्तु\nkapilvastu\tकपिल्वस्तु\nkarki\tकार्की\nkarna\tकर्ण\nkarnali\tकर्णाली\nkarnataka\tकर्णाटका\nkarta\tकर्ता\nkartik\tकार्तिक\nkasam\tकसम\nkasara\tकसरा\nkaski\tकास्की\nkasthamandap\tकाष्ठमण्डप\nkathmandu\tकाठमान्डु\nkattel\tकट्टेल\nkattha\tकट्ठा\nkatwal\tकट्वाल\nkaur\tकौर\nkausi\tकौसी\nkavre\tकाभ्रे\nkavrepalanchok\tकाभ्रेपलाञ्चोक\nkavrepalanchowk\tकाभ्रेपलाञ्चोक\nkavyaa\tकाव्य\nkayastha\tकायस्थ\nkendrabindu\tकेन्द्रविन्दु\nkeshari\tकेशरी\nkeshav\tकेशव\nketaketi\tकेटाकेटी\nkhabar\tखबर\nkhadga\tखड्ग\nkhadka\tखड्का\nkhagaraj\tखगराज\nkhagraj\tखगराज\nkhalti\tखल्ती\nkhanal\tखनाल\nkhanikhola\tखानीखोला\nkhaptad\tखप्तड\nkharel\tखरेल\nkhas\tखस\nkhasyauli\tखस्यौली\nkhatiwada\tखतिवडा\nkhatri\tखत्री\nkhayar\tखयर\nkhel\tखेल\nkhelkud\tखेल्कुद\nkhem\tखेम\nkhidim\tखिदीम\nkhotang\tखोटाङ\nkhukuri\tखुकुरी\nkhumaltar\tखुमलटार\nkhumbu\tखुम्बु\nkiran\tकिरण\nkirat\tकिराँत\nkirati\tकिराँती\nkirtipur\tकीर्तिपुर\nkohalpur\tकोहलपुर\nkoirala\tकोइराला\nkoshi\tकोशी\nkoteshwar\tकोटेश्वर\nkoteshwor\tकोटेश्वर\nkripa\tकृपा\nkrishna\tकृष्ण\nkrishnapur\tकृष्णपुर\nkuber\tकुबेर\nkulman\tकुल्मान\nkumar\tकुमार\nkumari\tकुमारी\nkunwar\tकुँवर\nkurkure\tकुरकुरे\nkushal\tकुशल\nkushan\tकुषाण\nkushwaha\tकुश्वाहा\nlaghu\tलघु\nlahan\tलहान\nlakh\tलाख\nlakpa\tलाक्पा\nlakshmi\tलक्ष्मी\nlal\tलाल\nlalbabu\tलाल्बाबु\nlaljhadi\tलाल्झाडी\nlalu\tलालु\nlama\tलामा\nlamichhane\tलामिछाने\nlamjung\tलमजुङ\nlamsal\tलम्साल\nlangtang\tलाङ्टाङ\nlassi\tलस्सी\nlaudari\tलौडारी\nlaxman\tलक्ष्मण\nlaxmi\tलक्ष्मी\nlaxmiprasad\tलक्ष्मीप्रसाद\nlaya\tलय\nleela\tलीला\nlekh\tलेख\nlekhak\tलेखक\nlekhnath\tलेखनाथ\nlekhraj\tलेखराज\nlhamu\tल्हामु\nlhosar\tल्होसार\nlimbu\tलिम्बू\nlohani\tलोहनी\nloktantra\tलोकतन्त्र\nloktantrik\tलोकतान्त्रिक\nlosar\tल्होसार\nlumbini\tलुम्बिनी\nmachhapuchhre\tमाछापुच्छ्रे\nmachhindranath\tमछिन्द्रनाथ\nmadal\tमादल\nmadan\tमदन\nmadhav\tमाधव\nmadhes\tमधेस\nmadhesh\tमधेस\nmadheshi\tमधेसी\nmadhesi\tमधेसी\nmadhu\tमधु\nmadhuban\tमधुवन\nmadhyapur\tमध्यपुर\nmagar\tमगर\nmagh\tमाघ\nmahabharat\tमहाभारत\nmahadev\tमहादेव\nmahaju\tमहाजु\nmahakali\tमहाकाली\nmahanayak\tमहानायक\nmaharajgunj\tमहाराज्गन्ज\nmaharjan\tमहर्जन\nmahaseth\tमहासेठ\nmahato\tमहतो\nmahendra\tमहेन्द्र\nmahesh\tमहेश\nmahottari\tमहोत्तरी\nmainali\tमैनाली\nmaitighar\tमाइतीघर\nmajdoor\tमजदुर\nmakalu\tमकालु\nmakawanpur\tमकवानपुर\nmakwanpur\tमक्वान्पुर\nmalekhu\tमलेखु\nmalla\tमल्ल\nmanandhar\tमानन्धर\nmanang\tमनाङ\nmanaslu\tमनास्लु\nmandal\tमण्डल\nmandap\tमण्डप\nmandir\tमन्दिर\nmangalbazar\tमंगलबजार\nmangsir\tमंसिर\nmanipal\tमणिपाल\nmanisha\tमनिषा\nmanjari\tमञ्जरी\nmanma\tमनमा\nmanmohan\tमनमोहन\nmanoj\tमनोज\nmarahatta\tमरहट्टा\nmastar\tमास्टर\nmasti\tमस्ती\nmaya\tमाया\nmeena\tमीना\nmehra\tमेहरा\nmelamchi\tमेलम्ची\nmenaka\tमेनका\nmenuka\tमेनुका\nmina\tमीना\nmishra\tमिश्र\nmithila\tमिथिला\nmohan\tमोहन\nmohana\tमोहना\nmoktan\tमोक्तान\nmomo\tमोमो\nmonika\tमोनिका\nmorang\tमोरङ\nmughal\tमुघल\nmuglin\tमुग्लिन\nmugling\tमुग्लिन\nmugu\tमुगु\nmujibur\tमुजिबुर\nmukesh\tमुकेश\nmuktak\tमुक्तक\nmuldhar\tमूलधार\nmulpani\tमूलपानी\nmuluki\tमुलुकी\nmuna\tमुना\nmunir\tमुनिर\nmurari\tमुरारी\nmusharraf\tमुशर्रफ\nmyagdi\tम्याग्दी\nnaach\tनाच\nnaba\tनावा\nnabaraj\tनवराज\nnabin\tनवीन\nnagarik\tनागरिक\nnagarjun\tनागार्जुन\nnagarkot\tनगरकोट\nnagdhunga\tनाग्ढुङ्गा\nnagendra\tनागेन्द्र\nnagrik\tनागरिक\nnahakul\tनहकुल\nnakarmi\tनकर्मी\nnakhkhu\tनख्खु\nnakul\tनकुल\nnamaskar\tनमस्कार\nnamaste\tनमस्ते\nnamobuddha\tनमोबुद्ध\nnani\tनानी\nnaraha\tनरहा\nnaraharinath\tनरहरिनाथ\nnarayan\tनारायण\nnarayani\tनारायणी\nnarendra\tनरेन्द्र\nnaresh\tनरेश\nnasrin\tनसरिन\nnatya\tनाट्य\nnaubise\tनौबिसे\nnaveen\tनवीन\nnavin\tनवीन\nnawalparasi\tनवल्परासी\nnawalpur\tनवलपुर\nnawaraj\tनवराज\nnayak\tनायक\nneelam\tनीलम\nneera\tनीरा\nneeraj\tनीरज\nnepalgunj\tनेपालगन्ज\nnepaliko\tनेपालीको\nnepathya\tनेपथ्य\nneupane\tन्यौपाने\nnewa\tनेवा\nnewar\tनेवार\nnewari\tनेवारी\nniharika\tनिहारिका\nnikit\tनिकित\nnipun\tनिपुण\nniraj\tनीरज\nniraula\tनिरौला\nnirmal\tनिर्मल\nnirmala\tनिर्मला\nnischal\tनिश्चल\nnisha\tनिशा\nnitesh\tनितेश\nniti\tनीति\nnurul\tनुरुल\nnuwakot\tनुवाकोट\nojha\tओझा\nokhaldhunga\tओखल्ढुङ्गा\noli\tओली\npaani\tपानी\npaatal\tपातल\npachhai\tपछै\npadam\tपदम\npadariya\tपडरिया\npadma\tपद्मा\npahilo\tपहिलो\npakhapani\tपाखापानी\npalpa\tपाल्पा\npanauti\tपनौती\npanchayat\tपञ्चायत\npanche\tपञ्चे\npanchthar\tपाँचथर\npande\tपाण्डे\npandey\tपाण्डे\npandeya\tपाण्डेय\npaneer\tपनीर\npanta\tपन्त\npantha\tपन्थ\nparajuli\tपराजुली\nparamparagat\tपरम्परागत\nparas\tपारस\nparbat\tपर्वत\nparbati\tपार्वती\nparijat\tपारिजात\nparikrama\tपरिक्रमा\npariwartan\tपरिवर्तन\npariyar\tपरियार\nparopakar\tपरोपकार\nparsa\tपर्सा\nparshuram\tपरशुराम\nparvati\tपार्वती\npashupati\tपशुपति\npashupatinath\tपशुपतिनाथ\npaswan\tपास्वान\npatan\tपाटन\npathak\tपाठक\npathao\tपठाओ\npati\tपति\npatrika\tपत्रिका\npatro\tपात्रो\npaudel\tपौडेल\npaudyal\tपौड्याल\nphewa\tफेवा\nphidim\tफिदिम\nphuyal\tफुयाल\npitambar\tपीताम्बर\npokharathok\tपोखराथोक\npokharel\tपोखरेल\npokhrel\tपोखरेल\npooja\tपूजा\npoudel\tपौडेल\npoudyal\tपौड्याल\npoush\tपौष\nprabhu\tप्रभु\nprabin\tप्रवीण\nprachanda\tप्रचण्ड\npradeep\tप्रदीप\npradesh\tप्रदेश\npradhan\tप्रधान\npradip\tप्रदीप\nprahlad\tप्रह्लाद\nprajatantra\tप्रजातन्त्र\nprajwal\tप्रज्वल\nprakash\tप्रकाश\npramila\tप्रमिला\npramod\tप्रमोद\npranish\tप्रनिश\nprasad\tप्रसाद\nprasai\tप्रसाईं\nprasain\tप्रसाईं\nprasanna\tप्रसन्न\nprashant\tप्रशान्त\npratik\tप्रतीक\npratiksha\tप्रतीक्षा\npratinidhi\tप्रतिनिधि\npravas\tप्रवास\npravin\tप्रवीण\nprawin\tप्रवीण\npreeti\tप्रीति\nprem\tप्रेम\nprithvi\tपृथ्वी\npriti\tप्रीति\npriya\tप्रिया\npriyanka\tप्रियङ्का\nprothom\tप्रोथोम\npuja\tपूजा\npurbeli\tपूर्वेली\npurna\tपूर्ण\npurnima\tपूर्णिमा\npurushottam\tपुरुषोत्तम\npushpa\tपुष्पा\npusta\tपुस्ता\nputalisadak\tपुतलीसडक\npyaj\tप्याज\npyuthan\tप्युठान\nrabi\tरवि\nrabin\tरविन\nrabina\tरविना\nrabindra\tरवीन्द्र\nrachana\tरचना\nradha\tराधा\nradhakrishna\tराधाकृष्ण\nradhe\tराधे\nradheshyam\tराधेश्याम\nradhika\tराधिका\nraghubir\tरघुवीर\nrai\tराई\nraj\tराज\nraja\tराजा\nrajan\tराजन\nrajasthan\tराजस्थान\nrajat\tरजत\nrajbhandari\tराज्भण्डारी\nrajbhandary\tराज्भण्डारी\nrajbiraj\tराजविराज\nrajdevi\tराजदेवी\nrajeev\tराजीव\nrajendra\tराजेन्द्र\nrajesh\tराजेश\nrajiv\tराजीव\nrajniti\tराजनीति\nrajopadhyay\tराजोपाध्याय\nrajopadhyaya\tराजोपाध्याय\nrajshahi\tराजशाही\nraju\tराजु\nrakesh\tराकेश\nraksi\tरक्सी\nram\tराम\nrama\tरमा\nramayan\tरामायण\nramchandra\tरामचन्द्र\nramdas\tरामदास\nramechhap\tरामेछाप\nramesh\tरमेश\nramgram\tरामग्राम\nramji\tरामजी\nramkot\tरामकोट\nrana\tराणा\nrangun\tरङ्गुन\nranjan\tरञ्जन\nranjit\tरञ्जित\nrapti\tराप्ती\nrara\tरारा\nrashmi\tरश्मि\nrashtriya\tराष्ट्रिय\nrastra\tराष्ट्र\nrastriya\tराष्ट्रिय\nrasuwa\tरसुवा\nrasuwagadhi\tरसुवागढी\nratnanagar\tरत्ननगर\nratnapark\tरत्नपार्क\nrato\tरातो\nratopati\tरातोपाटी\nrauniyar\tरौनियार\nrautahat\tरौतहट\nravi\tरवि\nravindra\tरवीन्द्र\nrawal\tरावल\nrawat\tरावत\nrayamajhi\tरायमाझी\nreeva\tरीवा\nregmi\tरेग्मी\nrenuka\tरेणुका\nresham\tरेशम\nrevati\tरेवती\nrijal\tरिजाल\nrimal\tरिमाल\nrishi\tऋषि\nrishikesh\tऋषिकेश\nritu\tऋतु\nriyaj\tरियाज\nrochak\tरोचक\nrohan\tरोहन\nrohit\tरोहित\nrojgar\tरोजगार\nrokaya\tरोकाया\nrolpa\tरोल्पा\nropani\tरोपनी\nroshan\tरोशन\nroti\tरोटी\nrukh\tरुख\nrukshana\tरुक्शना\nrukum\tरुकुम\nrupa\tरूपा\nrupandehi\tरूपन्देही\nsaajh\tसाँझ\nsaajha\tसाझा\nsaakha\tशाखा\nsaathi\tसाथी\nsabanam\tशबनम\nsabha\tसभा\nsabin\tसविन\nsabita\tसविता\nsabitra\tसावित्रा\nsadan\tसदन\nsadhana\tसाधना\nsagar\tसागर\nsagarmatha\tसगरमाथा\nsahadev\tसहदेव\nsahamati\tसहमति\nsahani\tसहनी\nsahayatree\tसहयात्री\nsahil\tसाहिल\nsahitya\tसाहित्य\nsahra\tसहारा\nsajha\tसाझा\nsakhiya\tसखिया\nsalleri\tसल्लेरी\nsalyan\tसल्यान\nsamachaar\tसमाचार\nsamachar\tसमाचार\nsamaj\tसमाज\nsamajbadi\tसमाजवादी\nsamakhusi\tसामाखुसी\nsambad\tसम्बाद\nsameer\tसमीर\nsamiksha\tसमीक्षा\nsamikshya\tसमीक्षा\nsamir\tसमीर\nsamiti\tसमिति\nsamjhana\tसम्झना\nsampada\tसम्पदा\nsampang\tसाम्पाङ\nsamrat\tसम्राट\nsamudrapari\tसमुद्रपारि\nsamundra\tसमुन्द्र\nsandeep\tसन्दीप\nsandes\tसन्देश\nsandesh\tसन्देश\nsandhya\tसन्ध्या\nsandip\tसन्दीप\nsanga\tसँग\nsangeet\tसङ्गीत\nsangeeta\tसङ्गीता\nsangita\tसङ्गीता\nsangraula\tसंग्रौला\nsanjal\tसञ्जाल\nsanjay\tसञ्जय\nsanjeev\tसञ्जीव\nsanjiv\tसञ्जीव\nsanju\tसञ्जु\nsankhuwasabha\tसङ्खुवासभा\nsankranti\tसङ्क्रान्ति\nsansar\tसन्सार\nsantosh\tसन्तोष\nsapana\tसपना\nsapkota\tसाप्कोटा\nsaptari\tसप्तरी\nsarala\tसरला\nsarangi\tसारङ्गी\nsaraswati\tसरस्वती\nsarita\tसरिता\nsarkar\tसरकार\nsarlahi\tसर्लाही\nsarod\tसरोद\nsaroj\tसरोज\nsathi\tसाथी\nsatyal\tसत्याल\nsaud\tसाउद\nsaugat\tसौगात\nsauraha\tसौराहा\nsaurya\tसौर्य\nseri\tसेरी\nsetopati\tसेतोपाटी\nshah\tशाह\nshakti\tशक्ति\nshakya\tशाक्य\nshankar\tशंकर\nshanti\tशान्ति\nsharda\tशार्दा\nsharjah\tशारजाह\nsharma\tशर्मा\nsharmila\tशर्मिला\nshekhar\tशेखर\nsherdhan\tशेर्धन\nsherpa\tशेर्पा\nshesh\tशेष\nshikhar\tशिखर\nshila\tशिला\nshiv\tशिव\nshiva\tशिव\nshivaratri\tशिवरात्रि\nshobha\tशोभा\nshova\tशोभा\nshrawan\tश्रावण\nshreejana\tसृजना\nshrestha\tश्रेष्ठ\nshreya\tश्रेया\nshristi\tसृष्टि\nshukrabar\tशुक्रबार\nshyam\tश्याम\nsiddhartha\tसिद्धार्थ\nsiddhi\tसिद्धि\nsigdel\tसिग्देल\nsikkim\tसिक्किम\nsilwal\tसिल्वाल\nsimle\tसिम्ले\nsimraungadh\tसिम्रौनगढ\nsindhuli\tसिन्धुली\nsindhupalchok\tसिन्धुपाल्चोक\nsindhupalchowk\tसिन्धुपाल्चोक\nsingha\tसिंह\nsinghadurbar\tसिंहदरबार\nsiraha\tसिराहा\nsisau\tसिसौ\nsita\tसीता\nsitaram\tसीताराम\nsitaula\tसिटौला\nsiwalik\tशिवालिक\nsmriti\tस्मृति\nsneha\tस्नेहा\nsolukhumbu\tसोलुखुम्बु\nsombar\tसोमबार\nsonam\tसोनम\nsparsha\tस्पर्श\nsrishti\tसृष्टि\nsubash\tसुवास\nsubba\tसुब्बा\nsubedi\tसुवेदी\nsubha\tसुभा\nsubhash\tसुवास\nsubin\tसुविन\nsudeep\tसुदीप\nsudha\tसुधा\nsudip\tसुदीप\nsudur\tसुदूर\nsudurpaschhim\tसुदूरपश्चिम\nsudurpaschim\tसुदूरपश्चिम\nsudurpashchim\tसुदूरपश्चिम\nsujan\tसुजन\nsujata\tसुजाता\nsuketar\tसुकेटार\nsukraraj\tशुक्रराज\nsukumbasi\tसुकुम्बासी\nsuman\tसुमन\nsumitra\tसुमित्रा\nsunam\tसुनाम\nsunar\tसुनार\nsunil\tसुनिल\nsunita\tसुनिता\nsunsari\tसुन्सरी\nsuraj\tसुरज\nsurendra\tसुरेन्द्र\nsuresh\tसुरेश\nsurkhet\tसुर्खेत\nsuruwal\tसुरुवाल\nsurya\tसूर्य\nsushil\tसुशील\nsushila\tसुशीला\nsushmita\tसुष्मिता\nsusmita\tसुस्मिता\nsuvash\tसुवास\nswar\tस्वर\nswarup\tस्वरूप\nswasthya\tस्वास्थ्य\nswastima\tस्वस्तिमा\nswatantra\tस्वतन्त्र\nswayambhu\tस्वयम्भू\nsweta\tश्वेता\nswostima\tस्वस्तिमा\nsyangja\tस्याङ्जा\nsyangtan\tस्याङ्तान\ntahalka\tतहल्का\ntaja\tताजा\ntamang\tतामाङ\ntanahu\tतनहुँ\ntanahun\tतनहुँ\ntansen\tतानसेन\ntaplejung\tताप्लेजुङ\ntara\tतारा\ntarai\tतराई\ntarakeshwar\tतारकेश्वर\ntaranath\tतारानाथ\ntarkari\tतर्कारी\ntaslima\tतसलीमा\nteej\tतीज\ntehrathum\tतेह्रथुम\ntek\tटेक\ntemal\tतेमाल\nterai\tतराई\nterhathum\tतेह्रथुम\ntesro\tतेस्रो\nthakre\tठाकरे\nthakur\tठाकुर\nthamel\tठमेल\nthapa\tथापा\nthapaliya\tथपलिया\nthapathali\tथापाथली\ntharu\tथारू\ntharuwan\tथारुवान\nthimi\tथिमि\nthoplo\tथोप्लो\ntihar\tतिहार\ntika\tटीका\ntikapur\tटीकापुर\ntilagupha\tतिलागुफा\ntilak\tतिलक\ntimalsina\tतिमल्सिना\ntimilsina\tतिमिल्सिना\ntirtha\tतीर्थ\ntiwari\tतिवारी\ntokha\tटोखा\ntola\tतोला\ntribhuvan\tत्रिभुवन\ntripathi\tत्रिपाठी\ntriratna\tत्रिरत्न\ntrishuli\tत्रिशूली\ntuladhar\tतुलाधर\ntulasi\tतुलसी\ntulsi\tतुल्सी\ntulsipur\tतुल्सीपुर\ntumbahamphe\tतुम्बाहाम्फे\nudayapur\tउदयपुर\nudupi\tउडुपी\nujyaalo\tउज्यालो\nujyalo\tउज्यालो\numesh\tउमेश\nupadhyay\tउपाध्याय\nupadhyaya\tउपाध्याय\nupendra\tउपेन्द्र\nupreti\tउप्रेती\nuprety\tउप्रेती\nurja\tऊर्जा\nurmila\tउर्मिला\nusha\tउषा\nuttam\tउत्तम\nvedic\tबेदिक\nvijay\tविजय\nvijayraj\tविजयराज\nvikash\tविकास\nvishal\tविशाल\nvishnu\tविष्णु\nvishwa\tविश्व\nvivek\tविवेक\nwagle\tवाग्ले\nwaiba\tवाइबा\nwakhet\tवाखेत\nyadav\tयादव\nyagya\tयग्य\nyakha\tयाखा\nyantrik\tयान्त्रिक\nyogesh\tयोगेश\nyonjan\tयोञ्जन\nyonzon\tयोञ्जन\nyubaraj\tयुवराज\nyubraj\tयुवराज\nyugal\tयुगल\nyunus\tयुनुस\nyuva\tयुवा\n";
function nameDeva(w) { const at = NAMES.indexOf("\n" + w + "\t"); return at < 0 ? undefined : NAMES.slice(at + w.length + 2, NAMES.indexOf("\n", at + 1)); }
function lookup(w, k, t) { if (t) { const h = F.thr[t].exact[w] || F.thr[t].key[k]; if (h) return h; } if (F.direct[w]) return F.direct[w]; const n = w && nameDeva(w); if (n) return n; return k ? F.ne[k] : undefined; }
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
  if (!isNegEnVerb(w)) for (const sfx of sfList) if (w.length > sfx.length && w.endsWith(sfx) && sfx[0] in C) { const stem = w.slice(0, -sfx.length); if (stem in G2P_LEX || splitAcronymWord(stem) || stem[stem.length - 1] in C || stem.endsWith("हरू") || stem.endsWith("हरु") || stem.endsWith("ज्यू") || stem.endsWith("ज्यु") || stem.endsWith("बाजी") || stem.endsWith("कर्ता")) return wordToPhones(stem).concat(HEAVY_SFX.has(sfx) ? ["|"] : [], wordToPhones(sfx)); }
  return wordCore(w);
}
const PUNC = {",":",",".":".","।":".","॥":".","?":"?","!":"!",";":";",":":",","—":",","-":","};
function normalize(text, lang) { let t = (SK.spellSigns ? SK.spellSigns(text, true) : text).normalize("NFC").replace(/[\u200d\u200c]/g, ""); t = expandNumbers(t).replace(/\b([A-Z])(?=\s+(?:प्लस|माइनस|शार्प)(?![\u0900-\u097F]))/g, (_, c) => F.letters[c.toLowerCase()]).replace(/\b([vV])(?=\s+[\u0900-\u097F]+\s+डट(?![\u0900-\u097F]))/g, (_, c) => F.letters[c.toLowerCase()]); return t.replace(/[A-Za-z][A-Za-z'~]*/g, m => romanToDeva(m, lang)); }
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
SK.tidy = tidy; SK.nameDeva = nameDeva; SK.contextPhones = contextPhones; SK.inLexicon = w => Object.prototype.hasOwnProperty.call(G2P_LEX, w); SK.splitAcronymWord = splitAcronymWord; SK.textToPhones = textToPhones; SK.textToPhonesAcc = textToPhonesAcc; SK.phoneDm = phoneDm; SK.normalize = normalize; SK.wordToPhones = wordToPhones; SK.encode = ph => ph.map(p => F.symbols.indexOf(p)).filter(i => i >= 0);
window.SK = SK;
