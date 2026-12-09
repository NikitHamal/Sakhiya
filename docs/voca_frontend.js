// Sakhiya Nepali front end: text -> phonemes + stress, the same sequence the models were trained on.
(function () {
  const SK = window.SK; if (!SK) return;
  SK.FEATURE_FLAGS = Object.assign({ sharedLinguisticRules: true }, SK.FEATURE_FLAGS || {});
  let LOAN_W = ["आवश्यक", "आवाज", "किवर्ड", "कुवा", "जवाफ", "जुवा", "तिवारी", "देवर", "धुवा", "नवाब", "नेटवर्क", "पासवर्ड", "फायरवाल", "बुवा", "मेवा", "वर्क", "वर्ल्ड", "वाइफाइ", "वाइल्ड", "वाक्य", "वाच", "वाचक", "वाणी", "वातावरण", "वान", "वायु", "वार", "वार्ता", "वालमार्ट", "वालेट", "वाशिंगटन", "वाह", "वाहवाही", "विकिपिडिया", "विकी", "विन्डोज", "वेब", "वेबसाइट", "सफ्टवेयर", "सवाल", "सेवा", "हवाइ", "हवाई", "हार्डवेयर"];
  let EN_KEEP = new Set(["acid", "algebra", "android", "answer", "api", "app", "apps", "assignment", "atm", "atom", "audio", "bbs", "bca", "biology", "bsc", "c++", "calculus", "cee", "cgpa", "chapter", "chatgpt", "chemistry", "cm", "code", "coding", "computer", "cpu", "css", "csv", "dna", "doc", "docx", "download", "electron", "email", "english", "equation", "exam", "facebook", "file", "folder", "formula", "gb", "geometry", "ghz", "github", "gm", "gmail", "google", "gpa", "gpu", "grade", "graph", "hardware", "hdd", "homework", "hr", "html", "http", "https", "hz", "ict", "image", "instagram", "internet", "ioe", "ios", "java", "js", "json", "kb", "kg", "khz", "km", "kotlin", "lan", "lemma", "linux", "login", "logout", "math", "maths", "matrix", "mb", "mcq", "mcqs", "messenger", "mg", "mhz", "ml", "mm", "mock", "model", "molecule", "msc", "neb", "neutron", "npr", "nrs", "numerical", "otp", "paper", "password", "pdf", "php", "physics", "pls", "plz", "ppt", "programming", "proof", "proton", "python", "qr", "question", "quiz", "react", "rna", "rollno", "rs", "science", "screenshot", "signup", "sms", "software", "solution", "sql", "ssd", "syllabus", "tb", "tcp", "teams", "thanks", "theorem", "thx", "tiktok", "tissue", "trigonometry", "twitter", "udp", "ui", "unit", "upload", "url", "usb", "usd", "username", "ux", "vector", "wan", "web", "whatsapp", "wifi", "windows", "www", "xls", "youtube", "zoom"]);
  let NE_SUFFIXES = ["हरूलाई", "हरुलाई", "हरूको", "हरुको", "हरूले", "हरुले", "हरूका", "हरूबाट", "हरूमा", "हरूसँग", "चाहिँ", "जस्ता", "जस्तो", "द्वारा", "देखि", "प्रति", "भन्दा", "बाट", "लाई", "वाला", "सँग", "सँगै", "संग", "सम्म", "हरु", "हरू", "तिर", "पनि", "का", "की", "को", "त", "नै", "मा", "मै", "ले"];
  const STEM2 = ["कारी", "दार", "बाही", "नीति", "तन्त्र", "गन्ज", "घाट", "दान", "वार", "फुक", "फोन", "बुक", "टक", "सफाइ", "बड", "मल", "जल", "चाल", "पात", "काज", "भाउ", "विद्युत", "मन्त्री", "सभा", "पति", "पालिका", "शाला", "वाला", "करी", "नगर", "पुर", "गढ", "कोट", "चोक", "टोल", "बजार", "ग्राम", "बार"].map((s, i) => [s, i]).sort((a, b) => (b[0].length - a[0].length) || (a[1] - b[1])).map(x => x[0]);
  const PAUSE = new Set(["<s>", "</s>", "|", ",", ".", "?", "!", ";"]);
  const BASEV = ["ʌ", "a", "i", "u", "e", "o", "ɛ", "ɔ"], T = "\u0303";   // symbols use base + U+0303 (decomposed) for nasal vowels
  const EN_VOW = ["ɪ", "ʊ", "æ", "ɑ", "ɜ", "ə", "eɪ", "aɪ", "ɔɪ", "aʊ", "oʊ"];
  const VOWELS = new Set(BASEV.concat(BASEV.map(v => v + T)).concat(EN_VOW));
  const BI_SYMS = ["_","|","<s>","</s>",",",".","?","!",";","k","kʰ","g","gʱ","ŋ","ts","tsʰ","dz","dzʱ","ɲ","ʈ","ʈʰ","ɖ","ɖʱ","ɳ","t̪","t̪ʰ","d̪","d̪ʱ","n","p","pʰ","b","bʱ","m","j","r","l","w","ʃ","s","h","ɽ","ɽʱ","z","f","ʌ","a","i","u","e","o","ɛ","ɔ","ʌ̃","ã","ĩ","ũ","ẽ","õ","ɛ̃","ɔ̃","θ","ð","v","ʒ","tʃ","dʒ","ɹ","ɪ","ʊ","æ","ɑ","ɜ","ə","eɪ","aɪ","ɔɪ","aʊ","oʊ"];
  const RAW_EN_LEX = {"a":"ə","an":"ˈæ n","the":"ð ə","and":"ˈæ n d̪","or":"ˈɔ ɹ","but":"b ˈʌ t̪","in":"ˈɪ n","on":"ˈɑ n","at":"ˈæ t̪","to":"t̪ ˈu","for":"f ˈɔ ɹ","of":"ˈʌ v","with":"w ˈɪ ð","without":"w ɪ ð ˈaʊ t̪","from":"f ɹ ˈʌ m","by":"b ˈaɪ","as":"ˈæ z","into":"ˈɪ n t̪ u","through":"θ ɹ ˈu","before":"b ɪ f ˈɔ ɹ","after":"ˈæ f t̪ ə ɹ","about":"ə b ˈaʊ t̪","is":"ˈɪ z","are":"ˈɑ ɹ","am":"ˈæ m","was":"w ˈɑ z","were":"w ˈɜ ɹ","be":"b ˈi","been":"b ˈɪ n","being":"b ˈi ɪ ŋ","have":"h ˈæ v","has":"h ˈæ z","had":"h ˈæ d̪","do":"d̪ ˈu","does":"d̪ ˈʌ z","did":"d̪ ˈɪ d̪","will":"w ˈɪ l","would":"w ˈʊ d̪","can":"k ˈæ n","could":"k ˈʊ d̪","should":"ʃ ˈʊ d̪","may":"m ˈeɪ","might":"m ˈaɪ t̪","i":"ˈaɪ","you":"j ˈu","he":"h ˈi","she":"ʃ ˈi","it":"ˈɪ t̪","we":"w ˈi","they":"ð ˈeɪ","me":"m ˈi","him":"h ˈɪ m","her":"h ˈɜ ɹ","us":"ˈʌ s","them":"ð ˈɛ m","my":"m ˈaɪ","your":"j ˈɔ ɹ","our":"ˈaʊ ə ɹ","their":"ð ˈɛ ɹ","this":"ð ˈɪ s","that":"ð ˈæ t̪","these":"ð ˈi z","those":"ð ˈoʊ z","what":"w ˈʌ t̪","which":"w ˈɪ tʃ","who":"h ˈu","where":"w ˈɛ ɹ","when":"w ˈɛ n","why":"w ˈaɪ","how":"h ˈaʊ","not":"n ˈɑ t̪","no":"n ˈoʊ","yes":"j ˈɛ s","so":"s ˈoʊ","if":"ˈɪ f","then":"ð ˈɛ n","here":"h ˈɪ ɹ","there":"ð ˈɛ ɹ","all":"ˈɔ l","every":"ˈɛ v ɹ i","everyone":"ˈɛ v ɹ i w ˌʌ n","one":"w ˈʌ n","two":"t̪ ˈu","three":"θ ɹ ˈi","four":"f ˈɔ ɹ","five":"f ˈaɪ v","six":"s ˈɪ k s","seven":"s ˈɛ v ə n","eight":"ˈeɪ t̪","nine":"n ˈaɪ n","ten":"t̪ ˈɛ n","thirty":"θ ˈɜ ɹ t̪ i","zero":"z ˈɪ ɹ oʊ","first":"f ˈɜ ɹ s t̪","second":"s ˈɛ k ə n d̪","third":"θ ˈɜ ɹ d̪","hello":"h ə l ˈoʊ","hi":"h ˈaɪ","hey":"h ˈeɪ","welcome":"w ˈɛ l k ə m","morning":"m ˈɔ ɹ n ɪ ŋ","evening":"ˈi v n ɪ ŋ","night":"n ˈaɪ t̪","day":"d̪ ˈeɪ","days":"d̪ ˈeɪ z","week":"w ˈi k","weekend":"w ˈi k ˌɛ n d̪","month":"m ˈʌ n θ","year":"j ˈɪ ɹ","today":"t̪ ə d̪ ˈeɪ","today's":"t̪ ə d̪ ˈeɪ z","tomorrow":"t̪ ə m ˈɑ ɹ oʊ","yesterday":"j ˈɛ s t̪ ə ɹ d̪ eɪ","world":"w ˈɜ ɹ l d̪","nepal":"n ə p ˈɑ l","nepali":"n ə p ˈɑ l i","kathmandu":"k ɑ t̪ m ˈæ n d̪ u","sakhiya":"s ˈʌ kʰ i j a","english":"ˈɪ ŋ g l ɪ ʃ","language":"l ˈæ ŋ g w ɪ dʒ","voice":"v ˈɔɪ s","voices":"v ˈɔɪ s ɪ z","speech":"s p ˈi tʃ","audio":"ˈɔ d̪ i oʊ","sound":"s ˈaʊ n d̪","clean":"k l ˈi n","clear":"k l ˈɪ ɹ","clearly":"k l ˈɪ ɹ l i","fast":"f ˈæ s t̪","slow":"s l ˈoʊ","slowly":"s l ˈoʊ l i","careful":"k ˈɛ ɹ f ə l","carefully":"k ˈɛ ɹ f ə l i","speed":"s p ˈi d̪","quality":"k w ˈɑ l ɪ t̪ i","accurate":"ˈæ k j ə ɹ ə t̪","natural":"n ˈæ tʃ ə ɹ ə l","model":"m ˈɑ d̪ ə l","models":"m ˈɑ d̪ ə l z","ai":"ˌeɪ ˈaɪ","openai":"ˈoʊ p ə n ˌeɪ ˈaɪ","open":"ˈoʊ p ə n","opened":"ˈoʊ p ə n d̪","close":"k l ˈoʊ z","closing":"k l ˈoʊ z ɪ ŋ","window":"w ˈɪ n d̪ oʊ","google":"g ˈu g ə l","gemini":"dʒ ˈɛ m ɪ n aɪ","claude":"k l ˈɔ d̪","gpt":"dʒ i p i t̪ ˈi","tts":"t̪ i t̪ i ˈɛ s","qr":"k j ˈu ˈɑ ɹ","neon":"n ˈi ɑ n","point":"p ˈɔɪ n t̪","pro":"p ɹ ˈoʊ","ultra":"ˈʌ l t̪ ɹ ə","please":"p l ˈi z","send":"s ˈɛ n d̪","report":"ɹ ɪ p ˈɔ ɹ t̪","email":"ˈi m eɪ l","phone":"f ˈoʊ n","smartphone":"s m ˈɑ ɹ t̪ f oʊ n","mobile":"m ˈoʊ b ə l","android":"ˈæ n d̪ ɹ ɔɪ d̪","app":"ˈæ p","application":"ˌæ p l ɪ k ˈeɪ ʃ ə n","software":"s ˈɔ f t̪ w ɛ ɹ","hardware":"h ˈɑ ɹ d̪ w ɛ ɹ","web":"w ˈɛ b","website":"w ˈɛ b s aɪ t̪","browser":"b ɹ ˈaʊ z ə ɹ","offline":"ˈɔ f l aɪ n","online":"ˈɑ n l aɪ n","internet":"ˈɪ n t̪ ə ɹ n ɛ t̪","laptop":"l ˈæ p t̪ ɑ p","computer":"k ə m p j ˈu t̪ ə ɹ","computing":"k ə m p j ˈu t̪ ɪ ŋ","cloud":"k l ˈaʊ d̪","artificial":"ˌɑ ɹ t̪ ɪ f ˈɪ ʃ ə l","intelligence":"ɪ n t̪ ˈɛ l ɪ dʒ ə n s","technology":"t̪ ɛ k n ˈɑ l ə dʒ i","tech":"t̪ ˈɛ k","digital":"d̪ ˈɪ dʒ ɪ t̪ ə l","settings":"s ˈɛ t̪ ɪ ŋ z","setting":"s ˈɛ t̪ ɪ ŋ","turn":"t̪ ˈɜ ɹ n","assistance":"ə s ˈɪ s t̪ ə n s","assistant":"ə s ˈɪ s t̪ ə n t̪","weather":"w ˈɛ ð ə ɹ","stay":"s t̪ ˈeɪ","change":"tʃ ˈeɪ n dʒ","changing":"tʃ ˈeɪ n dʒ ɪ ŋ","learn":"l ˈɜ ɹ n","learning":"l ˈɜ ɹ n ɪ ŋ","bridge":"b ɹ ˈɪ dʒ","traffic":"t̪ ɹ ˈæ f ɪ k","team":"t̪ ˈi m","ship":"ʃ ˈɪ p","shipped":"ʃ ˈɪ p t̪","customer":"k ˈʌ s t̪ ə m ə ɹ","customers":"k ˈʌ s t̪ ə m ə ɹ z","meeting":"m ˈi t̪ ɪ ŋ","start":"s t̪ ˈɑ ɹ t̪","starts":"s t̪ ˈɑ ɹ t̪ s","water":"w ˈɔ t̪ ə ɹ","school":"s k ˈu l","schools":"s k ˈu l z","education":"ˌɛ dʒ ə k ˈeɪ ʃ ə n","foundation":"f aʊ n d̪ ˈeɪ ʃ ə n","healthy":"h ˈɛ l θ i","community":"k ə m j ˈu n ɪ t̪ i","battery":"b ˈæ t̪ ə ɹ i","last":"l ˈæ s t̪","lasts":"l ˈæ s t̪ s","single":"s ˈɪ ŋ g ə l","charge":"tʃ ˈɑ ɹ dʒ","scan":"s k ˈæ n","download":"d̪ ˈaʊ n l oʊ d̪","read":"ɹ ˈɛ d̪","reading":"ɹ ˈi d̪ ɪ ŋ","chapter":"tʃ ˈæ p t̪ ə ɹ","simple":"s ˈɪ m p ə l","available":"ə v ˈeɪ l ə b ə l","market":"m ˈɑ ɹ k ɪ t̪","high":"h ˈaɪ","higher":"h ˈaɪ ə ɹ","announcement":"ə n ˈaʊ n s m ə n t̪","announced":"ə n ˈaʊ n s t̪","call":"k ˈɔ l","calling":"k ˈɔ l ɪ ŋ","help":"h ˈɛ l p","release":"ɹ ɪ l ˈi s","source":"s ˈɔ ɹ s","leave":"l ˈi v","leaves":"l ˈi v z","platform":"p l ˈæ t̪ f ɔ ɹ m","patience":"p ˈeɪ ʃ ə n s","practice":"p ɹ ˈæ k t̪ ɪ s","run":"ɹ ˈʌ n","runs":"ɹ ˈʌ n z","running":"ɹ ˈʌ n ɪ ŋ","entirely":"ɪ n t̪ ˈaɪ ə ɹ l i","festival":"f ˈɛ s t̪ ɪ v ə l","begin":"b ɪ g ˈɪ n","begins":"b ɪ g ˈɪ n z","whole":"h ˈoʊ l","city":"s ˈɪ t̪ i","ready":"ɹ ˈɛ d̪ i","remember":"ɹ ɪ m ˈɛ m b ə ɹ","save":"s ˈeɪ v","still":"s t̪ ˈɪ l","doctor":"d̪ ˈɑ k t̪ ə ɹ","doctors":"d̪ ˈɑ k t̪ ə ɹ z","recommend":"ˌɹ ɛ k ə m ˈɛ n d̪","walk":"w ˈɔ k","walking":"w ˈɔ k ɪ ŋ","minute":"m ˈɪ n ɪ t̪","minutes":"m ˈɪ n ɪ t̪ s","company":"k ˈʌ m p ə n i","record":"ɹ ˈɛ k ə ɹ d̪","growth":"g ɹ ˈoʊ θ","quarter":"k w ˈɔ ɹ t̪ ə ɹ","speak":"s p ˈi k","speaking":"s p ˈi k ɪ ŋ","beep":"b ˈi p","password":"p ˈæ s w ɜ ɹ d̪","class":"k l ˈæ s","launch":"l ˈɔ n tʃ","design":"d̪ ɪ z ˈaɪ n","facebook":"f ˈeɪ s b ʊ k","photo":"f ˈoʊ t̪ oʊ","post":"p ˈoʊ s t̪","top":"t̪ ˈɑ p","headline":"h ˈɛ d̪ l aɪ n","headlines":"h ˈɛ d̪ l aɪ n z","budget":"b ˈʌ dʒ ɪ t̪","bank":"b ˈæ ŋ k","banking":"b ˈæ ŋ k ɪ ŋ","service":"s ˈɜ ɹ v ɪ s","free":"f ɹ ˈi","trial":"t̪ ɹ ˈaɪ ə l","project":"p ɹ ˈɑ dʒ ɛ k t̪","install":"ɪ n s t̪ ˈɔ l","restart":"ɹ i s t̪ ˈɑ ɹ t̪","interview":"ˈɪ n t̪ ə ɹ v j u","broadcast":"b ɹ ˈɔ d̪ k æ s t̪","synthesis":"s ˈɪ n θ ə s ɪ s","instant":"ˈɪ n s t̪ ə n t̪","going":"g ˈoʊ ɪ ŋ","go":"g ˈoʊ","come":"k ˈʌ m","make":"m ˈeɪ k","made":"m ˈeɪ d̪","good":"g ˈʊ d̪","great":"g ɹ ˈeɪ t̪","best":"b ˈɛ s t̪","better":"b ˈɛ t̪ ə ɹ","new":"n ˈu","next":"n ˈɛ k s t̪","time":"t̪ ˈaɪ m","text":"t̪ ˈɛ k s t̪","pm":"p i ˈɛ m","news":"n ˈu z","update":"ˈʌ p d̪ eɪ t̪","system":"s ˈɪ s t̪ ə m","test":"t̪ ˈɛ s t̪","testing":"t̪ ˈɛ s t̪ ɪ ŋ","check":"tʃ ˈɛ k","data":"d̪ ˈeɪ t̪ ə","train":"t̪ ɹ ˈeɪ n","training":"t̪ ɹ ˈeɪ n ɪ ŋ","server":"s ˈɜ ɹ v ə ɹ","code":"k ˈoʊ d̪","switch":"s w ˈɪ tʃ","switching":"s w ˈɪ tʃ ɪ ŋ","sentence":"s ˈɛ n t̪ ə n s","perfect":"p ˈɜ ɹ f ɪ k t̪","perfectly":"p ˈɜ ɹ f ɪ k t̪ l i","work":"w ˈɜ ɹ k","working":"w ˈɜ ɹ k ɪ ŋ","user":"j ˈu z ə ɹ","users":"j ˈu z ə ɹ z","people":"p ˈi p ə l","very":"v ˈɛ ɹ i","much":"m ˈʌ tʃ","more":"m ˈɔ ɹ","only":"ˈoʊ n l i","like":"l ˈaɪ k","want":"w ˈɑ n t̪","need":"n ˈi d̪","know":"n ˈoʊ","think":"θ ˈɪ ŋ k","thank":"θ ˈæ ŋ k","thanks":"θ ˈæ ŋ k s","sorry":"s ˈɑ ɹ i","live":"l ˈaɪ v","tiny":"t̪ ˈaɪ n i","small":"s m ˈɔ l","history":"h ˈɪ s t̪ ə ɹ i","device":"d̪ ɪ v ˈaɪ s","devices":"d̪ ɪ v ˈaɪ s ɪ z","memory":"m ˈɛ m ə ɹ i","pixel":"p ˈɪ k s ə l","exact":"ɪ g z ˈæ k t̪","real":"ɹ ˈi ə l","stream":"s t̪ ɹ ˈi m","streaming":"s t̪ ɹ ˈi m ɪ ŋ","video":"v ˈɪ d̪ i oʊ","youtube":"j ˈu t̪ u b","github":"g ˈɪ t̪ h ʌ b","cpu":"s i p i j ˈu","gpu":"dʒ i p i j ˈu","ram":"ɹ ˈæ m","kb":"k eɪ b ˈi","mb":"ɛ m b ˈi"};
  const ROMAN_NE_HINTS = new Set(["aaja","ani","bata","bholi","bihana","cha","chaina","chan","chha","chhaina","chhan","chhu","chu","desh","dhanyabad","dherai","ekdam","garchhu","garchu","gareko","garne","garnu","garyo","gau","gaun","ghar","hain","haina","hajur","hamro","hijo","ho","hoina","hudaina","huncha","hunchha","hunxa","kaam","kahile","kasari","kasto","kata","kathmandu","kati","ke","kina","ko","kura","lai","le","ma","mero","mitho","namaste","naya","nepal","nepalma","pani","purano","ra","ramro","sakhiya","sanga","sanjh","sano","sathi","tapai","tapain","tar","tara","thau","thaun","thulo","timro"]);
  const EN_TO_NE63 = {"θ":["t̪ʰ"],"ð":["d̪"],"v":["w"],"ʒ":["dz"],"tʃ":["ts"],"dʒ":["dz"],"ɹ":["r"],"ɪ":["i"],"ʊ":["u"],"æ":["ɛ"],"ɑ":["a"],"ɜ":["ʌ"],"ə":["ʌ"],"eɪ":["e"],"aɪ":["a","i"],"ɔɪ":["ɔ","i"],"aʊ":["a","u"],"oʊ":["o"]};
  const EN_LEX = {};
  for (const [k, spec] of Object.entries(RAW_EN_LEX)) {
    EN_LEX[k] = spec.split(/\s+/).filter(Boolean).map(tok => tok.startsWith("ˈ") ? [tok.slice(1), 1] : (tok.startsWith("ˌ") ? [tok.slice(1), 2] : [tok, 0]));
  }
  let PREV_V = new Set(["ा", "े", "ो", "ौ", "ै", "अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ"]);
  function setLinguisticRules(rules) {
    if (!rules || typeof rules !== "object") return;
    SK.LINGUISTIC_RULES = rules;
    if (Array.isArray(rules.va_loanword_exceptions)) LOAN_W = rules.va_loanword_exceptions.slice();
    if (Array.isArray(rules.va_prev_vowels)) PREV_V = new Set(rules.va_prev_vowels);
    if (Array.isArray(rules.english_keep_list)) EN_KEEP = new Set(rules.english_keep_list.map(w => String(w).toLowerCase()));
    if (rules.nepali_suffixes && Array.isArray(rules.nepali_suffixes.devanagari)) NE_SUFFIXES = rules.nepali_suffixes.devanagari.slice();
  }
  async function loadLinguisticRules(url = "data/linguistic-rules.v1.json") {
    const r = await fetch(url);
    if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
    const rules = await r.json();
    setLinguisticRules(rules);
    return rules;
  }
  function shouldMapVaToBa(w, charIdx) {
    w = String(w || "").normalize("NFC");
    if (!w || !w.includes("व") || LOAN_W.some(lw => w.startsWith(lw))) return false;
    const ch = Array.from(w);
    if (charIdx < 0 || charIdx >= ch.length || ch[charIdx] !== "व") return false;
    const pv = charIdx > 0 ? ch[charIdx - 1] : "";
    return pv !== "्" && !PREV_V.has(pv);
  }
  function isEnglishKeep(word) {
    const w = String(word || "").replace(/^[^A-Za-z0-9+]+|[^A-Za-z0-9+]+$/g, "").toLowerCase();
    return !!w && EN_KEEP.has(w);
  }
  function v4(w) {
    w = w.normalize("NFC").trim(); if (!w) return [];
    if (w === "बाह्र") return ["b", "a", "r", "ʌ"]; if (w === "तेह्र") return ["t̪", "e", "r", "ʌ"]; if (w === "सोह्र") return ["s", "o", "r", "ʌ"];
    if (w === "चिह्न") return ["ts", "i", "n", "h", "ʌ"];
    if (w === "सिंह") return ["s", "i", "ŋ", "h", "ʌ"];
    if (w.startsWith("सिंह")) return ["s", "i", "ŋ", "h", "ʌ"].concat(v4(w.slice(4)));
    if (w === "खर्च") return ["kʰ", "ʌ", "r", "ts", "ʌ"];
    if (w !== "गणतन्त्र") {
      for (const s2 of STEM2) {
        if (w.length >= s2.length + 2 && w.endsWith(s2)) {
          const stem1 = w.slice(0, w.length - s2.length);
          if (!stem1.endsWith("्") && stem1.length >= 2) {
            if (s2 === "कारी" && stem1 === "सर") return ["s", "ʌ", "r", "k", "a", "r", "i"];
            let p1 = v4(stem1);
            if (p1.length && p1[p1.length - 1] === "ʌ" && ["जान", "मान", "तान", "खान"].includes(stem1)) p1 = p1.slice(0, -1);
            return p1.concat(v4(s2));
          }
        }
      }
    }
    if (w.includes("ज्ञ")) {
      if (w === "ज्ञान") return ["g", "j", "a" + T, "n"];
      if (w === "संज्ञा") return ["s", "ʌ", "ŋ", "g", "j", "a"];
      const ph = v4(w.split("ज्ञ").join("ग्य"));
      if (w.endsWith("ज्ञ") && (!ph.length || ph[ph.length - 1] !== "ʌ")) ph.push("ʌ");
      return ph;
    }
    if (w.includes("ं")) { w = w.replace(/ंव/g, "म्ब").replace(/ं(?=[सशर])/g, "न्"); }
    if (w.includes("व") && !LOAN_W.some(lw => w.startsWith(lw))) {
      const ch = Array.from(w);
      for (let i = 0; i < ch.length; i++) {
        if (shouldMapVaToBa(w, i)) ch[i] = "ब";
      }
      w = ch.join("");
    }
    const ph = SK.wordToPhones(w).slice();
    if (w.endsWith("ह") && w !== "वाह" && ph.length && ph[ph.length - 1] === "h") ph.push("ʌ");
    return ph;
  }
  // text -> { sym: ["<s>", ..., "</s>"], stress: [...] } (token-aligned; unknown symbols dropped like SYM2ID filtering in Python)
  function vocaSymbols(text, lang) {
    let t = SK.normalize(text || "", lang || "ne");
    t = t.replace(/[।॥]/g, " . ").replace(/,/g, " , ").replace(/;/g, " ; ").replace(/\?/g, " ? ").replace(/!/g, " ! ").replace(/[—–]/g, " , ");
    const known = new Set(SK.F.symbols);
    const sym = ["<s>"], st = [0], words = [];
    for (const p of t.split(/\s+/).filter(Boolean)) {
      if (p.length === 1 && ",.?!;".includes(p)) {
        const last = sym[sym.length - 1];
        if (last === "|") sym[sym.length - 1] = p; else if (!PAUSE.has(last)) { sym.push(p); st.push(0); }
        continue;
      }
      const wc = p.replace(/[^\u0900-\u097F]/g, ""); if (!wc) continue;
      if (!PAUSE.has(sym[sym.length - 1])) { sym.push("|"); st.push(0); }
      const phs = v4(wc); let seen = false; const spanA = sym.length;
      for (let i = 0; i < phs.length; i++) {
        const ph = phs[i]; if (!known.has(ph)) continue;
        sym.push(ph);
        if (VOWELS.has(ph)) { if (ph.includes(T)) st.push(2); else if (!seen) { st.push(1); seen = true; } else st.push(0); }
        else if (i + 1 < phs.length && phs[i + 1] === ph) st.push(2); else st.push(0);
      }
      words.push([wc, spanA, sym.length]);
    }
    if (sym.length > 1 && sym[sym.length - 1] === "|") { sym.pop(); st.pop(); }
    sym.push("</s>"); st.push(0);
    return { sym, stress: st, words: words.filter(w => w[1] < sym.length - 1 && w[2] > w[1]).map(w => [w[0], w[1], Math.min(w[2], sym.length - 1)]) };
  }
  function isEnglishWord(word, contextHasDeva = false, contextHasEn = false) {
    const w = String(word || "").replace(/[^A-Za-z']/g, "").toLowerCase();
    if (!w) return false;
    if (SK.FEATURE_FLAGS.sharedLinguisticRules && isEnglishKeep(word)) return true;
    if (ROMAN_NE_HINTS.has(w)) return !!(contextHasEn && !contextHasDeva && w in EN_LEX);
    if (w in EN_LEX) return true;
    if (/(chh|chha|chhu|haru|lai|bata|sanga|eko|inchha|hunch)$/.test(w) && !contextHasDeva) return false;
    if (word === word.toUpperCase() && word !== word.toLowerCase() && w.length >= 2 && w.length <= 5) return true;
    if (["tion","sion","ght","ough","qu","kn","wr","oo","ee","ck","dge","tch","x","v","z","f","w"].some(c => w.includes(c))) return true;
    return !!(contextHasDeva || contextHasEn);
  }
  function enLtsWord(word) {
    const w = String(word || "").toLowerCase().replace(/^'+|'+$/g, "");
    if (!w) return [];
    if (w in EN_LEX) return EN_LEX[w].map(x => [x[0], x[1]]);
    if (w.length <= 4 && !/[aeiouy]/.test(w)) {
      const letMap = {b:"b i",c:"s i",d:"d̪ i",f:"ɛ f",g:"dʒ i",h:"eɪ tʃ",j:"dʒ eɪ",k:"k eɪ",l:"ɛ l",m:"ɛ m",n:"ɛ n",p:"p i",q:"k j u",r:"ɑ ɹ",s:"ɛ s",t:"t̪ i",v:"v i",w:"d̪ ʌ b ə l j u",x:"ɛ k s",z:"z i"};
      const seq = []; for (const ch of w) seq.push(...(letMap[ch] || ch).split(" "));
      const vset = new Set(["i","u","eɪ","ɑ","ɛ","ʌ","ə"]); let lastV = -1;
      for (let i = 0; i < seq.length; i++) if (vset.has(seq[i])) lastV = i;
      return seq.map((p, i) => [p, i === lastV ? 1 : 0]);
    }
    for (const [sfx, addP] of [["ing", [["ɪ",0],["ŋ",0]]], ["ness", [["n",0],["ə",0],["s",0]]], ["ment", [["m",0],["ə",0],["n",0],["t̪",0]]], ["ly", [["l",0],["i",0]]], ["er", [["ə",0],["ɹ",0]]], ["ed", [["d̪",0]]]]) {
      if (w.length > sfx.length + 2 && w.endsWith(sfx)) {
        const rt = w.slice(0, -sfx.length);
        if (rt in EN_LEX) return EN_LEX[rt].concat(addP);
        if ((rt + "e") in EN_LEX) return EN_LEX[rt + "e"].concat(addP);
        if (rt.length >= 3 && rt[rt.length - 1] === rt[rt.length - 2] && (rt.slice(0, -1) in EN_LEX)) return EN_LEX[rt.slice(0, -1)].concat(addP);
      }
    }
    if (w.length > 3 && w.endsWith("s") && !w.endsWith("ss") && !w.endsWith("us") && !w.endsWith("is") && (w.slice(0, -1) in EN_LEX)) {
      const base = EN_LEX[w.slice(0, -1)].map(x => [x[0], x[1]]);
      const lc = base.length ? base[base.length - 1][0] : "";
      if (["s","z","ʃ","ʒ","tʃ","dʒ"].includes(lc)) return base.concat([["ɪ",0],["z",0]]);
      if (["p","t̪","k","f","θ"].includes(lc)) return base.concat([["s",0]]);
      return base.concat([["z",0]]);
    }
    const phones = [], n = w.length;
    const silentE = n >= 4 && w.endsWith("e") && !"aeiouy".includes(w[n - 2]) && "aeiou".includes(w[n - 3]);
    const end = silentE ? n - 1 : n;
    let i = 0;
    const thD = new Set(["the","this","that","they","them","then","there"]);
    while (i < end) {
      const rem = w.slice(i, end);
      if (rem.startsWith("tion")) { phones.push("ʃ","ə","n"); i += 4; continue; }
      if (rem.startsWith("sion")) { phones.push("ʒ","ə","n"); i += 4; continue; }
      if (rem.startsWith("ture")) { phones.push("tʃ","ə","ɹ"); i += 4; continue; }
      if ((rem.startsWith("ance") || rem.startsWith("ence")) && i + 4 === n) { phones.push("ə","n","s"); i += 4; continue; }
      if (rem.startsWith("igh")) { phones.push("aɪ"); i += 3; continue; }
      if (rem.startsWith("tch")) { phones.push("tʃ"); i += 3; continue; }
      if (rem.startsWith("dge")) { phones.push("dʒ"); i += 3; continue; }
      if (rem.startsWith("ing") && i + 3 === end) { phones.push("ɪ","ŋ"); i += 3; continue; }
      if (i === 0 && /^(kn|gn|wr)/.test(rem)) { phones.push("kg".includes(rem[0]) ? "n" : "ɹ"); i += 2; continue; }
      if (rem.startsWith("qu")) { phones.push("k","w"); i += 2; continue; }
      if (rem.startsWith("ph")) { phones.push("f"); i += 2; continue; }
      if (rem.startsWith("sh")) { phones.push("ʃ"); i += 2; continue; }
      if (rem.startsWith("ch")) { phones.push("tʃ"); i += 2; continue; }
      if (rem.startsWith("th")) { phones.push((i === 0 && thD.has(w)) ? "ð" : "θ"); i += 2; continue; }
      if (rem.startsWith("ng")) { phones.push("ŋ"); i += 2; continue; }
      if (rem.startsWith("ee") || rem.startsWith("ea")) { phones.push("i"); i += 2; continue; }
      if (rem.startsWith("oo")) { phones.push("u"); i += 2; continue; }
      if (rem.startsWith("ai") || rem.startsWith("ay")) { phones.push("eɪ"); i += 2; continue; }
      if (rem.startsWith("oa") || rem.startsWith("ow")) { phones.push("oʊ"); i += 2; continue; }
      if (rem.startsWith("ou")) { phones.push("aʊ"); i += 2; continue; }
      if (rem.startsWith("oi") || rem.startsWith("oy")) { phones.push("ɔɪ"); i += 2; continue; }
      if (rem.startsWith("au") || rem.startsWith("aw")) { phones.push("ɔ"); i += 2; continue; }
      if (rem.startsWith("ar")) { phones.push("ɑ","ɹ"); i += 2; continue; }
      if (rem.startsWith("or")) { phones.push("ɔ","ɹ"); i += 2; continue; }
      if (/^(er|ir|ur)/.test(rem)) { phones.push("ɜ","ɹ"); i += 2; continue; }
      const ch = w[i], nxt = i + 1 < end ? w[i + 1] : "";
      if (ch === "c") phones.push("eiy".includes(nxt) ? "s" : "k");
      else if (ch === "g") phones.push(("eiy".includes(nxt) && i > 0) ? "dʒ" : "g");
      else if (ch === "x") phones.push("k","s");
      else if (ch === "q") phones.push("k");
      else if (ch === "t" || ch === "d") phones.push(ch === "t" ? "t̪" : "d̪");
      else if (ch === "r") phones.push("ɹ");
      else if (ch === "y") phones.push(i === 0 ? "j" : "i");
      else if (ch === "a") phones.push((silentE && i === end - 2) ? "eɪ" : "æ");
      else if (ch === "e") phones.push((silentE && i === end - 2) ? "i" : "ɛ");
      else if (ch === "i") phones.push((silentE && i === end - 2) ? "aɪ" : "ɪ");
      else if (ch === "o") phones.push((silentE && i === end - 2) ? "oʊ" : "ɑ");
      else if (ch === "u") phones.push((silentE && i === end - 2) ? "u" : "ʌ");
      else if ("bfhklmnpsvwz".includes(ch)) { if (!phones.length || phones[phones.length - 1] !== ch) phones.push(ch); }
      else if (ch === "j") phones.push("dʒ");
      i += 1;
    }
    const enVows = new Set(["i","u","e","o","a","ʌ","ɛ","ɔ","ɪ","ʊ","æ","ɑ","ɜ","ə","eɪ","aɪ","ɔɪ","aʊ","oʊ"]);
    let stressed = false;
    return phones.map(p => { if (enVows.has(p) && !stressed) { stressed = true; return [p, 1]; } return [p, 0]; });
  }
  function enWordToIpa(word, targetVocab = "bi81") {
    const seq = enLtsWord(word);
    if (targetVocab !== "ne63") return seq.filter(([p]) => BI_SYMS.includes(p));
    const neSet = new Set(SK.F.symbols), out = [];
    for (const [p, st] of seq) {
      if (p in EN_TO_NE63) EN_TO_NE63[p].forEach((mp, j) => { if (neSet.has(mp)) out.push([mp, j === 0 ? st : 0]); });
      else if (neSet.has(p)) out.push([p, st]);
    }
    return out;
  }
  function vocaSymbolsBi(text, lang = "auto", vocabSymbols = null) {
    const origRaw = String(text || "").normalize("NFC");
    const hasDeva = /[\u0900-\u097F]/.test(origRaw);
    const latinWords = origRaw.match(/[A-Za-z][A-Za-z'\-]*/g) || [];
    const hasEnClause = latinWords.some(lw => isEnglishWord(lw, false, false));
    const raw = SK.expandNumbers ? SK.expandNumbers(origRaw) : origRaw;
    const pre = raw.replace(/[।॥]/g, " . ").replace(/,/g, " , ").replace(/;/g, " ; ").replace(/\?/g, " ? ").replace(/!/g, " ! ").replace(/[—–]/g, " , ");
    const symList = vocabSymbols && vocabSymbols.length ? vocabSymbols : BI_SYMS;
    const known = new Set(symList), targetVocab = symList.length >= 79 ? "bi81" : "ne63";
    const sym = ["<s>"], st = [0], words = [];
    for (const piece of pre.split(/\s+/).filter(Boolean)) {
      if (",.?!;".includes(piece) && piece.length === 1) {
        const last = sym[sym.length - 1];
        if (last === "|") sym[sym.length - 1] = piece; else if (!PAUSE.has(last)) { sym.push(piece); st.push(0); }
        continue;
      }
      const mTrail = piece.match(/^(.+?)([.,?!;]+)$/);
      const corePiece = mTrail ? mTrail[1] : piece, trailPunc = mTrail ? mTrail[2][0] : "";
      const isLatin = /^[A-Za-z][A-Za-z'\-]*$/.test(corePiece);
      const useEn = isLatin && (lang === "en" || ((lang === "auto" || lang === "ne") && isEnglishWord(corePiece, hasDeva, hasEnClause)));
      if (useEn) {
        const enSeq = enWordToIpa(corePiece, targetVocab);
        if (enSeq.length) {
          if (!PAUSE.has(sym[sym.length - 1])) { sym.push("|"); st.push(0); }
          const spanA = sym.length;
          for (const [ph, vst] of enSeq) if (known.has(ph)) { sym.push(ph); st.push(vst); }
          words.push([corePiece, spanA, sym.length]);
        }
      } else {
        const normPiece = SK.normalize(corePiece, (lang === "auto" || lang === "en") ? "ne" : lang);
        for (const sub of normPiece.split(/\s+/).filter(Boolean)) {
          const wc = sub.replace(/[^\u0900-\u097F]/g, ""); if (!wc) continue;
          if (!PAUSE.has(sym[sym.length - 1])) { sym.push("|"); st.push(0); }
          const phs = v4(wc); let seen = false; const spanA = sym.length;
          for (let i = 0; i < phs.length; i++) {
            const ph = phs[i]; if (!known.has(ph)) continue;
            sym.push(ph);
            if (VOWELS.has(ph)) { if (ph.includes(T)) st.push(2); else if (!seen) { st.push(1); seen = true; } else st.push(0); }
            else if (i + 1 < phs.length && phs[i + 1] === ph) st.push(2); else st.push(0);
          }
          words.push([wc, spanA, sym.length]);
        }
      }
      if (trailPunc && ",.?!;".includes(trailPunc)) {
        const last = sym[sym.length - 1];
        if (last === "|") sym[sym.length - 1] = trailPunc; else if (!PAUSE.has(last)) { sym.push(trailPunc); st.push(0); }
      }
    }
    if (sym.length > 1 && sym[sym.length - 1] === "|") { sym.pop(); st.pop(); }
    sym.push("</s>"); st.push(0);
    return { sym, stress: st, words: words.filter(w => w[1] < sym.length - 1 && w[2] > w[1]).map(w => [w[0], w[1], Math.min(w[2], sym.length - 1)]) };
  }
  SK.v4Word = v4; SK.vocaSymbols = vocaSymbols; SK.vocaSymbolsBi = vocaSymbolsBi; SK.BILINGUAL_SYMBOLS = BI_SYMS;
  SK.setLinguisticRules = setLinguisticRules; SK.loadLinguisticRules = loadLinguisticRules;
  SK.shouldMapVaToBa = shouldMapVaToBa; SK.isEnglishKeep = isEnglishKeep; SK.isEnglishWord = isEnglishWord;
  SK.getNepaliSuffixes = () => NE_SUFFIXES.slice();
})();
