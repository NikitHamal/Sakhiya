s = open("/work/tts/repo/scripts/v22/v22_snapshot_render.py", encoding="utf8").read()
s = s.replace("/work/v22/", "/work/v23/")
a = s.index('    "tags": ['); b = s.index("],\n}", a)
tags = '''    "tags": ["तिमीले त मलाई हँसाइहाल्यौ <laugh> ल अब काममा लागौं।", "<laugh> हा, यस्तो पनि हुन्छ र!", "ए साँच्चै? <laugh> मलाई त विश्वासै लागेन।",
             "आज त साह्रै थाकियो <sigh> अब आराम गर्नुपर्छ।", "<sigh> के गर्ने त, यस्तै हो।",
             "मैले त्यस्तो भनेको थिइनँ <hmm> तपाईंले गलत बुझ्नुभयो।", "<hmm> त्यो त सोच्नुपर्ने कुरा हो।",
             "के भन्नुभयो <huh> फेरि भन्नुहोस् त।", "<surprise> यति धेरै मान्छे!", "हजुर, बुझें <uhhuh> म अहिल्यै गर्छु।",
             "अनि त्यसपछि के भयो <chuckle> साह्रै अचम्म लाग्यो।", "<chuckle> त्यो त मजाक पो रहेछ।"'''
s = s[:a] + tags + s[b:]
open("/work/tts/repo/scripts/v23/v23_snapshot_render.py", "w", encoding="utf8").write(s); print("snap renderer v23 written")
