# Sakhiya for NVDA

An add-on that gives the [NVDA](https://www.nvaccess.org/) screen reader two fast, natural voices: **Sakhiya Laya Bilingual**, which reads Nepali and English, and the tiny **Sakhiya 2 Lite** for Nepali on old computers, alongside a dedicated English voice (`english.skv`) for standalone English. The help for users is in [addon/doc/en/readme.html](addon/doc/en/readme.html) and [addon/doc/ne/readme.html](addon/doc/ne/readme.html).

**Status:** 0.11. Every push builds the add-on and drives it on Windows, 64 and 32 bit, with its own DLLs and a pretend sound card. 0.10 was also tested with NVDA's own driver classes.

## Build

```sh
python3 build.py          # -> build/sakhiya-0.11.0.nvda-addon
python3 build.py --clean  # the same, from nothing
```

It needs mingw-w64 (64 and 32 bit), node, and Python with `onnx` and `numpy`. The DLLs, voices and English lexicon are made from this repository and are not checked in. Each voice in `VOICES` is converted from its exported ONNX folder under `../docs/models/` (`sakhiya-laya-bi`, `micro-am2`, `sakhiya-laya-en`). To replace a voice, change its folder there: the add-on sees from the number of symbols in the file whether a voice knows English too.

## How it works

| Part | What it does |
|---|---|
| `engine/` | The speech engine in plain C, about 150 KB with nothing to install. It runs the int8 weights directly, uses AVX2 when the processor has it and SSE2 when not, shares work between cores, and hands out sound while it is still being made. |
| `addon/synthDrivers/sakhiya/__init__.py` | The NVDA driver: settings, and NVDA's speech commands. |
| `addon/synthDrivers/sakhiya/speaker.py` | The speaking thread: cancelling, index marks, pauses, and a store of short things said often. |
| `addon/synthDrivers/sakhiya/text/` | Text to phonemes: Nepali, English, numbers, Nepali in English letters, single characters. |
| `tools/convert_voice.py` | ONNX voice to `.skv`, the engine's format. |
| `tools/build_text.py` | `text/nepali.py` from the training repository's rules, the English lexicon, and the tables the website shares. |
| `tools/build_words.py` | Puts `names.txt` (Nepali names in English letters), `words.txt` and British spellings into the English lexicon. To fix how a name is said, add it to `names.txt`, then run this and `build_text.py`. |

Standalone English phrases and English letters go to `english.skv` (`sakhiya-laya-en`) when English pronunciation is enabled, while mixed Nepali-English sentences stay on `bilingual.skv` (`sakhiya-laya-bi`) so the voice does not switch mid-sentence. Lite (`micro-am2`) knows Nepali only: a phrase with any Devanagari goes to it, and a phrase only in Latin letters goes to `english.skv`, unless it looks like Nepali typed in English letters. Single Nepali words on the bilingual voice are given slightly more time above `1.0x` speed, clamped so they never slow below `1.0x`.

Above 1.25 times normal speed the engine makes speech at 1.25 and shortens the finished frames. At 2 times this gave 15% character errors when read back by Shrota ASR, against 40% when the network itself was asked to speak that fast.

## Speed

Time from NVDA's `speak` to the first sound handed to the player, on a 4 core 2.1 GHz Xeon, 64 bit:

| | short word | sentence of ten words | said before |
|---|---|---|---|
| Sakhiya 2 Lite | 4 ms | 8 ms | under 1 ms |
| Sakhiya Laya Bilingual | 12 ms | 36 ms | under 1 ms |

NVDA's own sound buffer comes on top. On one core without AVX2, a sentence of ten words takes the bilingual voice about 180 ms, so Lite is the one for old computers.

## Test

```sh
./engine/build.sh linux
python3 tests/test_engine.py            # the engine against ONNX Runtime and the website's vocoder
python3 tests/test_text.py [TTS_REPO]   # pronunciation against the website, odd text, index marks
SAKHIYA_LIB=$PWD/build/libsakhiya.so python3 tests/test_driver.py [NVDA/source]
python3 tests/speed.py
python3 tests/listen.py NEPALI_MODEL ENGLISH_MODEL
```

`listen.py` is the one that listens: the add-on speaks, speech recognisers write down what they hear, and it fails when more words are misheard than before. Run it before every release.

With Python 3.14 and NVDA's source, `test_driver.py` uses NVDA's own driver classes; otherwise it uses small stand-ins.

## Licence

The code in this folder is free software: you can redistribute it and change it under the terms of the GNU General Public License as published by the Free Software Foundation, version 2 or (at your option) any later version. It comes without any warranty. See [LICENSE](LICENSE). Copyright (C) 2026 Nikit Hamal.

The voices are separate components under the [Sakhiya Preview Model License](../LICENSE-MODELS.md), for noncommercial use only.
