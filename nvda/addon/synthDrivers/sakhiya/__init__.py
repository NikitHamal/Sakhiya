# Sakhiya: natural Nepali speech for NVDA
# Copyright (C) 2026 Nikit Hamal. GPL version 2 or later, see LICENSE; the voices have their own licence, see LICENSE-MODELS.md.
"""NVDA synthesizer driver for the Sakhiya Laya Bilingual and Sakhiya 2 Lite voices."""
import os
import unicodedata
from collections import OrderedDict

import addonHandler
import config
import languageHandler
import nvwave
from logHandler import log
from speech.commands import (
    BreakCommand,
    CharacterModeCommand,
    IndexCommand,
    LangChangeCommand,
    PhonemeCommand,
    PitchCommand,
    RateCommand,
    VolumeCommand,
)
from synthDriverHandler import SynthDriver as BaseDriver
from synthDriverHandler import VoiceInfo, synthDoneSpeaking, synthIndexReached

try:
    from autoSettingsUtils.driverSetting import BooleanDriverSetting
except ImportError:
    from driverHandler import BooleanDriverSetting

from . import engine
from .speaker import SAMPLE_RATE, Settings, Speaker

try:
    addonHandler.initTranslation()
except addonHandler.AddonError:
    pass  # run from NVDA's scratchpad folder: no translations

RATE_BOOST = 2.0
_VOICE_KEYS = ("bilingual", "lite")
_GONE = {"laya": "bilingual"}  # voices of earlier versions, which may still be in the saved settings


def speed_of(rate, boost):
    """0 is slow and clear, 50 brisk, 100 fast; with boost up to twice that."""
    return 0.6 * (2.8 / 0.6) ** (rate / 100.0) * (RATE_BOOST if boost else 1.0)


class SynthDriver(BaseDriver):
    name = "sakhiya"
    # Translators: the name of the synthesizer, as shown in NVDA's list of synthesizers.
    description = _("Sakhiya (natural Nepali)")

    supportedSettings = [
        BaseDriver.VoiceSetting(),
        BaseDriver.RateSetting(),
        BaseDriver.RateBoostSetting(),
        BaseDriver.PitchSetting(),
        BaseDriver.InflectionSetting(),
        BaseDriver.VolumeSetting(),
        # Translators: a check box in the voice settings. When it is off, English words are read with Nepali pronunciation.
        BooleanDriverSetting("englishVoice", _("Read &English with English pronunciation"), availableInSettingsRing=True, displayName=_("English pronunciation"), defaultVal=True),
    ]
    supportedCommands = {IndexCommand, CharacterModeCommand, LangChangeCommand, BreakCommand, PitchCommand, RateCommand, VolumeCommand, PhonemeCommand}
    supportedNotifications = {synthIndexReached, synthDoneSpeaking}

    @classmethod
    def check(cls):
        return os.path.isfile(engine.LIBRARY) and any(os.path.isfile(engine.voice_path(key)) for key in _VOICE_KEYS)

    def __init__(self):
        super(SynthDriver, self).__init__()
        available = self._getAvailableVoices()
        if not available:
            raise RuntimeError("No Sakhiya voice files found")
        self._voice, self._rate, self._rateBoost = next(iter(available)), 50, False
        self._pitch, self._inflection, self._volume, self._englishVoice = 50, 50, 100, True
        try:
            device = config.conf["audio"]["outputDevice"]
        except KeyError:
            device = config.conf["speech"]["outputDevice"]  # before NVDA 2025.1
        player = nvwave.WavePlayer(channels=1, samplesPerSec=SAMPLE_RATE, bitsPerSample=16, outputDevice=device)
        self._speaker = Speaker(
            player,
            on_index=lambda index: synthIndexReached.notify(synth=self, index=index),
            on_done=lambda: synthDoneSpeaking.notify(synth=self),
            on_error=lambda: log.error("Sakhiya could not speak", exc_info=True),
            voice=self._voice,
        )
        log.info("Sakhiya engine: %s bit, %s", engine.BITS, self._speaker._lib.sk_cpu().decode("ascii"))

    def terminate(self):
        super(SynthDriver, self).terminate()
        self._speaker.close()

    # ---- speaking ----

    def _settings(self, change, fallback):
        """change: rate, pitch and volume asked for inside this utterance, such as a higher pitch for capitals."""
        pitch = change.get("pitch", self._pitch)
        return Settings(
            voice=self._voice,
            english_voice=self._englishVoice,
            fallback=fallback,
            speed=speed_of(change.get("rate", self._rate), self._rateBoost),
            pitch=2.0 ** ((pitch - 50) / 100.0 * 1.2),
            expression=self._inflection / 50.0,
            gain=(change.get("volume", self._volume) / 100.0) ** 1.5,
        )

    def speak(self, speechSequence):
        own = "ne" if languageHandler.getLanguage().startswith("ne") else "en"
        items, change = [], {}
        kind, parts, fallback = "text", [], own
        has_char_mode = any(isinstance(item, CharacterModeCommand) for item in speechSequence)
        all_text = "".join(
            item if isinstance(item, str) else item.text
            for item in speechSequence
            if isinstance(item, str) or (isinstance(item, PhonemeCommand) and item.text)
        ).strip()
        single_char = not has_char_mode and len(all_text) == 1 and not unicodedata.category(all_text).startswith("P")

        def flush():
            if not parts:
                return
            words = "".join(p for p in parts if not isinstance(p, int)).strip()
            standalone = single_char and len(words) == 1
            items.append(("characters" if standalone else kind, list(parts), self._settings(change, fallback)))
            del parts[:]

        for item in speechSequence:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, IndexCommand):
                parts.append(int(item.index))
            elif isinstance(item, CharacterModeCommand):
                flush()
                kind = "characters" if item.state else "text"
            elif isinstance(item, LangChangeCommand):
                lang = own if not item.lang else "ne" if item.lang.lower().startswith("ne") else "en"
                if lang != fallback:
                    flush()
                    fallback = lang
            elif isinstance(item, BreakCommand):
                flush()
                items.append(("break", item.time))
            elif isinstance(item, (PitchCommand, RateCommand, VolumeCommand)):
                flush()
                if item.isDefault:
                    change.pop(item.settingName, None)
                else:
                    change[item.settingName] = min(100, max(0, item.newValue))
            elif isinstance(item, PhonemeCommand):
                if item.text:
                    parts.append(item.text)
            else:
                log.debugWarning("Sakhiya does not know %r" % (item,))
        flush()
        self._speaker.speak(items)

    def cancel(self):
        self._speaker.cancel()

    def pause(self, switch):
        self._speaker.pause(switch)

    # ---- settings ----

    def _getAvailableVoices(self):
        return OrderedDict((key, VoiceInfo(key, label, "ne")) for key, label in (
            # Translators: a voice: the better sounding one, which speaks both languages.
            ("bilingual", _("Sakhiya Laya Bilingual (Nepali & English)")),
            # Translators: a voice: the smaller one, for slow computers.
            ("lite", _("Sakhiya 2 Lite (lightest)")),
        ) if os.path.isfile(engine.voice_path(key)))

    def _get_availableLanguages(self):
        return {"ne", "en"}

    def _get_language(self):
        return "ne"

    def _get_voice(self):
        return self._voice

    def _set_voice(self, value):
        value = _GONE.get(value, value)
        if value not in self.availableVoices:
            raise ValueError("No such voice: %s" % value)
        self._voice = value

    def _get_rate(self):
        return self._rate

    def _set_rate(self, value):
        self._rate = value

    def _get_rateBoost(self):
        return self._rateBoost

    def _set_rateBoost(self, value):
        self._rateBoost = value

    def _get_pitch(self):
        return self._pitch

    def _set_pitch(self, value):
        self._pitch = value

    def _get_inflection(self):
        return self._inflection

    def _set_inflection(self, value):
        self._inflection = value

    def _get_volume(self):
        return self._volume

    def _set_volume(self, value):
        self._volume = value

    def _get_englishVoice(self):
        return self._englishVoice

    def _set_englishVoice(self, value):
        self._englishVoice = value
