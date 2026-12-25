"""Enough of NVDA to load and drive the add-on: a pretend sound card, and NVDA's own driver classes when its source is at hand.

install(source) puts the modules in place; source is NVDA's "source" folder or None for small stand-ins (needed before Python 3.14, which that source is written for).
"""
import sys
import threading
import time
import types


def module(name, **what):
    m = sys.modules[name] = types.ModuleType(name)
    m.__dict__.update(what)
    return m


class Log(object):
    def __init__(self):
        self.errors = []

    def error(self, msg, *a, **k):
        import traceback
        self.errors.append(str(msg) + ("\n" + traceback.format_exc() if k.get("exc_info") else ""))

    exception = warning = debugWarning = error

    def info(self, *a, **k):
        pass

    debug = info


class WavePlayer(object):
    """Plays in (sped up) real time, with a 400 ms buffer like NVDA's."""

    SPEED = 1.0
    last = None

    def __init__(self, channels, samplesPerSec, bitsPerSample, outputDevice=""):
        assert (channels, bitsPerSample) == (1, 16)
        self.rate, self.lock, self.playing, self.heard = samplesPerSec, threading.Condition(), [], []
        self.stops, self.idles, self.closed, self.paused, self.fed = 0, 0, False, False, 0
        self.first_fed = None
        WavePlayer.last = self
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.closed:
            with self.lock:
                while (not self.playing or self.paused) and not self.closed:
                    self.lock.wait(0.5)
                if self.closed:
                    return
                item = self.playing[0]
            time.sleep(len(item[0]) / 2.0 / self.rate / self.SPEED)
            with self.lock:
                if not self.playing or self.playing[0] is not item:
                    continue  # stopped meanwhile
                self.heard.append(item[0])
                self.playing.pop(0)
                self.lock.notify_all()
            if item[1]:
                item[1]()

    def feed(self, data, size=None, onDone=None):
        assert isinstance(data, bytes) and data and len(data) % 2 == 0, (type(data), len(data))
        with self.lock:
            if self.first_fed is None:
                self.first_fed = time.perf_counter()
            self.fed += len(data)
            stops = self.stops
            self.playing.append((data, onDone))
            self.lock.notify_all()
            while sum(len(d) for d, _ in self.playing) > 0.4 * 2 * self.rate and stops == self.stops and not self.closed:
                self.lock.wait(0.5)

    def idle(self):
        with self.lock:
            self.idles += 1
            stops = self.stops
            while self.playing and stops == self.stops and not self.closed:
                self.lock.wait(0.5)

    def stop(self):
        with self.lock:
            self.stops += 1
            self.playing = []
            self.paused = False
            self.lock.notify_all()

    def pause(self, switch):
        with self.lock:
            self.paused = switch
            self.lock.notify_all()

    def close(self):
        self.stop()
        self.closed = True


class Section(dict):
    spec = {}

    def __setitem__(self, k, v):
        dict.__setitem__(self, k, Section(v) if isinstance(v, dict) else v)

    def isSet(self, k):
        return k in self


def install(source=None):
    import builtins

    builtins._ = lambda s: s
    builtins.pgettext = lambda c, s: s
    log = Log()
    module("logHandler", log=log)
    module("addonHandler", initTranslation=lambda: None, AddonError=Exception)
    module("nvwave", WavePlayer=WavePlayer)

    class Conf(dict):
        profiles = []
        rootSection = property(lambda self: self)

    config = module("config", confspec={"speech": {"__many__": {}}}, conf=Conf(audio={"outputDevice": "default"}, speech=Section()))
    module("languageHandler", getLanguage=lambda: install.language, normalizeLanguage=lambda s: s.replace("-", "_"))
    if source:
        sys.path.insert(0, source)

        class Point(object):
            def register(self, f):
                pass

            unregister = register

            def notify(self, **k):
                pass

        config.pre_configSave = config.pre_configProfileSwitch = config.post_configProfileSwitch = Point()
        module("globalVars", settingsRing=types.SimpleNamespace(updateSupportedSettings=lambda s: None), appArgs=types.SimpleNamespace())
        module("speechDictHandler", loadVoiceDict=lambda s: None)
        module("synthSettingsRing", SynthSettingsRing=object)
        module("NVDAState", _allowDeprecatedAPI=lambda: False)
        module("garbageHandler", TrackedObject=object)
        module("synthDrivers", __path__=[])
        speech = module("speech", __path__=[source + "/speech"])
        import importlib

        speech.commands = importlib.import_module("speech.commands")
    else:
        class Action(object):
            def __init__(self):
                self.f = []

            def register(self, f):
                self.f.append(f)

            def notify(self, **k):
                for f in self.f:
                    f(**k)

        class Setting(object):
            def __init__(self, id, *a, **k):
                self.id, self.defaultVal = id, k.get("defaultVal")

        class SynthDriver(object):
            def terminate(self):
                pass

            def __getattr__(self, n):
                g = getattr(type(self), "_get_" + n, None)
                if g is None:
                    if n == "availableVoices":
                        return self._getAvailableVoices()
                    raise AttributeError(n)
                return g(self)

            def __setattr__(self, n, v):
                g = getattr(type(self), "_set_" + n, None)
                g(self, v) if g else object.__setattr__(self, n, v)

            def initSettings(self):
                pass

        for n in ("Voice", "Rate", "RateBoost", "Pitch", "Inflection", "Volume"):
            setattr(SynthDriver, n + "Setting", classmethod(lambda cls, n=n: Setting(n[0].lower() + n[1:])))
        module("driverHandler", BooleanDriverSetting=Setting)
        VoiceInfo = lambda id, name, lang: types.SimpleNamespace(id=id, displayName=name, language=lang)  # noqa: E731
        module("synthDriverHandler", SynthDriver=SynthDriver, VoiceInfo=VoiceInfo, synthIndexReached=Action(), synthDoneSpeaking=Action())
        names = {}
        for n, field in (("Index", "index"), ("CharacterMode", "state"), ("LangChange", "lang"), ("Break", "time")):
            names[n + "Command"] = type(n, (), {"__init__": lambda self, v=None, f=field: setattr(self, f, v)})

        class Prosody(object):
            def __init__(self, offset=0, multiplier=1):
                self.offset, self.multiplier, self.isDefault = offset, multiplier, offset == 0 and multiplier == 1
                self.newValue = 50 + offset if offset else int(50 * multiplier)

        for n in ("Pitch", "Rate", "Volume"):
            names[n + "Command"] = type(n, (Prosody,), {"settingName": n.lower()})
        names["PhonemeCommand"] = type("Phoneme", (), {"__init__": lambda self, ipa, text=None: self.__dict__.update(ipa=ipa, text=text)})
        module("speech", __path__=[]).commands = module("speech.commands", **names)
    return log


install.language = "ne"
