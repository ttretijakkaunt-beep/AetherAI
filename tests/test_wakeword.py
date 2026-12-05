import numpy as np
import pytest

from aether.testing import MockSTT, noise, silence, script
from aether.wakeword import OwwBackend, SttKeywordSpotter, WakeError, make_wake_backend


class FakeVadScript:
    """VAD по готовой последовательности: True=речь."""

    def __init__(self, pattern):
        self._pattern = list(pattern)
        self._i = 0

    def reset(self):
        self._i = 0

    def process(self, frame):
        v = self._pattern[min(self._i, len(self._pattern) - 1)]
        self._i += 1
        return v


def test_spotter_hits_keyword_with_trailing():
    stt = MockSTT(["эфир сколько кипеть яйцу"])
    spot = SttKeywordSpotter(
        stt, "эфир", vad=FakeVadScript([True] * 3 + [False]), min_snippet_s=0.05
    )
    frames = noise(0.3)  # 10 фреймов по 30 мс
    ev = None
    for f in frames:
        ev = spot.process(f)
        if ev:
            break
    assert ev is not None
    assert ev.source == "stt"
    assert ev.trailing == "сколько кипеть яйцу"
    assert stt.calls, "STT должен быть вызван"


def test_spotter_ignores_speech_without_keyword():
    stt = MockSTT(["сколько кипеть яйцу"])
    spot = SttKeywordSpotter(
        stt, "эфир", vad=FakeVadScript([True, True, True, False]), min_snippet_s=0.05
    )
    ev = None
    for f in noise(0.3):
        ev = spot.process(f)
        if ev:
            break
    assert ev is None
    assert stt.calls  # транскрибация была, но совпадения нет


def test_spotter_uses_real_vad_on_synthetic_audio():
    stt = MockSTT(["эй джарвис включи музыку"])
    spot = SttKeywordSpotter(stt, "эй джарвис", min_snippet_s=0.2)
    frames = script(noise(0.5), silence(0.8))
    ev = None
    for f in frames:
        ev = spot.process(f)
        if ev:
            break
    assert ev is not None
    assert ev.trailing == "включи музыку"


class FakeOwwModel:
    def __init__(self, score):
        self.score = score
        self.reset_called = False

    def predict(self, frame):
        return {"hey_jarvis": self.score}

    def reset_states(self):
        self.reset_called = True


def test_oww_backend_threshold():
    low = OwwBackend("hey_jarvis", threshold=0.5, model=FakeOwwModel(0.2))
    high = OwwBackend("hey_jarvis", threshold=0.5, model=FakeOwwModel(0.9))
    frame = np.zeros(1280, dtype=np.int16)
    assert low.process(frame) is None
    ev = high.process(frame)
    assert ev is not None and ev.source == "oww" and ev.score == 0.9
    assert high._model.reset_called


def test_oww_backend_frame_accumulation():
    model = FakeOwwModel(0.9)
    oww = OwwBackend("hey_jarvis", threshold=0.5, model=model)
    small = np.zeros(480, dtype=np.int16)  # 30 мс — меньше кадра oww
    assert oww.process(small) is None
    assert oww.process(small) is None
    ev = oww.process(small)  # 1440 сэмплов → один кадр 1280 обработан
    assert ev is not None


class _AutoCfg:
    wake_backend = "auto"
    wake_word = "эфир"
    wake_word_set = True
    fuzzy = 0.78
    whisper_cpp_bin = None
    whisper_cpp_model = None
    oww_model = "hey_jarvis"
    wake_threshold = 0.5


def test_make_wake_backend_auto_accepts_whisper_cpp(monkeypatch):
    # на телефоне faster-whisper нет — но whisper.cpp есть: бэкенд stt обязан выбраться
    monkeypatch.setattr("aether.stt.faster_whisper_available", lambda: False)
    monkeypatch.setattr("aether.stt.whisper_cpp_available", lambda *a, **k: True)
    backend = make_wake_backend(_AutoCfg(), stt_factory=lambda: MockSTT([]))
    assert isinstance(backend, SttKeywordSpotter)


def test_make_wake_backend_auto_without_any_engine_hint(monkeypatch):
    import sys

    monkeypatch.setattr("aether.stt.faster_whisper_available", lambda: False)
    monkeypatch.setattr("aether.stt.whisper_cpp_available", lambda *a, **k: False)
    monkeypatch.setitem(sys.modules, "openwakeword", None)  # и oww тоже нет
    with pytest.raises(WakeError, match="build-whisper-cpp"):
        make_wake_backend(_AutoCfg(), stt_factory=lambda: MockSTT([]))


def test_make_wake_backend_oww_unknown_word(monkeypatch):
    class FakeCfg:
        wake_backend = "oww"
        wake_word = "абракадабра"
        wake_word_set = True
        oww_model = "hey_jarvis"
        wake_threshold = 0.5
        fuzzy = 0.78

    with pytest.raises(WakeError):
        make_wake_backend(FakeCfg(), stt_factory=lambda: MockSTT([]))
