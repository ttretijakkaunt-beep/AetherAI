"""Microphone: фолбэк 48 кГц на Android (OpenSL ES отказывает на не-родовой частоте)."""

import queue

import numpy as np
import pytest

import aether.audio
from aether.audio import Microphone


class FakeStream:
    def __init__(self, rate):
        self.rate = rate
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        pass

    def close(self):
        pass


class FakeSD:
    """Подменяет sounddevice: заданные частоты «отказывают», остальные — нет."""

    def __init__(self, fail_rates=()):
        self.fail_rates = set(fail_rates)
        self.calls = []
        self.callback = None
        self.hw_rate = None

    def InputStream(self, samplerate, channels, dtype, blocksize, device, callback):
        self.calls.append(samplerate)
        if samplerate in self.fail_rates:
            raise RuntimeError("android OpenSLES error -9999")
        self.callback = callback
        self.hw_rate = samplerate
        return FakeStream(samplerate)


def _make(fake):
    return lambda: fake


def test_no_fallback_when_native_rate_works(monkeypatch):
    fake = FakeSD()
    monkeypatch.setattr(aether.audio, "load_sounddevice", _make(fake))
    mic = Microphone(device=None, samplerate=16000)
    assert fake.calls == [16000]
    assert mic._downsample == 1
    mic.close()


def test_falls_back_to_48k_and_downsamples(monkeypatch):
    fake = FakeSD(fail_rates={16000})
    monkeypatch.setattr(aether.audio, "load_sounddevice", _make(fake))
    mic = Microphone(device=None, samplerate=16000)
    assert fake.calls == [16000, 48000]  # сначала tried native, потом fallback
    assert mic._downsample == 3

    # callback получает кадры 48 кГц — в очереди должны лежать 16-кильные
    indata = np.arange(480, dtype=np.int16).reshape(480, 1)
    fake.callback(indata, 480, None, None)
    frame = mic._q.get_nowait()
    assert frame.dtype == np.int16
    assert frame.shape == (160,)
    assert frame[0] == 1 and frame[1] == 4  # среднее по тройкам (0,1,2)=1, (3,4,5)=4
    mic.close()


def test_both_rates_fail_gives_friendly_hint(monkeypatch):
    fake = FakeSD(fail_rates={16000, 48000})
    monkeypatch.setattr(aether.audio, "load_sounddevice", _make(fake))
    with pytest.raises(RuntimeError, match="Микрофон"):
        Microphone(device=None, samplerate=16000)
    # в подсказке — конкретные шаги для пользователя
    try:
        Microphone(device=None, samplerate=16000)
    except RuntimeError as e:
        msg = str(e)
        assert "Разрешения" in msg and "Микрофон" in msg
        assert "камера" in msg


def test_queue_drops_oldest_on_overflow(monkeypatch):
    fake = FakeSD()
    monkeypatch.setattr(aether.audio, "load_sounddevice", _make(fake))
    mic = Microphone(device=None, samplerate=16000)
    for i in range(210):  # очередь maxsize=200
        indata = np.full((480,), i, dtype=np.int16).reshape(480, 1)
        fake.callback(indata, 480, None, None)
    assert mic._q.qsize() == 200
    assert mic._q.get_nowait()[0] == 10  # самые старые (0..9) сброшены
    mic.close()
