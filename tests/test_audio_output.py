"""AudioOutput на Android: фолбэк 48 кГц, ресэмплинг, «мёртвый» выход без спама."""

import time

import numpy as np
import pytest

import aether.audio
from aether.audio import AudioOutput, _resample


class FakeStream:
    def __init__(self, sr):
        self.samplerate = sr
        self.written = []

    def write(self, data):
        self.written.append(np.asarray(data))

    def close(self):
        pass


class FakeSD:
    def __init__(self, fail_rates=()):
        self.fail_rates = set(fail_rates)
        self.streams = []

    def OutputStream(self, samplerate, channels, dtype, device):
        if samplerate in self.fail_rates:
            raise RuntimeError("opensles error -9983")
        s = FakeStream(samplerate)
        self.streams.append(s)
        return s


class BoomSD:
    def OutputStream(self, samplerate, channels, dtype, device):
        raise RuntimeError("Stream is stopped")


def _wait(pred, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_resample_changes_length_proportionally():
    pcm = np.arange(2205, dtype=np.int16)
    out = _resample(pcm, 22050, 48000)
    assert len(out) == 4800
    assert out.dtype == np.int16


def test_play_falls_back_to_48k_and_resamples(monkeypatch):
    fake = FakeSD(fail_rates={22050})
    monkeypatch.setattr(aether.audio, "load_sounddevice", lambda: fake)
    out = AudioOutput(samplerate=22050)
    out.play(np.arange(2205, dtype=np.int16), samplerate=22050)
    assert _wait(lambda: fake.streams and fake.streams[0].written)
    stream = fake.streams[0]
    assert stream.samplerate == 48000  # 22050 отказал → открылись на 48 кГц
    total = sum(len(w) for w in stream.written)
    assert abs(total - 4800) <= 2  # ресэмплинг 22050 → 48000
    assert not out.dead
    out.close()


def test_output_marked_dead_after_two_failures(monkeypatch):
    monkeypatch.setattr(aether.audio, "load_sounddevice", lambda: BoomSD())
    out = AudioOutput(samplerate=22050)
    for _ in range(2):
        out.play(np.full(480, 100, dtype=np.int16), samplerate=22050)
    assert _wait(lambda: out.dead)
    # после «смерти» play — тихий no-op, ошибок в очереди не копится
    out.play(np.full(480, 100, dtype=np.int16), samplerate=22050)
    assert _wait(lambda: out._q.empty())
    out.close()
