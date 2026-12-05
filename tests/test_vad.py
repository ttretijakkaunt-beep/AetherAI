import numpy as np

from aether.testing import noise, silence
from aether.vad import EnergyVad


def test_silence_is_not_speech():
    vad = EnergyVad()
    frames = silence(1.0)
    assert not any(vad.process(f) for f in frames)


def test_loud_is_speech():
    vad = EnergyVad()
    frames = noise(0.5)
    assert any(vad.process(f) for f in frames)


def test_hangover_bridges_short_pause():
    vad = EnergyVad(hangover_ms=300.0)
    loud = noise(0.3)
    short_pause = silence(0.15)  # короче hangover
    for f in loud:
        vad.process(f)
    # во время паузы VAD ещё «в речи» (hangover)
    assert any(vad.process(f) for f in short_pause)
    # после затяжной тишины — выход из речи
    after = [vad.process(f) for f in silence(0.8)]
    assert not after[-1]


def test_reset():
    vad = EnergyVad()
    for f in noise(0.3):
        vad.process(f)
    vad.reset()
    assert not vad.process(silence(0.1)[0])


def test_adaptive_floor_tracks_noise():
    # сначала громко, потом тихий шум — порог не должен «уехать» вверх навсегда
    vad = EnergyVad(min_rms=50.0, ratio=2.0)
    loud = noise(0.5, amp=2000)
    for f in loud:
        vad.process(f)
    vad.reset()
    quiet = silence(1.5, amp=60)
    assert not any(vad.process(f) for f in quiet[-10:])
