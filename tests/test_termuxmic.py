"""TermuxMic: живой микрофон через Termux:API (чанки aac → ffmpeg → int16 16k)."""

import time

import numpy as np

from aether.audio import TermuxMic


class Proc:
    def __init__(self, rc=0, stdout=b""):
        self.returncode = rc
        self.stdout = stdout
        self.stderr = b""


def _which_all(name):
    return "/usr/bin/" + name


def test_available_requires_both_tools():
    assert TermuxMic.available(which=_which_all)
    assert not TermuxMic.available(which=lambda n: "/x" if n == TermuxMic.RECORDER else None)
    assert not TermuxMic.available(which=lambda n: None)


def test_feeds_int16_frames_from_chunks():
    pcm = np.arange(32000, dtype=np.int16)  # 2 с по 16 кГц
    calls = []

    def runner(cmd, capture_output=False, timeout=None):
        calls.append(list(cmd))
        if cmd[0] == TermuxMic.RECORDER:
            return Proc(0)  # старт/quit не блокируются; файл пишет приложение
        return Proc(0, stdout=pcm.tobytes())

    mic = TermuxMic(chunk_s=0.2, runner=runner, which=_which_all)
    it = mic.frames_iter()
    mic.start()
    frame = None
    deadline = time.time() + 5
    while time.time() < deadline:
        frame = it.try_frame(0.1)
        if frame is not None:
            break
    assert frame is not None
    assert frame.dtype == np.int16
    assert frame.shape == (480,)  # блок 30 мс по 16 кГц
    assert frame[0] == 0 and frame[1] == 1  # данные декодера дошли без искажений
    mic.close()

    rec = [c for c in calls if c[0] == TermuxMic.RECORDER]
    dec = [c for c in calls if c[0] == TermuxMic.DECODER]
    # схема чанка: старт (-e aac -f файл) → quit → декод; флага -l нет вовсе
    assert rec and rec[0][1:3] == ["-e", "aac"] and "-f" in rec[0]
    assert any(c == [TermuxMic.RECORDER, "-q"] for c in rec)
    assert not any("-l" in c for c in calls)
    assert dec and "-ar" in dec[0] and "16000" in dec[0]


def test_recorder_failure_yields_no_frames_and_survives():
    def runner(cmd, capture_output=False, timeout=None):
        if cmd[0] == TermuxMic.RECORDER:
            return Proc(1)
        return Proc(0, stdout=b"")

    mic = TermuxMic(chunk_s=1.0, runner=runner, which=_which_all)
    mic.start()
    time.sleep(0.3)
    assert mic.frames_iter().try_frame(0.05) is None  # тишина, а не падение
    mic.close()  # поток завершается корректно даже в режиме постоянного отказа
