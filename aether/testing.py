"""Фейки и моки для тестов и `aether selftest` — без микрофона, моделей и сети.

Используются и pytest-наборами, и встроенным smoke-тестом конвейера.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from .wakeword import WakeEvent


# --- генерация «аудио» -------------------------------------------------------

def noise(
    seconds: float,
    samplerate: int = 16000,
    amp: int = 6000,
    block_ms: int = 30,
    seed: int = 7,
) -> list[np.ndarray]:
    """Шум с интенсивностью, гарантированно выше порога EnergyVad («речь»)."""
    rng = np.random.default_rng(seed)
    bs = int(samplerate * block_ms / 1000)
    n_blocks = max(1, int(round(seconds * 1000 / block_ms)))
    return [rng.integers(-amp, amp + 1, size=bs, dtype=np.int16) for _ in range(n_blocks)]


def silence(
    seconds: float,
    samplerate: int = 16000,
    amp: int = 25,
    block_ms: int = 30,
    seed: int = 3,
) -> list[np.ndarray]:
    """Почти тишина (ниже порога VAD)."""
    return noise(seconds, samplerate, amp, block_ms, seed)


def script(*parts: list[np.ndarray]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for p in parts:
        out.extend(p)
    return out


# --- микрофон ----------------------------------------------------------------

class FakeMic:
    def __init__(self, frames: list[np.ndarray], block_s: float = 0.03) -> None:
        self._q = deque(frames)
        self._block_s = block_s

    def frames_iter(self) -> "FakeFrameIter":
        return FakeFrameIter(self._q, self._block_s)

    def close(self) -> None:
        pass


class FakeFrameIter:
    """Фреймы из сценария + виртуальные часы (детерминизм таймаутов в тестах)."""

    def __init__(self, q: deque, block_s: float = 0.03) -> None:
        self._q = q
        self._block_s = block_s
        self.now = 1000.0  # «виртуальное» время старта

    @property
    def clock(self):
        return lambda: self.now

    @property
    def exhausted(self) -> bool:
        return not self._q

    def try_frame(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        if self._q:
            frame = self._q.popleft()
            self.now += self._block_s
            return frame
        return None


# --- компоненты конвейера ----------------------------------------------------

class MockSTT:
    """Возвращает заготовленные расшифровки по порядку; после конца — ошибка."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[int] = []

    def transcribe(self, pcm: np.ndarray) -> str:
        self.calls.append(int(len(pcm)))
        if not self._responses:
            raise AssertionError("MockSTT: расшифровка запрошена, но сценарий закончился")
        return self._responses.pop(0)


class StrictSTT(MockSTT):
    """Любой вызов — ошибка сценария (для проверок «STT не должен вызываться»)."""

    def transcribe(self, pcm: np.ndarray) -> str:
        raise AssertionError("STT вызван, но по сценарию вызываться не должен")


class MockBrain:
    """Заготовленные ответы; отдаёт их кусочками — проверяется потоковый сплиттер."""

    name = "mock"
    RESPONSES = (
        "Проверка связи. Я слышу тебя отлично.",
        "Конвейер живой: слушал, подумал, ответил.",
        "Это эмулятор мозга — подключи Ollama или API, и я оживу.",
    )

    def __init__(self) -> None:
        self.calls: list[tuple[str, list]] = []
        self._i = 0

    def stream(self, question: str, history: list) -> "object":
        self.calls.append((question, list(history)))
        resp = self.RESPONSES[self._i % len(self.RESPONSES)]
        self._i += 1

        def gen():
            for j in range(0, len(resp), 9):
                yield resp[j : j + 9]

        return gen()


_TONE = (np.sin(2 * np.pi * 440.0 * np.arange(220) / 22050) * 8000).astype(np.int16)


class RecordingTTS:
    """«Синтезирует» фиксированным тоном и записывает тексты."""

    name = "recording"
    samplerate = 22050

    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.calls.append(text)
        return _TONE.copy()


class RecordingOutput:
    """Вместо динамика — записи воспроизведений и произнесённых текстов."""

    kind = "recording"
    samplerate = 22050
    is_playing = False

    def __init__(self) -> None:
        self.plays: list[tuple[np.ndarray, int]] = []
        self.said: list[str] = []
        self.stopped = 0

    def play(self, pcm: np.ndarray, samplerate: Optional[int] = None, tag: str = "") -> None:
        self.plays.append((np.asarray(pcm), int(samplerate or self.samplerate)))

    def say(self, text: str) -> None:
        self.said.append(text)

    def stop(self) -> None:
        self.stopped += 1

    def close(self) -> None:
        pass


class ScriptedWake:
    """Детектор кодового слова по сценарию: срабатывает один раз после N фреймов."""

    name = "scripted"

    def __init__(self, fire_after: int, trailing: str = "", times: int = 1) -> None:
        self._fire_after = fire_after
        self._trailing = trailing
        self._times = times
        self._seen = 0
        self._fired = 0

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass

    def process(self, frame: np.ndarray) -> Optional[WakeEvent]:
        self._seen += 1
        if self._fired < self._times and self._seen > self._fire_after:
            self._fired += 1
            return WakeEvent(trailing=self._trailing, source="scripted")
        return None
