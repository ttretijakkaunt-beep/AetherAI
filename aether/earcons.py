"""Earcon'ы — короткие бессловесные сигналы вместо слов: «слушаю», «готово», «отмена», «ошибка»."""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("aether.earcons")

# (частота, длительность_мс)
EARCONS: dict[str, list[tuple[float, int]]] = {
    "listen": [(740.0, 60), (1100.0, 90)],   # восходящий: «слушаю»
    "done": [(880.0, 55)],                   # нисходящий по смыслу: «готово»
    "cancel": [(520.0, 50), (392.0, 90)],    # «не расслышала / отмена»
    "error": [(233.0, 90), (185.0, 130)],    # «что-то пошло не так»
}


def tone(freq: float, ms: int, samplerate: int = 22050, gain: float = 0.16) -> np.ndarray:
    n = max(1, int(samplerate * ms / 1000))
    t = np.arange(n) / samplerate
    env = np.ones(n, dtype=np.float64)
    a = max(1, int(samplerate * 0.006))
    r = max(1, min(int(samplerate * 0.020), n // 2))
    env[:a] = np.linspace(0.0, 1.0, a)
    env[-r:] *= np.linspace(1.0, 0.0, r)
    wave = np.sin(2.0 * np.pi * freq * t) * env * gain
    return (wave * 32767.0).astype(np.int16)


class EarconPlayer:
    def __init__(self, output, enabled: bool = True) -> None:
        self._out = output
        self._enabled = enabled

    @property
    def _rate(self) -> int:
        return int(getattr(self._out, "samplerate", 22050) or 22050)

    def play(self, name: str) -> None:
        if not self._enabled:
            return
        notes = EARCONS.get(name)
        if not notes:
            return
        if (
            getattr(self._out, "kind", "audio") == "console"
            and not getattr(self._out, "voice_confirmation", False)
        ):
            self._out.say(f"♪ {name}")
            return
        pcm = np.concatenate([tone(f, ms, self._rate) for f, ms in notes])
        self._out.play(pcm, self._rate, tag=name)
