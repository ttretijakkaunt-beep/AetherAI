"""Энергетический VAD: RMS + адаптивный шумовой пол + гистерезис (hangover).

Ноль зависимостей, работает везде. Точность ниже Silero, но для прототипа
в домашней/офисной обстановке достаточно. Silero можно подключить позже —
интерфейс process(frame) -> bool совместим.
"""

from __future__ import annotations

import numpy as np


class EnergyVad:
    def __init__(
        self,
        samplerate: int = 16000,
        min_rms: float = 300.0,
        ratio: float = 3.0,
        hangover_ms: float = 400.0,
        floor_init: float = 120.0,
    ) -> None:
        self._sr = samplerate
        self._min_rms = min_rms
        self._ratio = ratio
        self._hangover_ms = hangover_ms
        self._floor_init = floor_init
        self.reset()

    def reset(self) -> None:
        self._floor = self._floor_init
        self._in_speech = False
        self._hang_ms = 0.0

    def process(self, frame: np.ndarray) -> bool:
        """Одна блок-фрейма int16 → True, если сейчас речь (с учётом hangover)."""
        if frame is None or len(frame) == 0:
            return self._in_speech
        ms = len(frame) / self._sr * 1000.0
        x = frame.astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)))
        thresh = max(self._min_rms, self._floor * self._ratio)

        if rms > thresh:
            self._in_speech = True
            self._hang_ms = self._hangover_ms
        else:
            # пол адаптируем только когда уровень НЕ выше порога — чтобы речь не задрала порог
            self._floor = 0.97 * self._floor + 0.03 * rms
            if self._in_speech:
                self._hang_ms -= ms
                if self._hang_ms <= 0.0:
                    self._in_speech = False
        return self._in_speech
