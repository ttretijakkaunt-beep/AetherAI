"""Кодовое слово: два взаимозаменяемых бэкенда.

1. SttKeywordSpotter (по умолчанию, «stt») — ЛЮБОЕ слово на ЛЮБОМ языке
   (в том числе «эфир»): VAD режет речь, короткие фрагменты транскрибируются
   whisper (faster-whisper на десктопе, whisper.cpp на телефоне), совпадение
   с ключом — ищется нестрого (fuzzy).
   Минус: срабатывает с задержкой ~0.5–1.5 с после фразы и грузит CPU.

2. OwwBackend («oww») — openwakeword: задержка ~0.1 с, <1% CPU, но только
   предобученные английские слова (alexa, hey_jarvis, ...) или обученная
   под свой слово .onnx-модель (см. docs/wake-word.md).

В обоих случаях: пока кодового слова НЕ сказали — конвейер молчит.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .textutil import find_keyword
from .vad import EnergyVad

log = logging.getLogger("aether.wake")


class WakeError(RuntimeError):
    pass


@dataclass
class WakeEvent:
    trailing: str = ""   # текст после ключевого слова («Эфир, сколько кипеть...» → «сколько кипеть...»)
    source: str = "?"    # stt | oww | scripted | barge
    score: float = 0.0


class WakeBackend:
    name = "?"

    def reset(self) -> None:
        pass

    def process(self, frame: np.ndarray) -> Optional[WakeEvent]:
        return None

    def close(self) -> None:
        pass


class SttKeywordSpotter(WakeBackend):
    """Кодовое слово через транскрибацию: работает с любым словом, без обучения."""

    name = "stt"

    def __init__(
        self,
        stt,
        keyword: str,
        fuzzy: float = 0.78,
        vad: Optional[EnergyVad] = None,
        samplerate: int = 16000,
        min_snippet_s: float = 0.35,
        recheck_s: float = 2.0,
        max_snippet_s: float = 4.0,
    ) -> None:
        self._stt = stt
        self._keyword = keyword
        self._fuzzy = fuzzy
        self._vad = vad or EnergyVad(samplerate=samplerate)
        self._sr = samplerate
        self._min_ms = min_snippet_s * 1000.0
        self._recheck_ms = recheck_s * 1000.0
        self._max_ms = max_snippet_s * 1000.0
        self._buf: list[np.ndarray] = []
        self._acc_ms = 0.0
        self._since_check_ms = 0.0
        self._was_speech = False

    def reset(self) -> None:
        self._buf.clear()
        self._acc_ms = 0.0
        self._since_check_ms = 0.0
        self._was_speech = False
        self._vad.reset()

    def process(self, frame: np.ndarray) -> Optional[WakeEvent]:
        speech = self._vad.process(frame)
        ms = len(frame) / self._sr * 1000.0
        hit: Optional[WakeEvent] = None

        if speech:
            self._buf.append(frame)
            self._acc_ms += ms
            self._since_check_ms += ms
            if self._since_check_ms >= self._recheck_ms:
                # речь длинная — проверяем окно каждые recheck_s, чтобы не копить бесконечно
                self._since_check_ms = 0.0
                if self._acc_ms > self._max_ms:
                    self._trim()
                hit = self._check()
        elif self._was_speech:
            # конец фразы — транскрибируем накопленное
            if self._acc_ms >= self._min_ms:
                hit = self._check()
            self._buf.clear()
            self._acc_ms = 0.0
            self._since_check_ms = 0.0

        self._was_speech = speech
        return hit

    def _trim(self) -> None:
        keep: list[np.ndarray] = []
        total = 0.0
        for f in reversed(self._buf):
            ms = len(f) / self._sr * 1000.0
            if total + ms > self._max_ms:
                break
            keep.append(f)
            total += ms
        self._buf = list(reversed(keep))
        self._acc_ms = total

    def _check(self) -> Optional[WakeEvent]:
        if not self._buf:
            return None
        pcm = np.concatenate(self._buf)
        try:
            text = self._stt.transcribe(pcm) or ""
        except Exception as e:
            log.warning("STT-ошибка при ловле кодового слова: %s", e)
            return None
        log.debug("spotter: %r", text)
        m = find_keyword(text, self._keyword, self._fuzzy)
        if m is not None:
            log.info(
                "🎯 кодовое слово «%s» (уверенность %.2f)%s",
                self._keyword,
                m.ratio,
                f", продолжение: «{m.trailing}»" if m.trailing else "",
            )
            self._buf.clear()
            self._acc_ms = 0.0
            self._since_check_ms = 0.0
            return WakeEvent(trailing=m.trailing, source="stt", score=m.ratio)
        return None


class OwwBackend(WakeBackend):
    """openwakeword: быстрые предобученные слова или обученная .onnx-модель."""

    name = "oww"
    FRAME_SAMPLES = 1280  # 80 мс @ 16 кГц — родной размер кадра openwakeword

    def __init__(
        self,
        model_spec: str,
        threshold: float = 0.5,
        samplerate: int = 16000,
        model=None,
    ) -> None:
        self._sr = samplerate
        self._threshold = threshold
        self._model = model if model is not None else load_oww_model(model_spec)
        self._acc = np.zeros(0, dtype=np.int16)

    def process(self, frame: np.ndarray) -> Optional[WakeEvent]:
        self._acc = np.concatenate([self._acc, frame]) if len(self._acc) else frame
        if len(self._acc) < self.FRAME_SAMPLES:
            return None
        chunk = self._acc[: self.FRAME_SAMPLES]
        self._acc = self._acc[self.FRAME_SAMPLES :]
        try:
            preds = self._model.predict(chunk)
        except Exception as e:
            log.warning("oww: %s", e)
            return None
        if not preds:
            return None
        name, score = max(preds.items(), key=lambda kv: kv[1])
        if score >= self._threshold:
            log.info("🎯 кодовое слово (%s, score %.2f)", name, float(score))
            try:
                self._model.reset_states()
            except Exception:
                pass
            return WakeEvent(source="oww", score=float(score))
        return None


def load_oww_model(spec: str):
    """Предобученное имя → скачать и загрузить; путь к .onnx → загрузить напрямую."""
    try:
        import openwakeword
        from openwakeword.model import Model
    except ImportError as e:
        raise WakeError(
            "openwakeword не установлен: pip install 'aether-ai[oww]'\n"
            "  Или используйте бэкенд через транскрибацию: --wake-backend stt (любое слово)."
        ) from e

    if os.path.exists(spec):
        log.info("Загружаю пользовательскую oww-модель: %s", spec)
        return Model(wakeword_models=[spec], inference_framework="onnx")

    name = spec.strip().lower().replace(" ", "_")
    if name not in openwakeword.MODELS:
        raise WakeError(
            f"Модель для кодового слова «{spec}» не найдена в openwakeword.\n"
            f"  Предобученные: {', '.join(openwakeword.MODELS)}.\n"
            f"  Своё слово сразу и без обучения: --wake-backend stt --wake-word <слово>.\n"
            f"  Быстрый бэкенд под своё слово: обучите .onnx — см. docs/wake-word.md"
        )
    log.info("Скачиваю модель openwakeword «%s» (один раз)...", name)
    from openwakeword.utils import download_models

    download_models([name])
    return Model(wakeword_models=[name], inference_framework="onnx")


def make_wake_backend(cfg, stt_factory: Callable) -> WakeBackend:
    """Фабрика: auto → stt, если доступен любой speech-движок (faster-whisper
    ИЛИ whisper.cpp), иначе oww."""
    from .stt import faster_whisper_available, whisper_cpp_available

    backend = cfg.wake_backend
    if backend == "auto":
        if faster_whisper_available() or whisper_cpp_available(
            getattr(cfg, "whisper_cpp_bin", None),
            getattr(cfg, "whisper_cpp_model", None),
        ):
            backend = "stt"
        else:
            try:
                import openwakeword  # noqa: F401

                backend = "oww"
            except ImportError:
                raise WakeError(
                    "Нет ни одного speech-движка: ни faster-whisper, ни whisper.cpp.\n"
                    "  На телефоне: bash scripts/build-whisper-cpp.sh; "
                    "на компьютере: pip install 'aether-ai[all]'"
                )
    if backend == "stt":
        word = (cfg.wake_word or "").strip()
        if not word:
            raise WakeError("Для бэкенда stt укажите кодовое слово: --wake-word <слово>")
        return SttKeywordSpotter(stt_factory(), word, fuzzy=cfg.fuzzy)
    if backend == "oww":
        spec = cfg.wake_word if cfg.wake_word_set else cfg.oww_model
        return OwwBackend(spec, threshold=cfg.wake_threshold)
    raise WakeError(f"Неизвестный бэкенд кодового слова: {backend}")
