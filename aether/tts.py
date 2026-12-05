"""Озвучка: Piper (локально, быстро, русские голоса) + консольный фолбэк."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("aether.tts")

PIPER_VOICES_REPO = "rhasspy/piper-voices"


class TTSError(RuntimeError):
    pass


_VOICE_RE = re.compile(
    r"^([a-z]{2,3})_([A-Za-z]{2,4})-([A-Za-z0-9]+)-(x_low|low|medium|high)$"
)


def parse_voice_name(spec: str):
    """«ru_RU-dmitri-medium» → (lang='ru', locale='ru_RU', name='dmitri', quality='medium')."""
    m = _VOICE_RE.match((spec or "").strip())
    if not m:
        return None
    return m.groups()  # type: ignore[return-value]


def resolve_voice(spec: str, cache_dir: str = "models/voices") -> str:
    """Путь к .onnx голоса: локальный файл → кэш → скачивание с HuggingFace."""
    p = Path(os.path.expanduser(spec))
    if p.exists():
        return str(p)
    parsed = parse_voice_name(spec)
    if parsed is None:
        raise TTSError(
            f"Не разобрал имя голоса «{spec}».\n"
            f"  Укажите путь к .onnx или имя вида ru_RU-dmitri-medium / en_US-lessac-medium"
        )
    lang, locale, name, quality = parsed
    rel = f"{lang}/{locale}/{name}/{quality}/{spec}.onnx"
    cached = Path(cache_dir) / rel
    if cached.exists():
        return str(cached)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise TTSError(
            "huggingface_hub не установлен — автозагрузка голоса недоступна.\n"
            f"  Скачайте вручную {PIPER_VOICES_REPO}/{lang}/{locale}/{name}/{quality} "
            f"и укажите путь: --piper-voice /path/to/{spec}.onnx (или --tts console)"
        ) from e
    log.info("Скачиваю голос Piper «%s» (один раз)...", spec)
    try:
        hf_hub_download(repo_id=PIPER_VOICES_REPO, filename=rel, local_dir=cache_dir)
        hf_hub_download(repo_id=PIPER_VOICES_REPO, filename=rel + ".json", local_dir=cache_dir)
    except Exception as e:
        raise TTSError(
            f"Не удалось скачать голос «{spec}»: {e}\n"
            f"  Попробуйте --tts console или укажите --piper-voice /path/to/{spec}.onnx"
        ) from e
    return str(cached)


def _chunk_bytes(chunk) -> Optional[bytes]:
    data = getattr(chunk, "audio_int16_bytes", None)
    if data:
        return data
    arr = getattr(chunk, "audio_float_array", None)
    if arr is not None:
        return (np.asarray(arr, dtype=np.float32) * 32767).astype(np.int16).tobytes()
    return None


class PiperTTS:
    name = "piper"

    def __init__(self, voice_spec: str, cache_dir: str = "models/voices") -> None:
        self._spec = voice_spec
        self._cache_dir = cache_dir
        self._voice = None

    @property
    def samplerate(self) -> int:
        self._ensure()
        try:
            return int(self._voice.config.sample_rate)
        except Exception:
            return 22050

    def _ensure(self) -> None:
        if self._voice is not None:
            return
        try:
            try:
                from piper_tts import PiperVoice
            except ImportError:
                from piper import PiperVoice  # type: ignore[no-redef]
        except ImportError as e:
            raise TTSError(
                "piper-tts не установлен: pip install 'aether-ai[tts]' (или используйте --tts console)"
            ) from e
        path = resolve_voice(self._spec, self._cache_dir)
        log.info("Загружаю голос Piper «%s»...", path)
        self._voice = PiperVoice.load(path)
        log.info("Piper готов (%d Hz)", self.samplerate)

    def synthesize(self, text: str) -> np.ndarray:
        """Текст → int16 PCM. Пустой массив, если синтезировать нечего."""
        text = (text or "").strip()
        if not text:
            return np.zeros(0, dtype=np.int16)
        self._ensure()
        parts: list[np.ndarray] = []
        for chunk in self._voice.synthesize(text):
            data = _chunk_bytes(chunk)
            if data:
                parts.append(np.frombuffer(data, dtype=np.int16))
        if not parts:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(parts)


class ConsoleTTS:
    """Не синтезирует — конвейер печатает текст через output.say()."""

    name = "console"
    samplerate = 16000

    def synthesize(self, text: str) -> Optional[np.ndarray]:
        return None


class NullTTS:
    name = "none"
    samplerate = 16000

    def synthesize(self, text: str) -> Optional[np.ndarray]:
        return None


class TermuxTTS:
    """Android-мост: PCM не синтезирует — текст уходит в TermuxOutput.say()
    и озвучивается системным TTS (termux-tts-speak), с русскими голосами офлайн."""

    name = "termux"
    samplerate = 16000

    def synthesize(self, text: str) -> Optional[np.ndarray]:
        return None
