"""Распознавание речи.

Два движка:
- faster-whisper (ctranslate2) — основной на десктопе;
- whisper.cpp через subprocess — фолбэк для Termux/Android, где нет
  колёс ctranslate2/tokenizers/av под bionic (см. scripts/build-whisper-cpp.sh).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import wave

import numpy as np

log = logging.getLogger("aether.stt")

SAMPLE_RATE = 16000  # обе реализации ждут 16 кГц моно int16


class SttError(RuntimeError):
    pass


# Тихая/далёкая запись (телефон далеко от рта, карман) подъёмом уровня:
# whisper работает с «тихим» аудио заметно хуже, чем с нормализованным.
QUIET_PEAK = 2500        # ниже этого пика запись считаем тихой
QUIET_TARGET_PEAK = 12000


def _boost_quiet(pcm: np.ndarray) -> np.ndarray:
    """Нормализует тихий int16-сигнал до устойчивого уровня (с клиппингом)."""
    if pcm.size == 0:
        return pcm
    peak = int(np.abs(pcm).max())
    if peak == 0 or peak >= QUIET_PEAK:
        return pcm
    boosted = pcm.astype(np.float32) * (QUIET_TARGET_PEAK / peak)
    return np.clip(boosted, -32768, 32767).astype(np.int16)


class WhisperSTT:
    def __init__(
        self,
        model_size: str = "base",
        language: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self._model = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise SttError(
                "faster-whisper не установлен: pip install 'aether-ai[stt]'"
            ) from e
        log.info(
            "Загружаю whisper «%s» (%s/%s)... при первом запуске модель скачается с HuggingFace",
            self.model_size,
            self.device,
            self.compute_type,
        )
        self._model = WhisperModel(
            self.model_size, device=self.device, compute_type=self.compute_type
        )
        log.info("whisper «%s» готов", self.model_size)

    def transcribe(self, pcm: np.ndarray) -> str:
        """int16 mono 16 кГц → текст. Пустая строка, если речи нет."""
        self._ensure()
        pcm = _boost_quiet(pcm)
        audio = pcm.astype(np.float32) / 32768.0
        if audio.size < 1600:  # < 0.1 c — даже не начинаем
            return ""
        segments, _info = self._model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()


class WhisperCppSTT:
    """whisper.cpp (whisper-cli) как subprocess: WAV во временный файл → текст в stdout.

    Путь к бинарю: --whisper-cpp-bin, либо `whisper-cli` в PATH,
    либо models/whisper-cpp/whisper-cli (кладёт scripts/build-whisper-cpp.sh).
    """

    name = "whisper-cpp"
    DEFAULT_MODEL = os.path.join("models", "whisper-cpp", "ggml-tiny.bin")
    DEFAULT_EXE_CANDIDATES = ("whisper-cli", os.path.join("models", "whisper-cpp", "whisper-cli"))

    def __init__(
        self,
        model_path: str | None = None,
        exe: str | None = None,
        language: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model_path = model_path or self.DEFAULT_MODEL
        self._exe_spec = exe
        self.language = language
        self.timeout = timeout
        self._exe: str | None = None

    @property
    def loaded(self) -> bool:
        return self._exe is not None

    def _ensure(self) -> None:
        if self._exe is None:
            self._exe = self._resolve_exe()
        if not os.path.exists(self.model_path):
            raise SttError(
                f"модель whisper.cpp не найдена: {self.model_path}\n"
                f"  выполните: bash scripts/build-whisper-cpp.sh"
            )

    def _resolve_exe(self) -> str:
        candidates = [self._exe_spec] if self._exe_spec else list(self.DEFAULT_EXE_CANDIDATES)
        for c in candidates:
            path = shutil.which(c) if os.sep not in c and not c.startswith(".") else None
            if path is None and os.sep in c:
                path = c if os.path.exists(c) else None
            if path:
                log.info("whisper.cpp: %s", path)
                return path
        raise SttError(
            "whisper-cli не найден: bash scripts/build-whisper-cpp.sh "
            "(или укажите путь: --whisper-cpp-bin / AETHER_WHISPER_CPP_BIN)"
        )

    def transcribe(self, pcm: np.ndarray) -> str:
        """int16 mono 16 кГц → текст. Пустая строка, если речи нет."""
        self._ensure()
        if pcm.size < 1600:  # < 0.1 c — даже не запускаем процесс
            return ""
        pcm = _boost_quiet(pcm)
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(pcm.astype("<i2").tobytes())
            cmd = [self._exe, "-m", self.model_path, "-f", wav_path, "-nt", "-np"]
            if self.language:
                cmd += ["-l", self.language]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
        if proc.returncode != 0:
            raise SttError(
                f"whisper-cli завершился с кодом {proc.returncode}: "
                f"{(proc.stderr or '').strip()[:200]}"
            )
        return " ".join(proc.stdout.split())


def whisper_cpp_available(bin_spec: str | None = None, model_spec: str | None = None) -> bool:
    """Готов ли whisper.cpp (бинарь + модель)? Для auto-выбора бэкенда кодового слова."""
    probe = WhisperCppSTT(model_path=model_spec, exe=bin_spec)
    try:
        probe._ensure()
        return True
    except SttError:
        return False


def faster_whisper_available() -> bool:
    """Импорт реальный: на Termux faster-whisper часто не ставится (ctranslate2/av/tokenizers)."""
    try:
        import faster_whisper  # noqa: F401

        return True
    except Exception:
        return False


def make_stt_pair(cfg):
    """(stt для вопроса, stt для кодового слова).

    Бэкенд: cfg.stt_backend — auto|faster-whisper|whisper-cpp.
    auto: faster-whisper, если импортируется; иначе whisper.cpp.
    Одинаковые модели → один экземпляр (экономия RAM на телефоне).
    """
    backend = getattr(cfg, "stt_backend", "auto")
    if backend not in ("auto", "faster-whisper", "whisper-cpp"):
        raise SttError(f"неизвестный --stt-backend: {backend}")

    available = faster_whisper_available()

    def _cpp_pair():
        stt = WhisperCppSTT(
            model_path=cfg.whisper_cpp_model, exe=cfg.whisper_cpp_bin, language=cfg.language
        )
        return stt, stt

    if backend == "faster-whisper":
        if not available:
            raise SttError(
                "faster-whisper недоступен (pip install 'aether-ai[stt]'); "
                "на телефоне — --stt-backend whisper-cpp (bash scripts/build-whisper-cpp.sh)"
            )
    elif backend == "whisper-cpp":
        return _cpp_pair()
    elif not available:  # auto
        log.info("faster-whisper недоступен — переключаюсь на whisper.cpp (фолбэк для Termux/Android)")
        return _cpp_pair()

    question = WhisperSTT(cfg.stt_model, language=cfg.language)
    if cfg.wake_stt_model == cfg.stt_model:
        return question, question
    wake = WhisperSTT(cfg.wake_stt_model, language=cfg.language)
    return question, wake
