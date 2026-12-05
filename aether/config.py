"""Конфигурация «Эфира»: дефолты + переменные окружения + CLI-флаги.

Приоритет: CLI > переменные окружения (AETHER_*) > значения по умолчанию.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    # --- кодовое слово ---
    wake_word: str = "эфир"          # любое слово/фраза (бэкенд stt распознаёт переводом)
    wake_word_set: bool = False      # True, если слово задано явно (важно для oww)
    wake_backend: str = "auto"       # auto | stt | oww
    oww_model: str = "hey_jarvis"    # для oww: имя предобученной модели или путь к .onnx
    wake_threshold: float = 0.55     # oww: порог скора срабатывания
    fuzzy: float = 0.78              # stt: допуск нестрогого совпадения слова (0..1)

    # --- звук ---
    samplerate: int = 16000
    mic: str | None = None           # индекс или подстрока имени
    speaker: str | None = None

    # --- окно вопроса ---
    window_s: float = 10.0           # сколько секунд после кодового слова ждать вопрос
    max_utterance_s: float = 15.0    # максимум длина одной фразы вопроса
    silence_ms: int = 1200           # тишина, закрывающая фразу (запас на паузу «подумал бы»)
    confirm_mute_s: float = 1.6      # микрофон «глохнет» на голосовое «Слушаю» (Android)
    vad_min_rms: float = 300.0       # порог энергетического VAD (интенсивность шума)
    vad_ratio: float = 3.0           # порог относительно адаптивного шумового пола

    # --- распознавание речи ---
    stt_model: str = "base"          # faster-whisper для вопроса
    wake_stt_model: str = "tiny"     # faster-whisper для ловли кодового слова
    language: str | None = None      # подсказка языка STT (напр. "ru")
    stt_backend: str = "auto"        # auto|faster-whisper|whisper-cpp (auto: нет fw → whisper.cpp)
    whisper_cpp_bin: str | None = None    # путь к whisper-cli (None → PATH / models/whisper-cpp/)
    whisper_cpp_model: str | None = None  # ggml-модель (None → models/whisper-cpp/ggml-tiny.bin)

    # --- LLM ---
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    mock_brain: bool = False
    max_tokens: int = 90             # жёсткий лимит лаконичности
    temperature: float = 0.4
    max_history: int = 5             # скользящее окно диалога (реплик)

    # --- локальный «мозг» (llama-server / Ollama на телефоне) и гибрид ---
    llm_mode: str = "auto"           # auto|cloud|local|hybrid|mock
    llm_local_base_url: str = "http://127.0.0.1:8080/v1"   # llama-server --port 8080
    llm_local_model: str | None = None                     # None → спросить сервер
    llm_cloud_timeout: float = 10.0  # сколько ждать облако перед фолбэком (с)

    # --- озвучка ---
    tts_backend: str = "piper"       # piper | console | none
    piper_voice: str = "ru_RU-dmitri-medium"
    voice_dir: str = "models/voices"

    # --- поведение ---
    earcons: bool = True
    barge_in: bool = True            # перебивание ответа голосом
    once: bool = False               # ответить на один вопрос и выйти
    verbose: bool = False


def _set_if(env_name: str, cfg: Config, attr: str, cast=str) -> None:
    raw = os.environ.get(env_name)
    if raw is None or raw == "":
        return
    try:
        setattr(cfg, attr, cast(raw))
    except ValueError:
        pass


def apply_env(cfg: Config) -> Config:
    """Наложить переменные окружения AETHER_* (заполняет только unset-значения из CLI не знает)."""
    _set_if("AETHER_WAKE_WORD", cfg, "wake_word")
    if os.environ.get("AETHER_WAKE_WORD"):
        cfg.wake_word_set = True
    _set_if("AETHER_WAKE_BACKEND", cfg, "wake_backend")
    _set_if("AETHER_WAKE_THRESHOLD", cfg, "wake_threshold", float)
    _set_if("AETHER_FUZZY", cfg, "fuzzy", float)
    _set_if("AETHER_MIC", cfg, "mic")
    _set_if("AETHER_SPEAKER", cfg, "speaker")
    _set_if("AETHER_WINDOW_S", cfg, "window_s", float)
    _set_if("AETHER_SILENCE_MS", cfg, "silence_ms", int)
    _set_if("AETHER_STT_MODEL", cfg, "stt_model")
    _set_if("AETHER_WAKE_STT_MODEL", cfg, "wake_stt_model")
    _set_if("AETHER_LANGUAGE", cfg, "language")
    _set_if("AETHER_STT_BACKEND", cfg, "stt_backend")
    _set_if("AETHER_WHISPER_CPP_BIN", cfg, "whisper_cpp_bin")
    _set_if("AETHER_WHISPER_CPP_MODEL", cfg, "whisper_cpp_model")
    _set_if("AETHER_LLM_BASE_URL", cfg, "llm_base_url")
    _set_if("AETHER_LLM_API_KEY", cfg, "llm_api_key")
    _set_if("AETHER_LLM_MODEL", cfg, "llm_model")
    _set_if("AETHER_LLM_MODE", cfg, "llm_mode")
    _set_if("AETHER_LLM_LOCAL_BASE_URL", cfg, "llm_local_base_url")
    _set_if("AETHER_LLM_LOCAL_MODEL", cfg, "llm_local_model")
    _set_if("AETHER_LLM_CLOUD_TIMEOUT", cfg, "llm_cloud_timeout", float)
    if os.environ.get("AETHER_MOCK_BRAIN", "").lower() in ("1", "true", "yes"):
        cfg.mock_brain = True
    _set_if("AETHER_TTS_BACKEND", cfg, "tts_backend")
    _set_if("AETHER_PIPER_VOICE", cfg, "piper_voice")
    if os.environ.get("AETHER_NO_EARCONS", "").lower() in ("1", "true", "yes"):
        cfg.earcons = False
    if os.environ.get("AETHER_NO_BARGE_IN", "").lower() in ("1", "true", "yes"):
        cfg.barge_in = False
    return cfg


def resolve_llm(cfg: Config) -> tuple[str, str, str]:
    """Разрешить (base_url, api_key, model).

    Приоритет: явные настройки → OPENAI_API_KEY (OpenAI) → локальный Ollama.
    """
    base = cfg.llm_base_url or os.environ.get("AETHER_LLM_BASE_URL")
    key = cfg.llm_api_key or os.environ.get("AETHER_LLM_API_KEY")
    model = cfg.llm_model or os.environ.get("AETHER_LLM_MODEL")

    if not base:
        if os.environ.get("OPENAI_API_KEY"):
            base = "https://api.openai.com/v1"
            key = key or os.environ["OPENAI_API_KEY"]
            model = model or "gpt-4o-mini"
        else:
            # дефолт — локальный Ollama (OpenAI-совместимый API на 11434)
            base = "http://localhost:11434/v1"
            model = model or "llama3.2:3b"

    key = key or "not-needed"
    model = model or "llama3.2:3b"
    return base, key, model
