"""`aether doctor` — диагностика: всё, что нужно, чтобы «Эфир» слушал.

Проверяет Python, звук (PortAudio/устройства), STT-бэкенды, озвучку
(Piper / Termux TTS / консоль), доступность LLM и Termux-инструменты.
Запускается на телефоне в первую очередь — экономит часы гадания.
"""

from __future__ import annotations

import logging
import sys
from typing import Callable, Optional

from .config import Config, apply_env, resolve_llm
from .termux import TermuxBridge

log = logging.getLogger("aether.doctor")

OK, WARN, FAIL, INFO = "✓", "!", "✗", "·"

HttpGet = Callable[[str, float], "tuple[bool, str]"]


def default_http_get(url: str, timeout: float) -> tuple[bool, str]:
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return True, f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        # 401/403 — сервер жив, вопрос в ключе: это «достичимо»
        if e.code in (401, 403):
            return True, f"HTTP {e.code} (сервер отвечает; проверьте ключ)"
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _mod_version(mod_name: str) -> str:
    try:
        mod = __import__(mod_name)
        return str(getattr(mod, "__version__", ""))
    except Exception:
        return ""


def run_doctor(cfg: Optional[Config] = None, bridge: Optional[TermuxBridge] = None,
               http_get: Optional[HttpGet] = None) -> int:
    cfg = cfg or Config()
    apply_env(cfg)
    bridge = bridge or TermuxBridge()
    http_get = http_get or default_http_get

    results: list[tuple[str, str, str]] = []

    def add(level: str, name: str, detail: str = "") -> None:
        results.append((level, name, detail))

    # --- Python ---
    py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    add(OK if sys.version_info >= (3, 10) else FAIL, f"Python {py}",
        "" if sys.version_info >= (3, 10) else "нужен 3.10+")

    # --- numpy ---
    try:
        import numpy  # noqa: F401

        add(OK, "numpy", _mod_version("numpy"))
    except ImportError:
        add(FAIL, "numpy", "pip install numpy")

    # --- звук: PortAudio + устройства ---
    try:
        from .audio import load_sounddevice

        sd = load_sounddevice()
        add(OK, "PortAudio / sounddevice")
        devices = sd.query_devices()
        has_in = any(d.get("max_input_channels", 0) > 0 for d in devices)
        has_out = any(d.get("max_output_channels", 0) > 0 for d in devices)
        add(OK if has_in else FAIL, "микрофон",
            "" if has_in else "не найден — aether devices / подключите гарнитуру")
        add(OK if has_out else WARN, "аудиовыход",
            "" if has_out else "динамиков нет — останется текстовый вывод")
    except Exception as e:
        add(FAIL, "PortAudio / sounddevice", str(e).splitlines()[0])

    # --- STT-бэкенды ---
    stt_ok = oww_ok = False
    try:
        import faster_whisper  # noqa: F401

        stt_ok = True
        add(OK, "faster-whisper (кодовое слово + вопрос)", _mod_version("faster_whisper"))
    except ImportError:
        from .termux import is_termux

        if is_termux():
            add(INFO, "faster-whisper", "на Android не нужен и не ставится — STT идёт через whisper.cpp")
        else:
            add(WARN, "faster-whisper", "нет — pip install 'aether-ai[stt]'")
        # фолбэк для Termux/Android: whisper.cpp (subprocess)
        import shutil

        exe = cfg.whisper_cpp_bin or shutil.which("whisper-cli") or "models/whisper-cpp/whisper-cli"
        model = cfg.whisper_cpp_model or "models/whisper-cpp/ggml-tiny.bin"
        import os

        if os.path.exists(exe) and os.path.exists(model):
            stt_ok = True
            add(OK, "whisper.cpp (STT)", f"{exe} + {model}")
        elif is_termux():
            add(WARN, "whisper.cpp", "нет — bash scripts/build-whisper-cpp.sh (это и есть STT телефона)")
        else:
            add(WARN, "whisper.cpp", "нет — bash scripts/build-whisper-cpp.sh (опциональный фолбэк)")
    try:
        import openwakeword  # noqa: F401

        oww_ok = True
        add(OK, "openwakeword (быстрый бэкенд)", _mod_version("openwakeword"))
    except ImportError:
        add(INFO, "openwakeword", "не установлен (нужен только для --wake-backend oww)")
    if not stt_ok and not oww_ok:
        add(
            FAIL,
            "детектор кодового слова",
            "нет ни одного бэкенда: на телефоне — bash scripts/build-whisper-cpp.sh,"
            " на компьютере — pip install 'aether-ai[all]'",
        )

    backend = cfg.wake_backend
    if backend == "auto":
        backend = "stt" if stt_ok else ("oww" if oww_ok else "—")
    add(INFO, "кодовое слово", f"«{cfg.wake_word}», бэкенд {backend}")

    # --- озвучка ---
    piper_ok = False
    try:
        try:
            import piper_tts  # noqa: F401
        except ImportError:
            import piper  # noqa: F401

        piper_ok = True
        add(OK, "Piper TTS", _mod_version("piper_tts"))
    except ImportError:
        add(WARN, "Piper TTS", "нет — pip install 'aether-ai[tts]'")

    if bridge.tts_available():
        add(OK, "Termux TTS (termux-tts-speak)", "системный голос Android, русский офлайн")
    else:
        add(INFO, "Termux TTS", "termux-tts-speak не найден (Termux:API?)")

    if not piper_ok and not bridge.tts_available():
        add(WARN, "озвучка", "ни Piper, ни Termux TTS — ответы будут только текстом")

    # --- LLM: режим, облако, локальный сервер ---
    mode = "mock" if cfg.mock_brain else cfg.llm_mode
    add(INFO, "режим мозга", mode)

    if mode == "mock":
        add(INFO, "LLM", "mock (заготовленные ответы)")
    else:
        if mode in ("auto", "cloud", "hybrid"):
            base, _key, model = resolve_llm(cfg)
            reachable, detail = http_get(base.rstrip("/") + "/models", 3.0)
            if reachable:
                add(OK, f"облачный мозг: {model}", f"{base} — {detail}")
            else:
                add(WARN, f"облачный мозг: {model}",
                    f"{base} — {detail}. Запустите Ollama (ollama serve), задайте "
                    f"OPENAI_API_KEY, или --mock-brain / --brain local")

        if mode in ("auto", "local", "hybrid"):
            local_reachable, local_detail = http_get(cfg.llm_local_base_url.rstrip("/") + "/models", 2.0)
            if local_reachable:
                add(OK, "локальный мозг (llama-server)", f"{cfg.llm_local_base_url} — {local_detail}")
            elif mode == "local":
                add(FAIL, "локальный мозг (llama-server)",
                    f"{cfg.llm_local_base_url} — {local_detail}. Запустите scripts/run-local-brain.sh")
            else:
                add(INFO, "локальный мозг",
                    f"{cfg.llm_local_base_url} не обнаружен — офлайн-режим выключен "
                    f"(scripts/run-local-brain.sh)")

    # --- Termux: батарея и wakelock ---
    if bridge.has("termux-wake-lock"):
        add(OK, "termux-wake-lock", "доступен (включается автоматически при listen)")
    if bridge.has("termux-battery-status"):
        bat = bridge.battery()
        if bat:
            add(INFO, "батарея", f"{bat.get('percentage', '?')}%, {bat.get('status', '?')}")

    # --- итог ---
    print("AetherAI doctor — диагностика «Эфира»:")
    for level, name, detail in results:
        line = f"  {level} {name}"
        if detail:
            line += f" — {detail}"
        print(line)
    fails = sum(1 for lv, _n, _d in results if lv == FAIL)
    warns = sum(1 for lv, _n, _d in results if lv == WARN)
    w = "предупреждение" if warns == 1 else "предупреждений"
    if fails:
        print(f"\nИТОГ: {fails} критичных проблемы(а), {warns} {w} — исправьте ✗ и повторите")
        return 1
    print(f"\nИТОГ: готов к работе ({warns} {w})" if warns else "\nИТОГ: готов к работе ✓")
    return 0
