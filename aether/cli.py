"""CLI «Эфира»: listen | devices | wake-words | selftest."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Optional

from .config import Config, apply_env

log = logging.getLogger("aether.cli")


def _add_listen_flags(pl: argparse.ArgumentParser) -> None:
    g = pl.add_argument_group("кодовое слово")
    g.add_argument("--wake-word", default=None,
                   help="кодовое слово (по умолчанию: эфир). Любое слово/фраза — бэкенд stt распознаёт транскрибацией")
    g.add_argument("--wake-backend", choices=["auto", "stt", "oww"], default=None,
                   help="auto: stt, если доступен faster-whisper, иначе oww (по умолчанию auto)")
    g.add_argument("--oww-model", default=None,
                   help="модель для oww: предобученная (hey_jarvis, alexa, ...) или путь к .onnx")
    g.add_argument("--wake-threshold", type=float, default=None, help="oww: порог срабатывания (0..1)")
    g.add_argument("--fuzzy", type=float, default=None, help="stt: допуск нестрогого совпадения (0..1)")
    g.add_argument("--no-earcons", dest="earcons", action="store_false", default=None,
                   help="выключить звуковые сигналы")
    g.add_argument("--no-barge-in", dest="barge_in", action="store_false", default=None,
                   help="не перебивать ответ голосом")
    g.add_argument("--once", action="store_true", default=None,
                   help="ответить на один вопрос и выйти")

    g2 = pl.add_argument_group("окно вопроса")
    g2.add_argument("--window", type=float, default=None, help="секунд на начало вопроса после кодового слова")
    g2.add_argument("--silence-ms", type=int, default=None, help="тишина (мс), закрывающая фразу")
    g2.add_argument("--max-utterance", type=float, default=None, help="макс. длина фразы вопроса (с)")
    g2.add_argument("--vad-min-rms", type=float, default=None,
                    help="порог VAD (0..32767): выше — меньше ложных пробуждений на шуме")

    g3 = pl.add_argument_group("распознавание речи")
    g3.add_argument("--stt-model", default=None, help="faster-whisper модель для вопроса (tiny/base/small/...)")
    g3.add_argument("--wake-stt-model", default=None, help="модель для кодового слова (легче/быстрее)")
    g3.add_argument("--language", default=None, help="подсказка языка STT (напр. ru)")
    g3.add_argument("--stt-backend", choices=["auto", "faster-whisper", "whisper-cpp"], default=None,
                    help="движок STT: auto (нет faster-whisper → whisper.cpp), whisper-cpp — для Termux/Android")
    g3.add_argument("--whisper-cpp-bin", default=None, help="путь к whisper-cli (или PATH / models/whisper-cpp/)")
    g3.add_argument("--whisper-cpp-model", default=None, help="ggml-модель whisper.cpp (по умолчанию models/whisper-cpp/ggml-tiny.bin)")

    g4 = pl.add_argument_group("LLM")
    g4.add_argument("--llm-base-url", default=None, help="OpenAI-совместимый API (по умолчанию OPENAI_API_KEY → OpenAI, иначе Ollama)")
    g4.add_argument("--llm-model", default=None)
    g4.add_argument("--llm-api-key", default=None)
    g4.add_argument("--mock-brain", action="store_true", default=None,
                    help="заготовленные ответы — проверить конвейер без LLM")
    g4.add_argument("--brain", dest="llm_mode", choices=["auto", "cloud", "local", "hybrid", "mock"], default=None,
                    help="режим мозга: auto (локальный сервер найден → гибрид), cloud, local, hybrid, mock")
    g4.add_argument("--llm-local-base-url", default=None,
                    help="локальный llama-server/Ollama (по умолчанию http://127.0.0.1:8080/v1)")
    g4.add_argument("--llm-local-model", default=None,
                    help="имя локальной модели (по умолчанию — первая с сервера)")

    g5 = pl.add_argument_group("озвучка")
    g5.add_argument("--tts", dest="tts_backend", choices=["piper", "termux", "console", "none"], default=None,
                    help="piper (локальный, по умолчанию) | termux (системный TTS Android) | console (текст) | none (тишина)")
    g5.add_argument("--piper-voice", default=None,
                    help="голос Piper: путь к .onnx или имя (ru_RU-dmitri-medium, en_US-lessac-medium, ...)")

    g6 = pl.add_argument_group("аудио")
    g6.add_argument("--mic", default=None, help="микрофон: индекс или подстрока имени (aether devices)")
    g6.add_argument("--speaker", default=None, help="динамик/наушники: индекс или подстрока имени")

    pl.add_argument("--phone", action="store_true", default=None,
                    help="пресет для бюджетного телефона: tiny-модели whisper, язык ru, "
                         "Termux TTS если доступен (перекрывается флагами)")
    pl.add_argument("-v", "--verbose", action="store_true", default=None, help="подробный лог")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aether",
        description="«Эфир» — голосовой ассистент-шёпот в наушниках: кодовое слово → вопрос → ответ в 1–3 предложения.",
    )
    sub = p.add_subparsers(dest="cmd")

    pl = sub.add_parser("listen", help="основной режим: слушать кодовое слово и отвечать")
    _add_listen_flags(pl)

    sub.add_parser("devices", help="список микрофонов и динамиков")
    sub.add_parser("wake-words", help="какие кодовые слова доступны и как задать своё")
    sub.add_parser("doctor", help="диагностика: звук, STT, озвучка, LLM, Termux")

    st = sub.add_parser("selftest", help="прогон конвейера на фейках — без микрофона, моделей и сети")
    st.add_argument("-v", "--verbose", action="store_true")

    return p


def _apply_phone_preset(cfg: Config) -> Config:
    """Пресет для бюджетного телефона (напр. realme C71, Unisoc T7250, 4–8 ГБ RAM):
    лёгкие whisper-модели, русская подсказка языка, Termux TTS если доступен.
    Любой флаг перекрывает пресет; переменные окружения — тоже."""
    cfg.stt_model = "tiny"
    cfg.wake_stt_model = "tiny"
    cfg.language = cfg.language or "ru"
    if cfg.tts_backend == "piper":
        from .termux import TermuxBridge

        if TermuxBridge().tts_available():
            cfg.tts_backend = "termux"
    return cfg


def _cfg_from_args(args: argparse.Namespace) -> Config:
    cfg = Config()
    if getattr(args, "phone", False):
        _apply_phone_preset(cfg)
    apply_env(cfg)
    # CLI важнее окружения: накладываем только явно переданные флаги
    mapping = {
        "wake_word": "wake_word", "wake_backend": "wake_backend", "oww_model": "oww_model",
        "wake_threshold": "wake_threshold", "fuzzy": "fuzzy", "earcons": "earcons",
        "barge_in": "barge_in", "once": "once", "window": "window_s",
        "silence_ms": "silence_ms", "max_utterance": "max_utterance_s",
        "vad_min_rms": "vad_min_rms",
        "stt_model": "stt_model", "wake_stt_model": "wake_stt_model", "language": "language",
        "stt_backend": "stt_backend", "whisper_cpp_bin": "whisper_cpp_bin",
        "whisper_cpp_model": "whisper_cpp_model",
        "llm_base_url": "llm_base_url", "llm_model": "llm_model", "llm_api_key": "llm_api_key",
        "mock_brain": "mock_brain", "tts_backend": "tts_backend", "piper_voice": "piper_voice",
        "mic": "mic", "speaker": "speaker", "verbose": "verbose",
        "llm_mode": "llm_mode", "llm_local_base_url": "llm_local_base_url",
        "llm_local_model": "llm_local_model",
    }
    for flag, field in mapping.items():
        value = getattr(args, flag, None)
        if value is not None:
            setattr(cfg, field, value)
    if cfg.wake_word is not None and getattr(args, "wake_word", None) is not None:
        cfg.wake_word = cfg.wake_word.strip()
        cfg.wake_word_set = True
    return cfg


def cmd_listen(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    logging.basicConfig(
        level=logging.DEBUG if cfg.verbose else logging.INFO,
        format="%(levelname)-7s %(message)s",
    )

    # --- распознавание речи + кодовое слово ---
    from .stt import make_stt_pair
    from .wakeword import make_wake_backend

    try:
        stt_question, stt_wake = make_stt_pair(cfg)
        wake = make_wake_backend(cfg, stt_factory=lambda: stt_wake)
    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2

    # --- мозг (cloud / local / hybrid / mock — см. make_brain) ---
    from .brain import make_brain

    brain = make_brain(cfg)

    # --- озвучка ---
    tts, output = _make_tts_output(cfg)
    if not getattr(output, "tone_output", True):
        if getattr(output, "voice_confirmation", False):
            log.info("Тонового выхода нет — подтверждение «Слушаю» пойдёт голосом (системный TTS).")
        else:
            log.warning(
                "ПортAudio-аудиовыход недоступен: тоны-сигналы отключены, "
                "ответы пойдут системным TTS Android (или текстом, если и его нет)"
            )

    from .earcons import EarconPlayer

    earcons = EarconPlayer(output, enabled=cfg.earcons)

    # --- конвейер (с supervisor-перезапуском: BT-наушники отвалились, сбой потока) ---
    from .audio import Microphone, TermuxMic, resolve_device
    from .pipeline import Pipeline

    def open_mic():
        try:
            mic_device = resolve_device(cfg.mic, kind="input")
            return Microphone(device=mic_device, samplerate=cfg.samplerate)
        except RuntimeError:
            # Android не даёт RECORD_AUDIO самому Termux (этого разрешения в его
            # манифесте нет) — забираем звук через приложение Termux:API, чанками
            if TermuxMic.available():
                log.warning(
                    "Микрофон PortAudio отказал (Android не даёт Termux разрешение) — "
                    "звук через Termux:API, чанками ~2 с"
                )
                mic = TermuxMic(samplerate=cfg.samplerate)
                mic.start()
                return mic
            raise

    # fail-fast: если микрофона нет вовсе — сообщение и код 2, без цикла
    try:
        open_mic().close()
    except RuntimeError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        output.close()
        return 2

    # на Android (Termux) удерживаем wakelock, иначе система уснёт с микрофоном
    from .termux import TermuxBridge

    bridge = TermuxBridge()
    locked = bridge.wake_lock()
    if locked:
        log.info("Termux wakelock активирован")

    def run_once() -> str:
        """Один заход конвейера: 'stop' — штатный выход, 'restart' — сбой, 'fatal' — нет микрофона."""
        try:
            mic = open_mic()
        except RuntimeError as e:
            print(f"Ошибка: {e}", file=sys.stderr)
            return "fatal"
        pipe = Pipeline(cfg, wake, stt_question, brain, tts, output, earcons)
        try:
            pipe.run(mic)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # микрофон отвалился (BT-наушники), сбой потока и т.п.
            log.warning("Конвейер упал: %s: %s", type(e).__name__, e)
            return "restart"
        finally:
            mic.close()
        return "stop"  # pipeline сам ловит Ctrl+C и выходит штатно

    restarts = 0
    code = 0
    try:
        code = run_supervised(run_once, sleep=time.sleep, log_info=log.info)
    finally:
        if locked:
            bridge.wake_unlock()
        output.close()
    return code


def run_supervised(run_once, sleep=time.sleep, log_info=print) -> int:
    """Цикл-супервайзер: гоняет run_once(), перезапуская при сбое с экспоненциальным backoff.

    run_once() -> 'stop' (штатный выход, код 0), 'restart' (сбой — перезапустить),
    'fatal' (микрофона нет — код 2). KeyboardInterrupt пробрасывается наружу.
    Возвращает код выхода и печатает сводку перезапусков через log_info.
    """
    restarts = 0
    try:
        while True:
            verdict = run_once()
            if verdict == "stop":
                return 0
            if verdict == "fatal":
                return 2
            restarts += 1
            pause = min(2 ** min(restarts - 1, 4), 16)  # 1, 2, 4, 8, 16 с
            log_info("Перезапуск через %d с (попытка %d).", pause, restarts)
            sleep(pause)
    finally:
        if restarts:
            log_info("Итого перезапусков: %d", restarts)


def _make_audio_sink(cfg: Config):
    """AudioOutput (PortAudio) или None — с предупреждением."""
    try:
        from .audio import AudioOutput, resolve_device

        return AudioOutput(device=resolve_device(cfg.speaker, kind="output"))
    except Exception as e:
        log.warning("Аудиовыход недоступен (%s).", e)
        return None


def _make_termux_output(cfg: Config):
    from .audio import TermuxOutput
    from .termux import TermuxBridge
    from .tts import TermuxTTS

    # Android: PortAudio-выход не работает в принципе (OpenSL ES отказывает —
    # «Stream is stopped»), тоны просто терялись бы с ERROR-шумом. Не пробуем:
    # earcon «слушаю» заменяет голосовое подтверждение системным TTS.
    return TermuxTTS(), TermuxOutput(TermuxBridge(), audio=None)


def _make_tts_output(cfg: Config):
    if cfg.tts_backend == "console":
        from .audio import ConsoleOutput
        from .tts import ConsoleTTS

        return ConsoleTTS(), ConsoleOutput()
    if cfg.tts_backend == "none":
        from .audio import NullOutput
        from .tts import NullTTS

        return NullTTS(), NullOutput()
    if cfg.tts_backend == "termux":
        return _make_termux_output(cfg)

    # piper (по умолчанию) с мягкими фолбэками: termux TTS → консоль
    from .termux import TermuxBridge
    from .tts import PiperTTS

    bridge = TermuxBridge()
    try:
        tts = PiperTTS(cfg.piper_voice, cache_dir=cfg.voice_dir)
        _ = tts.samplerate  # форсируем загрузку (голос может скачиваться)
        sink = _make_audio_sink(cfg)
        if sink is not None:
            return tts, sink
        if bridge.tts_available():
            log.info("Piper готов, но аудиовыхода нет — включаю Termux TTS.")
            return _make_termux_output(cfg)
        from .audio import ConsoleOutput
        from .tts import ConsoleTTS

        return ConsoleTTS(), ConsoleOutput()
    except Exception as e:
        log.warning("Piper недоступен (%s).", e)
        if bridge.tts_available():
            return _make_termux_output(cfg)
        from .audio import ConsoleOutput
        from .tts import ConsoleTTS

        return ConsoleTTS(), ConsoleOutput()


def cmd_devices(_args: argparse.Namespace) -> int:
    from .audio import list_devices

    try:
        return list_devices()
    except RuntimeError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2


def cmd_wake_words(_args: argparse.Namespace) -> int:
    print("Кодовое слово может быть ЛЮБЫМ — основной бэкенд распознаёт его транскрибацией:")
    print("  aether listen --wake-word эфир")
    print("  (любое слово или фраза, любой язык; при первом запуске скачается модель whisper)")
    print()
    try:
        import openwakeword

        print("Предобученные модели openwakeword (быстрые ~0.1 с, но только эти слова):")
        for name in openwakeword.MODELS:
            print(f"  {name}")
        print()
        print("  aether listen --wake-backend oww --oww-model hey_jarvis")
        print("  aether listen --wake-backend oww --oww-model /path/to/custom.onnx")
    except ImportError:
        print("(openwakeword не установлен: pip install 'aether-ai[oww]' —"
              " тогда будут доступны быстрые предобученные слова)")
    print()
    print("Как сделать своё слово быстрым (обучение .onnx) — docs/wake-word.md")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    from .doctor import run_doctor

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    return run_doctor()


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 0
    try:
        if args.cmd == "listen":
            return cmd_listen(args)
        if args.cmd == "devices":
            return cmd_devices(args)
        if args.cmd == "wake-words":
            return cmd_wake_words(args)
        if args.cmd == "doctor":
            return cmd_doctor(args)
        if args.cmd == "selftest":
            from .selftest import run_selftest

            return run_selftest(verbose=args.verbose)
    except KeyboardInterrupt:
        print()
        return 130
    except RuntimeError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
