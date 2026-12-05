"""Аудио: микрофон (поток фреймов), аудиовыход (поток с очередью и stop), списки устройств."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import queue
import threading
from typing import Optional

import numpy as np

log = logging.getLogger("aether.audio")

AUDIO_HINTS = (
    "sounddevice/PortAudio недоступен.\n"
    "  Linux:   sudo apt install libportaudio2\n"
    "  macOS:   brew install portaudio\n"
    "  Windows: обычно работает из коробки (попробуйте pip install --force-reinstall sounddevice)"
)


def load_sounddevice():
    """Ленивый импорт sounddevice с понятной ошибкой (в sandbox/без PortAudio не падает на import)."""
    try:
        import sounddevice as sd

        return sd
    except Exception as e:  # OSError: PortAudio library not found
        raise RuntimeError(f"Не удалось загрузить sounddevice: {e}.\n{AUDIO_HINTS}") from e


class FrameIter:
    """Итератор фреймов: try_frame(timeout) → np.ndarray | None."""

    @property
    def exhausted(self) -> bool:
        return False

    def try_frame(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        raise NotImplementedError


class Microphone:
    """Живой микрофон: callback → очередь (с дропом старых при переполнении).

    На Android (OpenSL ES) часть устройств отказывается открывать поток на
    не-родовой частоте (напр. 16 кГц): тогда открываем на 48 кГц и даунсэмплим
    в callback'е до целевой частоты (усреднение по box-фильтру — для речи
    качества достаточно, whisper всё равно потом фильтрует).
    """

    ANDROID_FALLBACK_RATE = 48000

    def __init__(self, device: Optional[int] = None, samplerate: int = 16000, block_ms: int = 30) -> None:
        sd = load_sounddevice()
        self._samplerate = samplerate
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)  # ~6 c запаса
        self._downsample = 1

        def _cb(indata, frames, time_info, status):
            if status:
                log.debug("mic status: %s", status)
            frame = indata[:, 0]
            if self._downsample > 1:
                n = (frame.shape[0] // self._downsample) * self._downsample
                frame = frame[:n].reshape(-1, self._downsample).mean(axis=1)
            frame = np.asarray(frame, dtype=np.int16).copy()
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                try:  # дропаем самый старый — актуальны последние
                    self._q.get_nowait()
                    self._q.put_nowait(frame)
                except queue.Empty:
                    pass

        def _open(rate: int):
            return sd.InputStream(
                samplerate=rate,
                channels=1,
                dtype="int16",
                blocksize=int(rate * block_ms / 1000),
                device=device,
                callback=_cb,
            )

        try:
            self._stream = _open(samplerate)
        except Exception as e_first:
            if samplerate != self.ANDROID_FALLBACK_RATE:
                try:
                    self._stream = _open(self.ANDROID_FALLBACK_RATE)
                    self._downsample = self.ANDROID_FALLBACK_RATE // samplerate
                    log.info(
                        "поток на %d Гц отказ — открываю %d Гц с даунсэмплингом до %d Гц",
                        samplerate, self.ANDROID_FALLBACK_RATE, samplerate,
                    )
                except Exception:
                    raise self._friendly(e_first) from e_first
            else:
                raise self._friendly(e_first) from e_first
        self._stream.start()
        log.debug(
            "микрофон запущен: device=%s, %d Гц, блоки по %d мс, даунсэмпл=%d",
            device, samplerate, block_ms, self._downsample,
        )

    @staticmethod
    def _friendly(e: Exception) -> RuntimeError:
        return RuntimeError(
            "Android отказался открыть микрофон. Что сделать:\n"
            "  1) Настройки → Приложения → Termux → Разрешения → Микрофон → Разрешить;\n"
            "  2) закрыть приложения, которые могут держать микрофон (камера, звонок,\n"
            "     другой ассистент);\n"
            "  3) полностью закрыть Termux (смахнуть из списка задач) и запустить снова."
        )

    def frames_iter(self) -> FrameIter:
        return _QueueFrameIter(self._q)

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class TermuxMic:
    """Живой микрофон через Termux:API — когда Android не даёт RECORD_AUDIO самому Termux.

    Проверено по официальных манифестам: у termux-app разрешения на микрофон
    нет вовсе (поэтому в настройках и нет вкладки), а у приложения Termux:API
    оно есть. Поэтому пишем чанками: `termux-microphone-record -e aac` (ADTS,
    декодируется на лету) → ffmpeg → int16 16 кГц mono → та же очередь, что у
    Microphone. Цена обхода: звук приходит чанками по ~chunk_s секунд.
    """

    RECORDER = "termux-microphone-record"
    DECODER = "ffmpeg"

    def __init__(
        self,
        samplerate: int = 16000,
        chunk_s: float = 2.0,
        block_ms: int = 30,
        runner=None,
        which=None,
    ) -> None:
        self._samplerate = samplerate
        self._chunk_s = chunk_s
        self._block = max(1, int(samplerate * block_ms / 1000))
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=400)
        self._stop = threading.Event()
        self._runner = runner or subprocess.run
        self._which = which or shutil.which
        self._thread = threading.Thread(target=self._loop, daemon=True, name="termux-mic")
        self._fail_streak = 0

    @classmethod
    def available(cls, which=None) -> bool:
        w = which or shutil.which
        return bool(w(cls.RECORDER)) and bool(w(cls.DECODER))

    def start(self) -> None:
        self._thread.start()

    def _put(self, frame: np.ndarray) -> None:
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(frame)
            except queue.Empty:
                pass

    def _loop(self) -> None:
        # ВАЖНО: termux-microphone-record НЕ блокируется: старт записи — это
        # широковещание в приложение Termux:API, запись идёт там. Поэтому
        # схема чанка: старт → ждём chunk_s → команда quit (finalize файла)
        # → декод. Флаг -l здесь не нужен (и легко путается с цифрой 1).
        idx = 0
        while not self._stop.is_set():
            aac = os.path.join(tempfile.gettempdir(), f"aether-mic-{idx}.aac")
            idx += 1
            try:
                started = self._runner(
                    [self.RECORDER, "-e", "aac", "-f", aac],
                    capture_output=True,
                    timeout=30,
                )
                if getattr(started, "returncode", 1) != 0:
                    self._fail_streak += 1
                    if self._fail_streak in (1, 10):
                        log.warning(
                            "termux-microphone-record вернул код %s — микрофон через Termux:API не пишет",
                            getattr(started, "returncode", "?"),
                        )
                    self._stop.wait(2.0)
                    continue
                self._fail_streak = 0
                self._stop.wait(self._chunk_s)  # запись идёт в приложении Termux:API
                self._runner([self.RECORDER, "-q"], capture_output=True, timeout=30)
                self._feed(aac)
            except Exception as e:
                log.debug("chunk termux-mic не удался: %s", e)
            finally:
                try:
                    os.unlink(aac)
                except OSError:
                    pass

    def _feed(self, aac_path: str) -> None:
        pcm = self._decode(aac_path)
        if not pcm:
            self._stop.wait(0.3)  # файл мог ещё записываться — одна повторная попытка
            pcm = self._decode(aac_path)
        if not pcm:
            return
        arr = np.frombuffer(pcm, dtype=np.int16)
        for i in range(0, max(0, len(arr) - self._block + 1), self._block):
            if self._stop.is_set():
                return
            self._put(arr[i:i + self._block].copy())

    def _decode(self, aac_path: str) -> bytes:
        try:
            proc = self._runner(
                [
                    self.DECODER, "-v", "error", "-i", aac_path,
                    "-f", "s16le", "-ar", str(self._samplerate), "-ac", "1", "-",
                ],
                capture_output=True,
                timeout=60,
            )
        except Exception as e:
            log.debug("ffmpeg не запустился: %s", e)
            return b""
        if getattr(proc, "returncode", 1) != 0:
            log.debug("ffmpeg-декод чанка не удался: %s", getattr(proc, "stderr", b"")[:200])
            return b""
        return getattr(proc, "stdout", b"") or b""

    def frames_iter(self) -> FrameIter:
        return _QueueFrameIter(self._q)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


class _QueueFrameIter(FrameIter):
    def __init__(self, q: "queue.Queue[np.ndarray]") -> None:
        self._q = q

    def try_frame(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        try:
            return self._q.get(timeout=timeout) if timeout else self._q.get_nowait()
        except queue.Empty:
            return None


def _resample(pcm: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Линейная интерполяция частоты — для тонов и голоса достаточно."""
    if sr_in == sr_out or len(pcm) == 0:
        return pcm
    n_out = max(1, int(len(pcm) * sr_out / sr_in))
    x_in = np.arange(len(pcm)) / float(sr_in)
    x_out = np.arange(n_out) / float(sr_out)
    return np.interp(x_out, x_in, pcm.astype(np.float32)).astype(np.int16)


class AudioOutput:
    """Динамик: фоновый поток, очередь фрагментов, stop() сбрасывает всё.

    На Android (OpenSL ES) вывод может отказать и на «родовой» частоте, и
    вообще: тогда после двух ошибок поток помечается мёртвым и тоны
    молча пропускаются (речь в Termux-режиме и так идёт через системный TTS,
    мимо PortAudio). Открытие — с фолбэком на 48 кГц и ресэмплингом.
    """

    kind = "audio"
    ANDROID_FALLBACK_RATE = 48000

    def __init__(self, device: Optional[int] = None, samplerate: int = 22050) -> None:
        self._sd = load_sounddevice()
        self._device = device
        self._sr = samplerate
        self._q: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._busy = False
        self._closed = False
        self._stream = None
        self._dead = False
        self._fails = 0
        self._thread = threading.Thread(target=self._worker, daemon=True, name="aether-audio")
        self._thread.start()

    @property
    def samplerate(self) -> int:
        return self._sr

    @property
    def is_playing(self) -> bool:
        return self._busy or not self._q.empty()

    @property
    def dead(self) -> bool:
        """True, если аудиовыход признан нерабочим (тоны пропускаются)."""
        return self._dead

    def play(self, pcm: np.ndarray, samplerate: Optional[int] = None, tag: str = "") -> None:
        if pcm is None or len(pcm) == 0 or self._dead:
            return
        sr = int(samplerate or self._sr)
        self._stop.clear()
        self._q.put((np.ascontiguousarray(pcm, dtype=np.int16), sr))

    def say(self, text: str) -> None:
        log.info("🔈 %s", text)

    def stop(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _open_stream(self, sr: int):
        """Открывает выходной поток; при отказе пробует 48 кГц (OpenSL ES)."""
        try:
            return self._sd.OutputStream(
                samplerate=sr, channels=1, dtype="int16", device=self._device
            )
        except Exception:
            if sr == self.ANDROID_FALLBACK_RATE:
                raise
            return self._sd.OutputStream(
                samplerate=self.ANDROID_FALLBACK_RATE,
                channels=1,
                dtype="int16",
                device=self._device,
            )

    def _worker(self) -> None:
        while not self._closed:
            item = self._q.get()
            if item is None:
                break
            if self._dead:
                continue
            pcm, sr = item
            if self._stop.is_set():
                continue
            self._busy = True
            try:
                if self._stream is None or self._stream.samplerate != sr:
                    if self._stream is not None:
                        try:
                            self._stream.close()
                        except Exception:
                            pass
                    self._stream = self._open_stream(sr)
                    self._sr = self._stream.samplerate
                data = _resample(pcm, sr, self._stream.samplerate)
                chunk = max(1, int(self._stream.samplerate * 0.05))
                for i in range(0, len(data), chunk):
                    if self._stop.is_set():
                        break
                    self._stream.write(data[i : i + chunk])
                self._fails = 0
            except Exception as e:
                self._fails += 1
                if self._fails >= 2:
                    # Android может отказать и в выводе: не спамим ERROR,
                    # молча глушим тоны — речь в Termux-режиме идёт через TTS
                    self._dead = True
                    log.warning(
                        "Аудиовыход не работает (%s) — тоны-сигналы пропускаются; "
                        "речь пойдёт через системный TTS", e
                    )
                else:
                    log.error("аудиовыход: %s", e)
                if self._stream is not None:
                    try:
                        self._stream.close()
                    except Exception:
                        pass
                    self._stream = None
            finally:
                self._busy = False

    def close(self) -> None:
        self._closed = True
        self._q.put(None)
        try:
            self._thread.join(timeout=1.0)
        except Exception:
            pass
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass


class ConsoleOutput:
    """Текст вместо звука: для отладки и headless-режима."""

    kind = "console"
    is_playing = False
    samplerate = 16000

    def play(self, pcm: np.ndarray, samplerate: Optional[int] = None, tag: str = "") -> None:
        log.debug("[♪ %d сэмплов @ %s Hz]", len(pcm), samplerate)

    def say(self, text: str) -> None:
        print(f"🔈 {text}", flush=True)

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class NullOutput:
    """Полная тишина: ничего не проигрывать и не печатать."""

    kind = "audio"
    is_playing = False
    samplerate = 16000

    def play(self, pcm: np.ndarray, samplerate: Optional[int] = None, tag: str = "") -> None:
        log.debug("[null output %d сэмплов]", len(pcm))

    def say(self, text: str) -> None:
        log.debug("[null] %s", text)

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class TermuxOutput:
    """Вывод для Android/Termux: текст — системным TTS (termux-tts-speak),
    тоны (earcon'ы) — через опциональный аудиовыход PortAudio.

    say() блокирующий: предложение озвучено → следующий. Barge-in в этом
    режиме не отслеживается (прототип): TTS-голос идёт мимо микрофонного
    конвейера.
    """

    def __init__(self, bridge, audio=None) -> None:
        self._bridge = bridge
        self._audio = audio

    @property
    def kind(self) -> str:
        return "audio" if self._audio is not None else "console"

    @property
    def samplerate(self) -> int:
        return self._audio.samplerate if self._audio is not None else 16000

    @property
    def is_playing(self) -> bool:
        return bool(self._audio is not None and self._audio.is_playing)

    @property
    def tone_output(self) -> bool:
        """Есть ли рабочий PortAudio-выход для тонов (earcon'ов).

        Речь от этого не зависит: say() идёт через системный TTS Termux:API.
        Остановленный поток (Android отказывает PortAudio в выводе) считаем
        отсутствующим выходом — иначе earcon'ы просто терялись бы молча.
        """
        return self._audio is not None and not getattr(self._audio, "dead", False)

    @property
    def voice_confirmation(self) -> bool:
        """True — earcon «слушаю» заменяется произнесённым словом: на Android
        тонов нет, и пользователю нужен слышимый сигнал «задавай вопрос».
        Конвейер по этому флагу глушит микрофон на момент подтверждения."""
        return not self.tone_output

    def play(self, pcm: np.ndarray, samplerate: Optional[int] = None, tag: str = "") -> None:
        if self.tone_output:
            self._audio.play(pcm, samplerate)
        elif tag == "listen":
            # тонового выхода нет — подтверждаем голосом: в наушниках звучит
            # «Слушаю», и пользователь знает, что ассистент готов
            self.say("Слушаю")
        else:
            log.debug("[termux] тон пропущен (нет аудиовыхода): %d сэмплов", len(pcm))

    def say(self, text: str) -> None:
        if not self._bridge.speak(text):
            # системного TTS нет — печатаем, чтобы текст не терялся
            print(f"🔈 {text}", flush=True)

    def stop(self) -> None:
        if self._audio is not None:
            self._audio.stop()

    def close(self) -> None:
        if self._audio is not None:
            self._audio.close()


def resolve_device(spec: Optional[str], kind: str = "input") -> Optional[int]:
    """Индекс устройства по номеру или подстроке имени."""
    if spec is None:
        return None
    try:
        return int(spec)
    except ValueError:
        pass
    sd = load_sounddevice()
    needle = spec.lower()
    for i, d in enumerate(sd.query_devices()):
        if needle in str(d.get("name", "")).lower():
            if kind == "input" and d.get("max_input_channels", 0) > 0:
                return i
            if kind == "output" and d.get("max_output_channels", 0) > 0:
                return i
    raise RuntimeError(f"Устройство не найдено: {spec!r} ({kind}). Проверьте: aether devices")


def list_devices() -> int:
    sd = load_sounddevice()
    devices = sd.query_devices()
    try:
        default_in, default_out = sd.default.device
    except Exception:
        default_in, default_out = None, None

    print("Входы (микрофоны):")
    found = False
    for i, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0:
            found = True
            mark = "  ← по умолчанию" if i == default_in else ""
            print(f"  [{i}] {d['name']}  ({d['max_input_channels']} к., {int(d.get('default_samplerate', 16000))} Hz){mark}")
    if not found:
        print("  (не найдено)")

    print("Выходы (динамики/наушники):")
    found = False
    for i, d in enumerate(devices):
        if d.get("max_output_channels", 0) > 0:
            found = True
            mark = "  ← по умолчанию" if i == default_out else ""
            print(f"  [{i}] {d['name']}  ({d['max_output_channels']} к., {int(d.get('default_samplerate', 44100))} Hz){mark}")
    if not found:
        print("  (не найдено)")

    print("\nУказать устройство: aether listen --mic <индекс или подстрока имени>")
    return 0
