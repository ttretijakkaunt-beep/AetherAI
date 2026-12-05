"""Конвейер «Эфира»: кодовое слово → окно вопроса → STT → LLM → TTS.

Гарантия концепции: в состоянии IDLE микрофон «кормит» ТОЛЬКО детектор
кодового слова. Вся остальная речь игнорируется, пока слово не сказано.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Callable, Optional

import numpy as np

from .brain import BrainError
from .config import Config
from .textutil import SentenceSplitter, detect_command, find_keyword, normalize_text
from .vad import EnergyVad
from .wakeword import WakeEvent

log = logging.getLogger("aether.pipeline")


class State:
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class Pipeline:
    def __init__(self, cfg: Config, wake, stt, brain, tts, output, earcons) -> None:
        self.cfg = cfg
        self.wake = wake
        self.stt = stt
        self.brain = brain
        self.tts = tts
        self.output = output
        self.earcons = earcons

        self.state = State.IDLE
        self.history: deque[tuple[str, str]] = deque(maxlen=cfg.max_history * 2)
        self._answers = 0

        self._last_pcm: Optional[np.ndarray] = None
        self._last_sr = 22050
        self._cur_parts: list[np.ndarray] = []

        self._listen_vad = EnergyVad(
            samplerate=cfg.samplerate, min_rms=cfg.vad_min_rms, ratio=cfg.vad_ratio
        )
        self._barge_vad = EnergyVad(
            samplerate=cfg.samplerate,
            min_rms=cfg.vad_min_rms * 1.3,
            ratio=cfg.vad_ratio,
            hangover_ms=200.0,
        )
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, int(400 / 30)))

        # состояние окна вопроса
        self._buf: list[np.ndarray] = []
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._spoke = False
        self._deadline = 0.0
        self._turn_t0 = 0.0
        self._relisten = 0
        self._mute_until = 0.0
        self._clock: Callable[[], float] = time.monotonic

    # ------------------------------------------------------------------ loop

    def run(self, mic) -> None:
        it = mic.frames_iter()
        # виртуальные часы (тесты/selftest) подхватываются автоматически
        self._clock = getattr(it, "clock", None) or time.monotonic

        log.info(
            "Слушаю кодовое слово «%s» (бэкенд: %s). Скажите его — и задайте вопрос. Ctrl+C — выход.",
            self.cfg.wake_word,
            getattr(self.wake, "name", "?"),
        )
        try:
            while True:
                frame = it.try_frame(0.2)
                if frame is None:
                    if getattr(it, "exhausted", False):
                        break
                    continue
                self._preroll.append(frame)

                if self.state == State.IDLE:
                    ev = self.wake.process(frame)
                    if ev is not None:
                        self._on_wake(ev, it)
                elif self.state == State.LISTENING:
                    self._on_listening(frame, it)

                if self.cfg.once and self._answers and self.state == State.IDLE:
                    break
        except KeyboardInterrupt:
            log.info("Выход.")
        finally:
            self.output.stop()

    # ------------------------------------------------------------------ wake

    def _on_wake(self, ev: WakeEvent, it) -> None:
        self._turn_t0 = self._clock()
        self._relisten = 0
        log.info(
            "👂 Кодовое слово (источник: %s%s)",
            ev.source,
            f", score {ev.score:.2f}" if ev.score else "",
        )
        self.earcons.play("listen")
        if getattr(self.output, "voice_confirmation", False):
            # на Android earcon «listen» прозвучал голосом («Слушаю») — глушим
            # микрофон, чтобы телефон не записал собственное подтверждение
            self._mute_until = self._clock() + self.cfg.confirm_mute_s
        trailing = (ev.trailing or "").strip()
        if trailing:
            # вопрос прозвучал в одном дыхании с кодовым словом
            self._handle_question(trailing, it)
        else:
            self._enter_listening()

    # -------------------------------------------------------------- listening

    def _enter_listening(self) -> None:
        self.state = State.LISTENING
        self._listen_vad.reset()
        self._buf = list(self._preroll)  # пре-ролл: не обрезаем начало вопроса
        self._speech_ms = sum(len(f) for f in self._buf) / self.cfg.samplerate * 1000.0
        self._silence_ms = 0.0
        self._spoke = False
        self._deadline = self._clock() + self.cfg.window_s

    def _on_listening(self, frame: np.ndarray, it) -> None:
        if self._clock() < self._mute_until:
            return  # говорит сам ассистент («Слушаю») — не часть вопроса
        ms = len(frame) / self.cfg.samplerate * 1000.0
        speech = self._listen_vad.process(frame)
        now = self._clock()

        if speech:
            self._spoke = True
            self._buf.append(frame)
            self._speech_ms += ms
            self._silence_ms = 0.0
        elif self._spoke:
            self._silence_ms += ms

        turn_start = self._deadline - self.cfg.window_s
        close_by_silence = self._spoke and self._silence_ms >= self.cfg.silence_ms
        close_by_max = self._speech_ms >= self.cfg.max_utterance_s * 1000.0
        close_by_hard = (now - turn_start) >= (self.cfg.window_s + self.cfg.max_utterance_s)
        timeout_no_speech = now > self._deadline and not self._spoke

        if close_by_silence or close_by_max or close_by_hard:
            pcm = np.concatenate(self._buf) if self._buf else None
            self.state = State.IDLE
            self._process_utterance(pcm, it)
        elif timeout_no_speech:
            log.info("Тишина — окно вышло. Жду кодовое слово.")
            self.earcons.play("cancel")
            self.state = State.IDLE

    # ------------------------------------------------------------- processing

    def _process_utterance(self, pcm: Optional[np.ndarray], it) -> None:
        if pcm is None or len(pcm) < int(0.2 * self.cfg.samplerate):
            log.info("Ничего не расслышала — жду кодовое слово.")
            self.earcons.play("cancel")
            return
        self.state = State.THINKING
        try:
            text = (self.stt.transcribe(pcm) or "").strip()
        except Exception as e:
            log.error("STT-ошибка: %s", e)
            self.earcons.play("error")
            self.state = State.IDLE
            return
        log.info("🗣 «%s»", text or "(пусто)")
        if not text:
            self.earcons.play("cancel")
            self.state = State.IDLE
            return
        self._handle_question(text, it)

    def _is_wake_only(self, text: str) -> bool:
        """Пустой текст или сам кодовый ключ («эфир, эфир…» — whisper задвоил
        слово, вопроса нет). Дёргать ради этого мозг нельзя: он начнёт
        переспрашивать или повторять за пользователем."""
        n = normalize_text(text)
        if not n:
            return True
        m = find_keyword(text, self.cfg.wake_word, self.cfg.fuzzy)
        return m is not None and not m.trailing.strip()

    def _handle_question(self, question: str, it) -> None:
        """Общий вход для вопроса (из окна или из 'одного дыхания' с кодовым словом)."""
        if self._is_wake_only(question):
            if self._relisten < 2:
                self._relisten += 1
                log.info("Кодовое слово без вопроса — даю ещё окно (%d/2).", self._relisten)
                self._enter_listening()
                return
            log.info("Вопрос так и не прозвучал — снова жду кодовое слово.")
            self.earcons.play("cancel")
            self.state = State.IDLE
            return
        cmd = detect_command(question)
        if cmd == "stop":
            log.info("🛑 Стоп по команде.")
            self.output.stop()
            self.earcons.play("cancel")
            self.state = State.IDLE
            return
        if cmd == "repeat":
            if self._last_pcm is not None and len(self._last_pcm):
                log.info("↻ Повторяю последний ответ.")
                self._play_pcm(self._last_pcm, it)
            else:
                log.info("Пока нечего повторять.")
                self.earcons.play("cancel")
            return
        if cmd == "shorter":
            question = "Сделай предыдущий ответ ещё короче."
        self._answer(question, it)

    # ----------------------------------------------------------------- answer

    def _answer(self, question: str, it) -> None:
        self.state = State.THINKING
        self._cur_parts = []
        splitter = SentenceSplitter()
        spoken: list[str] = []
        interrupted = False
        t_think0 = self._clock()

        try:
            for delta in self.brain.stream(question, list(self.history)):
                for sentence in splitter.feed(delta):
                    interrupted = self._speak(sentence, it)
                    spoken.append(sentence)
                    if interrupted:
                        break
                if interrupted:
                    break
            if not interrupted:
                for sentence in splitter.flush():
                    self._speak(sentence, it)
                    spoken.append(sentence)
        except BrainError as e:
            log.error("Мозг: %s", e)
            self.earcons.play("error")
            self._forced_speak(
                "Мозг сейчас недоступен. Проверьте настройки LLM или запустите с --mock-brain."
            )
            self.state = State.IDLE
            return

        answer = " ".join(spoken).strip()
        if answer:
            self.history.append(("user", question))
            self.history.append(("assistant", answer if not interrupted else answer + " (прерван)"))
            self._answers += 1
        if not interrupted and self._cur_parts:
            self._last_pcm = np.concatenate(self._cur_parts)
        elif interrupted:
            self._last_pcm = None

        dt = self._clock() - self._turn_t0
        log.info(
            "🧠 мозг: %.1f с | ✅ ответ: %d слов, %.2f с от кодового слова%s",
            self._clock() - t_think0,
            len(answer.split()),
            dt,
            " (прерван пользователем)" if interrupted else "",
        )
        if not interrupted and spoken:
            self.earcons.play("done")
        self.wake.reset()
        self.state = State.IDLE

    def _speak(self, sentence: str, it) -> bool:
        """Озвучить одно предложение. True — если пользователь перебил (barge-in)."""
        self.state = State.SPEAKING
        pcm: Optional[np.ndarray] = None
        if self.tts is not None:
            try:
                pcm = self.tts.synthesize(sentence)
            except Exception as e:
                log.warning("TTS-ошибка: %s", e)
                pcm = None
        if pcm is None or len(pcm) == 0:
            self.output.say(sentence)
            return False

        sr = int(getattr(self.tts, "samplerate", 22050) or 22050)
        self._last_sr = sr
        self._cur_parts.append(pcm)
        self.output.play(pcm, sr)

        if self.cfg.barge_in:
            return self._watch_barge_in(it)
        while self.output.is_playing:
            time.sleep(0.02)
        return False

    def _watch_barge_in(self, it) -> bool:
        """Во время воспроизведения слушаем микрофон: устойчивая речь ≥300 мс → стоп."""
        barge_ms = 0.0
        while self.output.is_playing:
            frame = it.try_frame(0.05)
            if frame is None:
                if getattr(it, "exhausted", False):
                    break
                continue
            if self._barge_vad.process(frame):
                barge_ms += len(frame) / self.cfg.samplerate * 1000.0
                if barge_ms >= 300.0:
                    log.info("✋ Перебивание — останавливаюсь.")
                    self.output.stop()
                    return True
            else:
                barge_ms = 0.0
        return False

    def _play_pcm(self, pcm: np.ndarray, it) -> None:
        self.state = State.SPEAKING
        self.output.play(pcm, self._last_sr)
        if self.cfg.barge_in:
            self._watch_barge_in(it)
        else:
            while self.output.is_playing:
                time.sleep(0.02)
        self.state = State.IDLE

    def _forced_speak(self, text: str) -> None:
        """Сказать что-то обязательное (сообщение об ошибке), не прерываясь."""
        pcm = None
        if self.tts is not None:
            try:
                pcm = self.tts.synthesize(text)
            except Exception:
                pcm = None
        if pcm is None or len(pcm) == 0:
            self.output.say(text)
            return
        self.output.play(pcm, int(getattr(self.tts, "samplerate", 22050) or 22050))
        while self.output.is_playing:
            time.sleep(0.02)
