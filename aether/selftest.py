"""Встроенный smoke-тест конвейера: `aether selftest`.

Прогоняет реальный Pipeline на фейках (микрофон-сценарий, MockSTT, MockBrain,
RecordingTTS/Output) — без звука, моделей и сети. Проверяются все ключевые
сценарии: вопрос в одном дыхании, кодовое слово + окно вопроса, таймаут окна,
команда «повтори».
"""

from __future__ import annotations

import logging

from .config import Config
from .earcons import EarconPlayer
from .pipeline import Pipeline, State
from .testing import (
    FakeMic,
    MockBrain,
    MockSTT,
    RecordingOutput,
    RecordingTTS,
    ScriptedWake,
    StrictSTT,
    noise,
    script,
    silence,
)
from .wakeword import SttKeywordSpotter

log = logging.getLogger("aether.selftest")

_TONE_LEN = 220  # RecordingTTS.synthesize всегда возвращает 220 сэмплов


def _run(cfg_overrides: dict, frames, stt, wake=None, brain=None):
    cfg = Config(**cfg_overrides)
    cfg.barge_in = False  # детерминизм: без анализа микрофона во время ответа
    cfg.earcons = True
    brain = brain if brain is not None else MockBrain()
    tts = RecordingTTS()
    out = RecordingOutput()
    if wake is None:
        wake = SttKeywordSpotter(stt, cfg.wake_word, samplerate=cfg.samplerate)
    earcons = EarconPlayer(out, enabled=cfg.earcons)
    pipe = Pipeline(cfg, wake, stt, brain, tts, out, earcons)
    pipe.run(FakeMic(frames))
    return pipe, tts, out, brain


def run_scenarios(verbose: bool = False) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))

    # --- S1: кодовое слово + вопрос в одном дыхании -------------------------
    stt = MockSTT(["эфир сколько кипеть яйцу"])
    frames = script(noise(0.7), silence(0.6))
    pipe, tts, out, brain = _run({}, frames, stt)
    ok = (
        bool(brain.calls)
        and brain.calls[0][0] == "сколько кипеть яйцу"
        and len(tts.calls) >= 1
        and pipe.state == State.IDLE
    )
    record("S1: вопрос в одном дыхании с кодовым словом", ok,
           f"brain={brain.calls and brain.calls[0][0]!r}, tts={len(tts.calls)}")

    # --- S2: кодовое слово отдельно, потом вопрос в окне ---------------------
    stt = MockSTT(["эфир", "сколько кипеть яйцу"])
    frames = script(noise(0.5), silence(0.5), noise(0.8), silence(1.8))
    pipe, tts, out, brain = _run({}, frames, stt)
    ok = (
        bool(brain.calls)
        and brain.calls[0][0] == "сколько кипеть яйцу"
        and len(tts.calls) >= 1
        and pipe.state == State.IDLE
    )
    record("S2: кодовое слово → окно → вопрос", ok,
           f"brain={brain.calls and brain.calls[0][0]!r}, tts={len(tts.calls)}")

    # --- S3: окно истекло без речи — тихая отмена, STT не вызывается ---------
    stt = StrictSTT([])
    wake = ScriptedWake(fire_after=5, trailing="")
    frames = script(silence(0.1), silence(2.0))  # window_s=0.4 → отмена по таймауту
    pipe, tts, out, brain = _run({"window_s": 0.4}, frames, stt, wake=wake)
    ok = (
        pipe.state == State.IDLE
        and not brain.calls
        and len(tts.calls) == 0
    )
    # earcon'ы уходят тонами (RecordingOutput.kind != "console") — убеждаемся,
    # что проигрывались только они, а не ответы
    only_earcons = all(len(pcm) != _TONE_LEN for pcm, _sr in out.plays)
    ok = ok and only_earcons
    record("S3: таймаут окна — отмена, без STT и без ответов", ok,
           f"state={pipe.state}, plays={len(out.plays)}")

    # --- S4: «повтори» — повтор последнего ответа ----------------------------
    stt = MockSTT(["эфир сколько кипеть яйцу", "эфир повтори"])
    frames = script(noise(0.7), silence(0.6), noise(0.7), silence(0.6))
    pipe, tts, out, brain = _run({}, frames, stt)
    replay_plays = [pcm for pcm, _sr in out.plays if len(pcm) == 2 * _TONE_LEN]
    ok = (
        len(brain.calls) == 1  # повтор не дёргает мозг
        and len(replay_plays) == 1  # ровно один повтор (склейка двух предложений)
        and len(tts.calls) == 2  # ответ S4 состоял из двух предложений
        and pipe.state == State.IDLE
    )
    record("S4: команда «повтори» — повтор без обращения к LLM", ok,
           f"brain_calls={len(brain.calls)}, tts={len(tts.calls)}, replay={len(replay_plays)}")

    # --- S5: чужая речь без кодового слова не вызывает реакции ---------------
    # (споттер транскрибирует речь, чтобы проверить ключ, но реакции не будет)
    stt = MockSTT(["сколько кипеть яйцу", "включи музыку"])
    frames = script(noise(0.7), silence(0.6), noise(0.9), silence(0.8))
    pipe, tts, out, brain = _run({}, frames, stt)
    ok = (
        not brain.calls
        and len(tts.calls) == 0
        and len(stt.calls) == 2  # речь проверялась, но ключа не нашли
        and pipe.state == State.IDLE
    )
    record("S5: речь без кодового слова — ноль реакции (мозг и TTS молчат)", ok,
           f"transcribed={len(stt.calls)}, brain_calls={len(brain.calls)}")

    # --- S6: кодовое слово без вопроса — мозг не дёргаем, ждём вопрос --------
    # (реальный сценарий: пользователь Repeat-ом говорит «эфир, эфир…» и молчит;
    #  старый конвейер отправлял «эфир» в LLM — та переспрашивала/повторяла)
    stt = MockSTT(["эфир эфир", "сколько кипеть яйцу"])
    frames = script(noise(0.6), silence(1.4), noise(0.8), silence(1.8))
    pipe, tts, out, brain = _run({}, frames, stt)
    ok = (
        len(brain.calls) == 1  # ровно один настоящий вопрос, «эфир» мозг не видел
        and brain.calls[0][0] == "сколько кипеть яйцу"
        and len(tts.calls) >= 1
        and pipe.state == State.IDLE
    )
    record("S6: кодовое слово без вопроса — не дёргаем мозг, ждём вопрос", ok,
           f"brain={brain.calls and brain.calls[0][0]!r}, tts={len(tts.calls)}")

    if verbose:
        for name, ok, detail in results:
            logging.getLogger("aether.selftest").info("%s %s — %s", "✓" if ok else "✗", name, detail)
    return results


def run_selftest(verbose: bool = False) -> int:
    results = run_scenarios(verbose=verbose)
    print("AetherAI selftest — конвейер на фейках (без микрофона/моделей/сети):")
    failed = 0
    for name, ok, detail in results:
        mark = "✓" if ok else "✗"
        print(f"  {mark} {name}" + (f"  [{detail}]" if verbose and detail else ""))
        if not ok:
            failed += 1
    if failed:
        print(f"ИТОГ: {failed} из {len(results)} сценариев провалено")
        return 1
    print(f"ИТОГ: все {len(results)} сценариев пройдены ✓")
    return 0
