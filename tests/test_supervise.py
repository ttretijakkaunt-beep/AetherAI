"""Supervisor-цикл перезапуска конвейера (BT-наушники отвалились, сбой потока)."""

from aether.cli import run_supervised


def _scripted(verdicts):
    """run_once, который отдаёт заданную последовательность вердиктов, потом 'stop'."""
    it = iter(verdicts)

    def run_once():
        try:
            return next(it)
        except StopIteration:
            return "stop"

    return run_once


def test_clean_exit_returns_zero_no_restart():
    sleeps = []
    code = run_supervised(_scripted(["stop"]), sleep=sleeps.append, log_info=lambda *a: None)
    assert code == 0
    assert sleeps == []


def test_fatal_returns_two():
    code = run_supervised(_scripted(["fatal"]), sleep=lambda s: None, log_info=lambda *a: None)
    assert code == 2


def test_restart_then_stop_backoff_and_count():
    sleeps = []
    verdicts = ["restart", "restart", "restart", "stop"]
    code = run_supervised(_scripted(verdicts), sleep=sleeps.append, log_info=lambda *a: None)
    assert code == 0
    # экспоненциальный backoff: 1, 2, 4 (после трёх 'restart' до 'stop')
    assert sleeps == [1, 2, 4]


def test_backoff_caps_at_16():
    sleeps = []
    # 8 подряд сбоев → backoff упирается в потолок 16
    verdicts = ["restart"] * 8 + ["stop"]
    run_supervised(_scripted(verdicts), sleep=sleeps.append, log_info=lambda *a: None)
    assert sleeps == [1, 2, 4, 8, 16, 16, 16, 16]


def test_keyboard_interrupt_propagates_and_frees():
    calls = []

    def run_once():
        calls.append(1)
        raise KeyboardInterrupt

    try:
        run_supervised(run_once, sleep=lambda s: None, log_info=lambda *a: None)
        assert False, "KeyboardInterrupt должен пробрасываться"
    except KeyboardInterrupt:
        pass
    assert len(calls) == 1  # не перезапускали после Ctrl+C


def test_summary_logged_after_restarts():
    msgs = []

    def collect(fmt, *args):
        msgs.append(fmt % args if args else fmt)  # как logging: %-подстановка

    run_supervised(
        _scripted(["restart", "restart", "stop"]),
        sleep=lambda s: None,
        log_info=collect,
    )
    joined = " ".join(msgs)
    assert "Итого перезапусков: 2" in joined
    assert "попытка 2" in joined
