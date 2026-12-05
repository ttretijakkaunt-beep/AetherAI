import pytest

from aether.cli import main


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "listen" in out


def test_selftest_passes():
    assert main(["selftest"]) == 0


def test_wake_words_runs():
    # не должен падать при наличии/отсутствии openwakeword
    assert main(["wake-words"]) == 0


def test_make_termux_output_has_voice_confirmation():
    """На Android PortAudio-выход не пробуем вовсе: тонов нет, но есть
    голосовое подтверждение «Слушаю» (voice_confirmation)."""
    from aether.cli import _make_termux_output
    from aether.config import Config

    _tts, output = _make_termux_output(Config())
    assert output.tone_output is False
    assert output.voice_confirmation is True
