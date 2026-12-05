"""WhisperCppSTT — фолбэк-STT через subprocess (Termux/Android) и выбор бэкенда."""

import os
import stat

import numpy as np
import pytest

from aether.config import Config
from aether.stt import SttError, WhisperCppSTT, WhisperSTT, make_stt_pair
from aether.stt import _boost_quiet


def test_boost_quiet_raises_level_but_leaves_loud_alone():
    quiet = np.full(3200, 800, dtype=np.int16)          # тихая запись (далеко от рта)
    boosted = _boost_quiet(quiet)
    assert int(np.abs(boosted).max()) == pytest.approx(12000, abs=2)

    loud = np.full(3200, 20000, dtype=np.int16)         # громкая — не трогаем
    assert np.array_equal(_boost_quiet(loud), loud)

    empty = np.zeros(0, dtype=np.int16)
    assert _boost_quiet(empty).size == 0


@pytest.fixture
def stub_cli(tmp_path):
    """Фейковый whisper-cli: печатает заданный текст, аргументы пишет в файл."""
    argv_file = tmp_path / "argv.txt"
    exe = tmp_path / "whisper-cli"
    exe.write_text(
        "#!/bin/sh\n"
        f'echo "$@" > {argv_file}\n'
        'echo "привет   мир"\n'
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    model = tmp_path / "ggml-tiny.bin"
    model.write_bytes(b"\x00" * 16)
    return str(exe), str(model), argv_file


@pytest.fixture
def speech():
    return np.full(3200, 1000, dtype=np.int16)  # 0.2 с


def test_transcribe_parses_stdout(stub_cli, speech):
    exe, model, _ = stub_cli
    stt = WhisperCppSTT(model_path=model, exe=exe, language="ru")
    assert stt.transcribe(speech) == "привет мир"


def test_transcribe_passes_language_and_flags(stub_cli, speech):
    exe, model, argv_file = stub_cli
    WhisperCppSTT(model_path=model, exe=exe, language="ru").transcribe(speech)
    argv = argv_file.read_text()
    assert "-l ru" in argv and "-nt" in argv and "-np" in argv
    assert model in argv and ".wav" in argv  # временный WAV во временном файле


def test_tiny_audio_short_circuit(stub_cli):
    exe, model, argv_file = stub_cli
    stt = WhisperCppSTT(model_path=model, exe=exe)
    assert stt.transcribe(np.zeros(100, dtype=np.int16)) == ""
    assert not argv_file.exists()  # процесс не запускался


def test_missing_exe_raises(tmp_path):
    model = tmp_path / "m.bin"
    model.write_bytes(b"\x00")
    stt = WhisperCppSTT(model_path=str(model), exe=str(tmp_path / "nope"))
    with pytest.raises(SttError, match="whisper-cli не найден"):
        stt.transcribe(np.zeros(3200, dtype=np.int16))


def test_missing_model_raises(stub_cli):
    exe, _, _ = stub_cli
    stt = WhisperCppSTT(model_path="/nonexistent/ggml-tiny.bin", exe=exe)
    with pytest.raises(SttError, match="модель whisper.cpp не найдена"):
        stt.transcribe(np.zeros(3200, dtype=np.int16))


def test_nonzero_exit_raises(stub_cli, speech):
    exe, model, _ = stub_cli
    bad = os.path.join(os.path.dirname(exe), "bad-cli")
    with open(bad, "w") as f:
        f.write("#!/bin/sh\necho 'boom' >&2\nexit 3\n")
    os.chmod(bad, 0o755)
    stt = WhisperCppSTT(model_path=model, exe=bad)
    with pytest.raises(SttError, match="кодом 3"):
        stt.transcribe(speech)


# --- выбор бэкенда в make_stt_pair ---

def _cpp_cfg(**kw):
    cfg = Config()
    cfg.stt_backend = kw.pop("backend", "whisper-cpp")
    cfg.language = "ru"
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_backend_whisper_cpp_explicit(monkeypatch):
    monkeypatch.setattr("aether.stt.faster_whisper_available", lambda: True)
    pair = make_stt_pair(_cpp_cfg(backend="whisper-cpp"))
    assert all(isinstance(s, WhisperCppSTT) for s in pair)
    assert pair[0] is pair[1]  # один экземпляр — экономия RAM


def test_backend_auto_without_faster_whisper(monkeypatch):
    monkeypatch.setattr("aether.stt.faster_whisper_available", lambda: False)
    pair = make_stt_pair(_cpp_cfg(backend="auto"))
    assert all(isinstance(s, WhisperCppSTT) for s in pair)


def test_backend_auto_with_faster_whisper(monkeypatch):
    monkeypatch.setattr("aether.stt.faster_whisper_available", lambda: True)
    pair = make_stt_pair(_cpp_cfg(backend="auto"))
    assert all(isinstance(s, WhisperSTT) for s in pair)


def test_backend_faster_whisper_missing_raises(monkeypatch):
    monkeypatch.setattr("aether.stt.faster_whisper_available", lambda: False)
    with pytest.raises(SttError, match="whisper-cpp"):
        make_stt_pair(_cpp_cfg(backend="faster-whisper"))


def test_unknown_backend_raises():
    with pytest.raises(SttError, match="неизвестный"):
        make_stt_pair(_cpp_cfg(backend="vosk"))


def test_cli_flags(tmp_path):
    from aether.cli import _cfg_from_args, build_parser

    args = build_parser().parse_args(
        ["listen", "--stt-backend", "whisper-cpp",
         "--whisper-cpp-bin", "/x/whisper-cli", "--whisper-cpp-model", "/x/ggml-tiny.bin"]
    )
    cfg = _cfg_from_args(args)
    assert cfg.stt_backend == "whisper-cpp"
    assert cfg.whisper_cpp_bin == "/x/whisper-cli"
    assert cfg.whisper_cpp_model == "/x/ggml-tiny.bin"
