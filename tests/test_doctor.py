import aether.audio
import aether.doctor as doctor
from aether.config import Config


def _fake_sd_no_audio():
    def boom():
        raise RuntimeError("PortAudio library not found")

    return boom


def test_doctor_fails_without_portaudio(monkeypatch, capsys):
    monkeypatch.setattr(aether.audio, "load_sounddevice", _fake_sd_no_audio())
    code = doctor.run_doctor(Config(), http_get=lambda url, t: (True, "HTTP 200"))
    out = capsys.readouterr().out
    assert code == 1
    assert "✗ PortAudio" in out


def test_doctor_llm_unreachable_is_warning(monkeypatch, capsys):
    monkeypatch.setattr(
        aether.audio, "load_sounddevice",
        lambda: SimpleNamespaceSD(),
    )
    code = doctor.run_doctor(
        Config(), http_get=lambda url, t: (False, "Connection refused")
    )
    out = capsys.readouterr().out
    # критичных падений в этой песочнице может не быть (portaudio подменён),
    # но предупреждение про облачный мозг обязано быть
    assert "облачный мозг" in out and "Connection refused" in out
    assert code in (0, 1)


class SimpleNamespaceSD:
    def query_devices(self):
        return [
            {"name": "fake mic", "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 16000},
            {"name": "fake hp", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 44100},
        ]


def test_doctor_on_termux_says_stt_via_whisper_cpp(monkeypatch, capsys, tmp_path):
    # на Android faster-whisper не ставится в принципе: диагностика не должна
    # советовать pip install 'aether-ai[stt]' — только whisper.cpp
    import sys

    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    monkeypatch.setenv("PREFIX", "/data/data/com.termux/files/usr")
    monkeypatch.chdir(tmp_path)  # models/whisper-cpp отсутствует → WARN-ветка
    monkeypatch.setattr(aether.audio, "load_sounddevice", lambda: SimpleNamespaceSD())
    doctor.run_doctor(Config(), http_get=lambda url, t: (True, "HTTP 200"))
    out = capsys.readouterr().out
    assert "на Android не нужен" in out
    assert "pip install 'aether-ai[stt]'" not in out
    assert "build-whisper-cpp.sh" in out
