from types import SimpleNamespace

from aether.audio import TermuxOutput
from aether.termux import TermuxBridge
from aether.tts import TermuxTTS


class FakeRunner:
    def __init__(self, rc: int = 0, stdout: bytes = b""):
        self.calls: list[list[str]] = []
        self.rc = rc
        self.stdout = stdout

    def __call__(self, cmd, timeout=None, capture_output=False, **kw):
        self.calls.append(list(cmd))
        return SimpleNamespace(returncode=self.rc, stdout=self.stdout)


def bridge_with(runner, tools=("termux-tts-speak", "termux-wake-lock",
                               "termux-wake-unlock", "termux-battery-status")):
    return TermuxBridge(runner=runner, which=lambda t: f"/data/data/com.termux/files/usr/bin/{t}" if t in tools else None)


def test_has_and_tts_available():
    b = bridge_with(FakeRunner())
    assert b.tts_available()
    assert not b.has("termux-battery-status-x")


def test_speak_invokes_tool_with_text():
    r = FakeRunner()
    b = bridge_with(r)
    assert b.speak("привет, эфир") is True
    assert r.calls == [["termux-tts-speak", "привет, эфир"]]


def test_speak_empty_text_is_noop():
    r = FakeRunner()
    b = bridge_with(r)
    assert b.speak("   ") is True
    assert r.calls == []


def test_speak_without_tool_fails_gracefully():
    r = FakeRunner()
    b = bridge_with(r, tools=())
    assert b.speak("текст") is False
    assert r.calls == []


def test_speak_tool_failure():
    b = bridge_with(FakeRunner(rc=1))
    assert b.speak("текст") is False


def test_wake_lock_and_unlock():
    r = FakeRunner()
    b = bridge_with(r)
    assert b.wake_lock() is True
    assert b.wake_unlock() is True
    assert r.calls == [["termux-wake-lock"], ["termux-wake-unlock"]]


def test_wake_lock_not_termux():
    r = FakeRunner()
    b = bridge_with(r, tools=())
    assert b.wake_lock() is False
    assert b.wake_unlock() is False
    assert r.calls == []


def test_battery_status_parses_json():
    r = FakeRunner(stdout=b'{"percentage": 42, "status": "CHARGING"}')
    b = bridge_with(r)
    bat = b.battery()
    assert bat == {"percentage": 42, "status": "CHARGING"}


def test_battery_missing():
    b = bridge_with(FakeRunner(), tools=())
    assert b.battery() is None


class FakeSink:
    samplerate = 22050

    def __init__(self):
        self.plays = []
        self.stopped = 0

    @property
    def is_playing(self):
        return False

    def play(self, pcm, samplerate=None):
        self.plays.append((pcm, samplerate))

    def stop(self):
        self.stopped += 1

    def close(self):
        pass


def test_termux_output_say_uses_bridge():
    r = FakeRunner()
    out = TermuxOutput(bridge_with(r))
    out.say("проверка")
    assert r.calls == [["termux-tts-speak", "проверка"]]


def test_termux_output_say_falls_back_to_print(capsys):
    out = TermuxOutput(bridge_with(FakeRunner(), tools=()))
    out.say("текст без tts")
    assert "текст без tts" in capsys.readouterr().out


def test_termux_output_kind_and_delegation():
    sink = FakeSink()
    out_no_sink = TermuxOutput(bridge_with(FakeRunner(), tools=()))
    assert out_no_sink.kind == "console"

    out = TermuxOutput(bridge_with(FakeRunner()), audio=sink)
    assert out.kind == "audio"
    import numpy as np

    out.play(np.zeros(10, dtype=np.int16), 22050)
    assert len(sink.plays) == 1
    out.stop()
    assert sink.stopped == 1
    out.close()


def test_termux_tts_returns_none_pcm():
    assert TermuxTTS().synthesize("что угодно") is None


def test_termux_output_listen_confirmation_is_spoken():
    """На Android тонов нет — earcon «слушаю» должен становиться фразой «Слушаю»."""
    import numpy as np

    r = FakeRunner()
    out = TermuxOutput(bridge_with(r))
    assert out.voice_confirmation is True
    out.play(np.zeros(10, dtype=np.int16), 22050, tag="listen")
    assert r.calls == [["termux-tts-speak", "Слушаю"]]
    # прочие earcon'ы речью не дублируем
    out.play(np.zeros(10, dtype=np.int16), 22050, tag="done")
    assert len(r.calls) == 1


def test_termux_output_dead_audio_falls_back_to_voice():
    import numpy as np

    class DeadSink:
        kind = "audio"
        samplerate = 22050
        is_playing = False
        dead = True

        def __init__(self):
            self.plays = []

        def play(self, pcm, samplerate=None):
            self.plays.append(pcm)

        def stop(self):
            pass

        def close(self):
            pass

    r = FakeRunner()
    sink = DeadSink()
    out = TermuxOutput(bridge_with(r), audio=sink)
    assert out.tone_output is False
    assert out.voice_confirmation is True
    out.play(np.zeros(10, dtype=np.int16), 22050, tag="listen")
    assert r.calls == [["termux-tts-speak", "Слушаю"]]
    assert sink.plays == []


def test_termux_output_live_audio_forwards_tones():
    import numpy as np

    sink = FakeSink()
    out = TermuxOutput(bridge_with(FakeRunner()), audio=sink)
    assert out.voice_confirmation is False
    out.play(np.zeros(4, dtype=np.int16), 22050, tag="listen")
    assert len(sink.plays) == 1
