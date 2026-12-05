from aether.cli import _apply_phone_preset, _cfg_from_args, build_parser
from aether.config import Config


def test_preset_sets_tiny_models_and_ru():
    cfg = _apply_phone_preset(Config())
    assert cfg.stt_model == "tiny"
    assert cfg.wake_stt_model == "tiny"
    assert cfg.language == "ru"


def test_cli_phone_flag():
    args = build_parser().parse_args(["listen", "--phone"])
    cfg = _cfg_from_args(args)
    assert cfg.stt_model == "tiny"
    assert cfg.wake_stt_model == "tiny"
    assert cfg.language == "ru"


def test_explicit_flag_beats_preset():
    args = build_parser().parse_args(["listen", "--phone", "--stt-model", "small", "--language", "en"])
    cfg = _cfg_from_args(args)
    assert cfg.stt_model == "small"
    assert cfg.language == "en"


def test_env_beats_preset(monkeypatch):
    monkeypatch.setenv("AETHER_STT_MODEL", "base")
    args = build_parser().parse_args(["listen", "--phone"])
    cfg = _cfg_from_args(args)
    assert cfg.stt_model == "base"
