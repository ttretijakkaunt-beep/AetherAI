import pytest

from aether.brain import BrainError, HybridBrain, make_brain
from aether.cli import _cfg_from_args, build_parser
from aether.config import Config


class FakeBrain:
    """Управляемый «мозг»: дельты или BrainError до/после первого токена."""

    name = "fake"

    def __init__(self, deltas=(), error_at=None, error=None):
        self._deltas = list(deltas)
        self._error_at = error_at  # None — без ошибки; int — индекс дельты, на которой падаем
        self._error = error or BrainError("недоступен")
        self.calls = []

    def stream(self, question, history):
        self.calls.append((question, list(history)))
        for i, d in enumerate(self._deltas):
            if self._error_at == i:
                raise self._error
            yield d
        if self._error_at is not None and self._error_at >= len(self._deltas):
            raise self._error


def test_hybrid_prefers_cloud():
    cloud = FakeBrain(deltas=["облако-1", "облако-2"])
    local = FakeBrain(deltas=["локальный"])
    out = list(HybridBrain(cloud, local).stream("вопрос", []))
    assert out == ["облако-1", "облако-2"]
    assert local.calls == []


def test_hybrid_falls_back_before_first_token():
    cloud = FakeBrain(error_at=0)
    local = FakeBrain(deltas=["локальный-ответ"])
    out = list(HybridBrain(cloud, local).stream("вопрос", []))
    assert out == ["локальный-ответ"]
    assert len(cloud.calls) == 1


def test_hybrid_no_fallback_midstream():
    # часть ответа уже отдана — переигрывать поздно, ошибка пробрасывается
    cloud = FakeBrain(deltas=["начало"], error_at=1)
    local = FakeBrain(deltas=["локальный"])
    with pytest.raises(BrainError):
        list(HybridBrain(cloud, local).stream("вопрос", []))
    assert local.calls == []


def test_hybrid_local_error_propagates():
    cloud = FakeBrain(error_at=0)
    local = FakeBrain(error_at=0)
    with pytest.raises(BrainError):
        list(HybridBrain(cloud, local).stream("вопрос", []))


def test_make_brain_mock():
    cfg = Config(mock_brain=True)
    brain = make_brain(cfg, probe=lambda url: None)
    assert brain.name == "mock"


def test_make_brain_auto_without_local_is_cloud(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Config()
    brain = make_brain(cfg, probe=lambda url: None)
    assert isinstance(brain, FakeBrain) is False
    assert brain.name == "llm"
    assert brain.base_url == "http://localhost:11434/v1"


def test_make_brain_auto_with_local_is_hybrid(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Config()
    brain = make_brain(cfg, probe=lambda url: ["Qwen3-0.6B-Instruct-Q4_K_M.gguf"])
    assert isinstance(brain, HybridBrain)
    assert brain.local.model == "Qwen3-0.6B-Instruct-Q4_K_M.gguf"


def test_make_brain_modes():
    cfg = Config(llm_mode="local", llm_local_model="m1")
    brain = make_brain(cfg, probe=lambda url: None)
    assert brain.name == "llm" and brain.model == "m1" and brain.base_url.startswith("http://127.0.0.1")

    cfg = Config(llm_mode="cloud")
    assert make_brain(cfg, probe=lambda url: None).name == "llm"

    cfg = Config(llm_mode="hybrid")
    assert isinstance(make_brain(cfg, probe=lambda url: None), HybridBrain)


def test_local_brain_disables_thinking(monkeypatch):
    """Локальным «размышляющим» моделям (Qwen3) добавляем /no_think — иначе
    внутренний монолог съедает лимит токенов и ответ обрывается."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Config(llm_mode="local", llm_local_model="Qwen3-0.6B.gguf")
    brain = make_brain(cfg, probe=lambda url: None)
    assert brain.user_suffix == "\n/no_think"

    cfg = Config(llm_mode="cloud")
    assert make_brain(cfg, probe=lambda url: None).user_suffix == ""


def test_cli_brain_flags(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    args = build_parser().parse_args(
        ["listen", "--brain", "hybrid", "--llm-local-model", "tiny.gguf", "--llm-local-base-url", "http://127.0.0.1:9999/v1"]
    )
    cfg = _cfg_from_args(args)
    assert cfg.llm_mode == "hybrid"
    assert cfg.llm_local_model == "tiny.gguf"
    assert cfg.llm_local_base_url == "http://127.0.0.1:9999/v1"


def test_config_env(monkeypatch):
    monkeypatch.setenv("AETHER_LLM_MODE", "local")
    monkeypatch.setenv("AETHER_LLM_CLOUD_TIMEOUT", "5")
    from aether.config import apply_env

    cfg = apply_env(Config())
    assert cfg.llm_mode == "local"
    assert cfg.llm_cloud_timeout == 5.0
