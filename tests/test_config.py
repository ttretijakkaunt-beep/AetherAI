import pytest

from aether.config import Config, apply_env, resolve_llm


def test_defaults():
    cfg = Config()
    assert cfg.wake_word == "эфир"
    assert cfg.wake_backend == "auto"
    assert cfg.window_s == 10.0


def test_resolve_llm_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AETHER_LLM_BASE_URL", raising=False)
    cfg = Config()
    base, key, model = resolve_llm(cfg)
    assert base == "http://localhost:11434/v1"
    assert model == "llama3.2:3b"
    assert key == "not-needed"


def test_resolve_llm_openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("AETHER_LLM_BASE_URL", raising=False)
    base, key, model = resolve_llm(Config())
    assert base == "https://api.openai.com/v1"
    assert key == "sk-test"
    assert model == "gpt-4o-mini"


def test_resolve_llm_explicit_wins(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = Config(llm_base_url="http://myhost:9999/v1", llm_model="mymodel", llm_api_key="k")
    base, key, model = resolve_llm(cfg)
    assert (base, key, model) == ("http://myhost:9999/v1", "k", "mymodel")


def test_apply_env(monkeypatch):
    monkeypatch.setenv("AETHER_WAKE_WORD", "джарвис")
    monkeypatch.setenv("AETHER_WINDOW_S", "5")
    monkeypatch.setenv("AETHER_MOCK_BRAIN", "1")
    cfg = apply_env(Config())
    assert cfg.wake_word == "джарвис"
    assert cfg.wake_word_set is True
    assert cfg.window_s == 5.0
    assert cfg.mock_brain is True
