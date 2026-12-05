"""HttpBrain — OpenAI-совместимый стриминг на stdlib (фолбэк без openai SDK, Termux)."""

import json
import http.server
import sys
import threading

import pytest

from aether.brain import BrainError, HttpBrain, _llm_brain, make_brain
from aether.config import Config


def _server(handler_cls):
    srv = http.server.HTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def _make_handler(tokens=("Привет", ", мир!"), fail_code=None):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
            type(self).last_body = body
            type(self).last_auth = self.headers.get("Authorization")
            if fail_code:
                self.send_response(fail_code)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in tokens:
                chunk = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass

    return Handler


def test_http_brain_streams_deltas():
    srv, url = _server(_make_handler())
    try:
        brain = HttpBrain(url, "test-key", "m1", system_prompt="SYS")
        out = list(brain.stream("вопрос", [("user", "раньше")]))
        assert out == ["Привет", ", мир!"]
        body = srv.RequestHandlerClass.last_body
        assert body["model"] == "m1" and body["stream"] is True
        assert body["messages"][0] == {"role": "system", "content": "SYS"}
        assert body["messages"][-1] == {"role": "user", "content": "вопрос"}
        assert srv.RequestHandlerClass.last_auth == "Bearer test-key"
    finally:
        srv.shutdown()


def test_http_brain_user_suffix():
    srv, url = _server(_make_handler())
    try:
        brain = HttpBrain(url, "test-key", "m1", system_prompt="SYS",
                          user_suffix="\n/no_think")
        assert list(brain.stream("вопрос", [])) == ["Привет", ", мир!"]
        body = srv.RequestHandlerClass.last_body
        assert body["messages"][-1] == {"role": "user", "content": "вопрос\n/no_think"}
    finally:
        srv.shutdown()


def test_http_brain_chat_template_kwargs():
    srv, url = _server(_make_handler())
    try:
        brain = HttpBrain(url, "k", "m1", chat_template_kwargs={"enable_thinking": False})
        assert list(brain.stream("в", [])) == ["Привет", ", мир!"]
        assert srv.RequestHandlerClass.last_body["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        srv.shutdown()
    srv, url = _server(_make_handler())
    try:
        brain = HttpBrain(url, "k", "m1")
        assert list(brain.stream("в", [])) == ["Привет", ", мир!"]
        assert "chat_template_kwargs" not in srv.RequestHandlerClass.last_body
    finally:
        srv.shutdown()


def test_http_brain_unreachable():
    brain = HttpBrain("http://127.0.0.1:1/v1", "k", "m", timeout=1.0)
    with pytest.raises(BrainError):
        list(brain.stream("вопрос", []))


def test_http_brain_auth_error_hint():
    srv, url = _server(_make_handler(fail_code=401))
    try:
        brain = HttpBrain(url, "bad", "m", timeout=2.0)
        with pytest.raises(BrainError, match="Ключ отклонён"):
            list(brain.stream("вопрос", []))
    finally:
        srv.shutdown()


def test_llm_brain_factory_prefers_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)  # имитируем отсутствие SDK
    brain = _llm_brain("http://x/v1", "k", "m", max_tokens=10, temperature=0.1, timeout=5.0)
    assert isinstance(brain, HttpBrain)


def test_make_brain_uses_http_when_no_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Config()
    brain = make_brain(cfg, probe=lambda url: None)
    assert isinstance(brain, HttpBrain)
    assert brain.name == "llm-http"


def test_hybrid_local_is_http_when_no_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from aether.brain import HybridBrain

    cfg = Config(llm_mode="hybrid")
    brain = make_brain(cfg, probe=lambda url: ["local.gguf"])
    assert isinstance(brain, HybridBrain)
    assert isinstance(brain.cloud, HttpBrain)
    assert isinstance(brain.local, HttpBrain)
    assert brain.local.model == "local.gguf"
