"""Мозг: OpenAI-совместимый LLM (OpenAI API, Ollama, LM Studio, ...).

Стримит дельты текста — конвейер озвучивает предложения по мере генерации.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Iterator, Optional

log = logging.getLogger("aether.brain")

SYSTEM_PROMPT = """Ты — «Эфир», ассистент, который отвечает шёпотом в наушники пользователя.

ПРАВИЛА ОТВЕТА:
1. Ровно 1–3 предложения, живая разговорная речь, как будто говоришь вслух.
2. Никаких списков, markdown, эмодзи и скобок с пояснениями.
3. Числа и единицы — так, как удобно слушать («пятнадцать процентов», «около двух часов»), округление по смыслу.
4. Отвечай на языке вопроса.
5. Вопрос неоднозначен — задай ОДИН уточняющий вопрос, не угадывай.
6. Не знаешь — скажи прямо и коротко. Никогда не выдумывай.
7. Не начинай с «Конечно», «Разумеется» — сразу к сути.
8. Учитывай контекст диалога, но не пересказывай его пользователю.
9. Никогда не повторяй вопрос пользователя и не переспрашивай его слова — сразу давай ответ."""


class BrainError(RuntimeError):
    pass


class LLMBrain:
    name = "llm"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int = 90,
        temperature: float = 0.4,
        system_prompt: str = SYSTEM_PROMPT,
        timeout: float = 60.0,
        user_suffix: str = "",
        chat_template_kwargs: Optional[dict] = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.timeout = timeout
        self.user_suffix = user_suffix
        self.chat_template_kwargs = chat_template_kwargs or None
        self._client = None

    def _ensure(self) -> None:
        if self._client is not None:
            return
        try:
            from openai import OpenAI
        except ImportError as e:
            raise BrainError(
                "openai не установлен: pip install 'aether-ai[llm]'"
            ) from e
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key or "not-needed",
            timeout=self.timeout,
            max_retries=1,
        )

    def stream(self, question: str, history: list[tuple[str, str]]) -> Iterator[str]:
        """history: список (role, text). Возвращает итератор дельт текста."""
        self._ensure()
        messages = [{"role": "system", "content": self.system_prompt}]
        for role, text in history:
            messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": question + self.user_suffix})
        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                extra_body=(
                    {"chat_template_kwargs": self.chat_template_kwargs}
                    if self.chat_template_kwargs else None
                ),
            )
            for chunk in stream:
                try:
                    delta = chunk.choices[0].delta.content
                except (IndexError, AttributeError):
                    delta = None
                if delta:
                    yield delta
        except BrainError:
            raise
        except Exception as e:
            raise BrainError(
                f"{type(e).__name__}: {e}\n"
                f"  Проверьте настройки LLM (--llm-base-url / --llm-model / OPENAI_API_KEY),\n"
                f"  что Ollama запущена (ollama serve) — или проверьте конвейер без LLM: --mock-brain"
            ) from e


class HttpBrain:
    """OpenAI-совместимый chat/completions на stdlib (urllib + SSE-стриминг).

    Фолбэк, когда SDK openai не установлен или не ставится (Termux/Android:
    pydantic-core и httpx-зависимости требуют сборки). Поведение как у LLMBrain.
    """

    name = "llm-http"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int = 90,
        temperature: float = 0.4,
        system_prompt: str = SYSTEM_PROMPT,
        timeout: float = 60.0,
        user_suffix: str = "",
        chat_template_kwargs: Optional[dict] = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.timeout = timeout
        self.user_suffix = user_suffix
        self.chat_template_kwargs = chat_template_kwargs or None

    def stream(self, question: str, history: list[tuple[str, str]]) -> Iterator[str]:
        messages = [{"role": "system", "content": self.system_prompt}]
        for role, text in history:
            messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": question + self.user_suffix})
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.chat_template_kwargs:
            # llama.cpp: выключает «размышления» Qwen3 на уровне шаблона чата —
            # надёжнее, чем текстовый маркер /no_think
            body["chat_template_kwargs"] = self.chat_template_kwargs
        payload = json.dumps(body).encode("utf-8")
        url = self.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key or 'not-needed'}",
                "Accept": "text/event-stream",
            },
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except Exception as e:
            raise self._err(e) from e
        try:
            with resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        return
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue  # comment/keep-alive
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        yield delta
        except BrainError:
            raise
        except Exception as e:
            raise self._err(e) from e

    @staticmethod
    def _err(e: Exception) -> BrainError:
        hint = ""
        code = getattr(e, "code", None)
        if code in (401, 403):
            hint = "\n  Ключ отклонён — проверьте OPENAI_API_KEY / --llm-api-key"
        elif code == 404:
            hint = "\n  404 — проверьте base_url и модель (--llm-base-url / --llm-model)"
        return BrainError(
            f"{type(e).__name__}: {e}{hint}\n"
            f"  Проверьте настройки LLM, что Ollama/llama-server запущены —"
            f" или конвейер без LLM: --mock-brain"
        )


class HybridBrain:
    """Гибрид: облако сначала, локальный мозг при недоступности.

    Фолбэк срабатывает ТОЛЬКО до первого токена (иначе часть ответа уже
    озвучена — переигрывать поздно). Локальная ошибка пробрасывается как есть.
    """

    name = "hybrid"

    def __init__(self, cloud, local) -> None:
        self.cloud = cloud
        self.local = local

    def stream(self, question: str, history: list[tuple[str, str]]) -> Iterator[str]:
        yielded = False
        try:
            for delta in self.cloud.stream(question, history):
                yielded = True
                yield delta
            return
        except BrainError as e:
            if yielded:
                raise
            log.warning("Облачный мозг недоступен (%s) — включаю локальный.", str(e).splitlines()[0])
        yield from self.local.stream(question, history)


def probe_local_models(base_url: str, timeout: float = 2.0) -> Optional[list[str]]:
    """GET {base}/models → список id моделей; None если сервер недоступен."""
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        data = body.get("data", []) if isinstance(body, dict) else []
        return [str(m.get("id", "")) for m in data if isinstance(m, dict) and m.get("id")]
    except Exception:
        return None


def _llm_brain(base_url: str, api_key: str, model: str, *, max_tokens: int,
               temperature: float, timeout: float, user_suffix: str = "",
               chat_template_kwargs: Optional[dict] = None):
    """LLMBrain (SDK openai), а если SDK нет/не ставится — HttpBrain (stdlib)."""
    kwargs = dict(max_tokens=max_tokens, temperature=temperature,
                  timeout=timeout, user_suffix=user_suffix,
                  chat_template_kwargs=chat_template_kwargs)
    try:
        import openai  # noqa: F401

        return LLMBrain(base_url, api_key, model, **kwargs)
    except ImportError:
        log.info("SDK openai недоступен — встроенный HTTP-клиент (stdlib)")
        return HttpBrain(base_url, api_key, model, **kwargs)


def make_brain(cfg, probe=None) -> object:
    """Собрать «мозг» по конфигу.

    Режимы cfg.llm_mode:
      auto   — зондируем локальный сервер: есть → hybrid, нет → cloud;
      cloud  — только облако/Ollama (как раньше);
      local  — только локальный llama-server;
      hybrid — облако + локальный фолбэк без зонда;
      mock   — заготовленные ответы (testing.MockBrain).
    probe — внедрение для тестов: (base_url) -> list[str] | None.
    """
    if cfg.mock_brain or cfg.llm_mode == "mock":
        from .testing import MockBrain

        return MockBrain()

    from .config import resolve_llm

    mode = cfg.llm_mode
    base, key, model = resolve_llm(cfg)
    cloud = _llm_brain(
        base, key, model,
        max_tokens=cfg.max_tokens, temperature=cfg.temperature,
        timeout=cfg.llm_cloud_timeout,
    )

    local = None
    local_models = None
    if mode in ("auto", "hybrid", "local"):
        local_models = (probe or probe_local_models)(cfg.llm_local_base_url)
        local_model = cfg.llm_local_model or (local_models[0] if local_models else "local-model")
        local = _llm_brain(
            cfg.llm_local_base_url, "not-needed", local_model,
            max_tokens=cfg.max_tokens, temperature=cfg.temperature,
            timeout=120.0,  # локальная генерация медленная — терпение большое
            # «размышляющие» модели (Qwen3 и т.п.) на телефоне жгут лимит токенов
            # на внутренний монолог — просим отвечать сразу (два способа сразу:
            # текстовый маркер + параметр шаблона чата llama.cpp)
            user_suffix="\n/no_think",
            chat_template_kwargs={"enable_thinking": False},
        )

    if mode == "local":
        log.info("Мозг: локальный (%s @ %s)", local_model, cfg.llm_local_base_url)
        return local
    if mode == "cloud":
        log.info("Мозг: облако (%s @ %s)", model, base)
        return cloud
    if mode == "hybrid":
        log.info("Мозг: гибрид — облако (%s @ %s) → локальный (%s @ %s)",
                 model, base, local_model, cfg.llm_local_base_url)
        return HybridBrain(cloud, local)

    # auto
    if local_models:
        log.info("Локальный мозг обнаружен (%s @ %s) — гибрид: облако сначала, локальный при сбое",
                 local_model, cfg.llm_local_base_url)
        return HybridBrain(cloud, local)
    log.info("Локальный мозг не обнаружен (%s) — только облако. "
             "Для офлайн-режима: scripts/run-local-brain.sh", cfg.llm_local_base_url)
    return cloud
