"""Мост к Termux (Android): системный TTS, wake-lock, батарея.

Termux:API даёт телеграм-команды из обычного Python:
- termux-tts-speak   — озвучить текст системным TTS Android (русский офлайн)
- termux-wake-lock   — не дать Android уснуть с активным микрофоном
- termux-battery-status — состояние батареи

Все зависимости — только stdlib; раннер и which внедряются для тестов.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from typing import Callable, Optional

log = logging.getLogger("aether.termux")

Runner = Callable[..., "subprocess.CompletedProcess"]


def is_termux() -> bool:
    """True внутри Termux (Android): $PREFIX указывает на com.termux."""
    import os

    return "com.termux" in os.environ.get("PREFIX", "")


class TermuxBridge:
    TTS_TOOL = "termux-tts-speak"
    LOCK_TOOL = "termux-wake-lock"
    UNLOCK_TOOL = "termux-wake-unlock"
    BATTERY_TOOL = "termux-battery-status"

    def __init__(
        self,
        runner: Optional[Runner] = None,
        which: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self._runner = runner or subprocess.run
        self._which = which or shutil.which

    # --- базовое ---

    def has(self, tool: str) -> bool:
        return self._which(tool) is not None

    def _run(self, cmd: list[str], timeout: float = 30.0) -> Optional[subprocess.CompletedProcess]:
        try:
            return self._runner(cmd, timeout=timeout, capture_output=True)
        except Exception as e:
            log.debug("%s: %s", cmd[0], e)
            return None

    # --- TTS ---

    def tts_available(self) -> bool:
        return self.has(self.TTS_TOOL)

    def speak(self, text: str, timeout: float = 120.0) -> bool:
        """Озвучить текст системным TTS. True — успех; False — нет инструмента/сбой."""
        text = (text or "").strip()
        if not text:
            return True
        if not self.tts_available():
            return False
        res = self._run([self.TTS_TOOL, text], timeout=timeout)
        return res is not None and res.returncode == 0

    # --- wake-lock ---

    def wake_lock(self) -> bool:
        """Удержать wakelock (иначе Android убьёт фоновый микрофон). False — не Termux."""
        if not self.has(self.LOCK_TOOL):
            return False
        self._run([self.LOCK_TOOL], timeout=10.0)
        log.debug("termux-wake-lock: активирован")
        return True

    def wake_unlock(self) -> bool:
        if not self.has(self.UNLOCK_TOOL):
            return False
        self._run([self.UNLOCK_TOOL], timeout=10.0)
        return True

    # --- батарея ---

    def battery(self) -> Optional[dict]:
        """{'percentage': int, 'status': str, ...} или None, если недоступно."""
        if not self.has(self.BATTERY_TOOL):
            return None
        res = self._run([self.BATTERY_TOOL], timeout=10.0)
        if res is None or res.returncode != 0:
            return None
        try:
            return json.loads(res.stdout.decode("utf-8", "replace"))
        except Exception:
            return None
