"""Текстовая утилитка: нормализация, поиск кодового слова, предложения, команды."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Нижний регистр, «ё» → «е», пунктуация → пробелы, сжатие пробелов."""
    text = (text or "").lower().replace("ё", "е")
    text = _PUNCT_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


@dataclass(frozen=True)
class KeywordMatch:
    ratio: float        # 1.0 — точное совпадение
    end_word: int       # исключительный индекс конца слова-ключа в нормализованном тексте
    trailing: str       # нормализованный текст после ключевого слова (вопрос "в одном дыхании")


def find_keyword(text: str, keyword: str, fuzzy: float = 0.78) -> KeywordMatch | None:
    """Ищет кодовое слово в расшифровке.

    Сначала точное совпадение по словам, затем нестрогое (SequenceMatcher)
    на окне той же длины. Возвращает лучший матч с долей >= fuzzy.
    """
    words = normalize_text(text).split()
    kwords = normalize_text(keyword).split()
    if not words or not kwords:
        return None
    n = len(kwords)
    if len(words) < n:
        return None
    kjoined = " ".join(kwords)
    best: KeywordMatch | None = None
    for i in range(0, len(words) - n + 1):
        joined = " ".join(words[i : i + n])
        if joined == kjoined:
            ratio = 1.0
        else:
            ratio = SequenceMatcher(None, joined, kjoined).ratio()
        if ratio >= fuzzy and (best is None or ratio > best.ratio):
            best = KeywordMatch(ratio=ratio, end_word=i + n, trailing=" ".join(words[i + n :]))
    return best


# --- потоковое разбиение на предложения (для озвучки по мере генерации LLM) ---

# Терминатор отдаёт предложение только если за ним следует пробел/перенос:
# это не даёт разорвать числа вида «3.» + «5» на дельтах стрима. Хвост без
# терминала отдаёт flush() в конце генерации.
_SENT_RE = re.compile(r"[.!?…]+[»)\"]*(?=\s)")


class SentenceSplitter:
    """Накапливает дельты LLM и отдаёт законченные предложения."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            # перенос строки тоже считается границей
            nl = self._buf.find("\n")
            m = _SENT_RE.search(self._buf)
            if nl != -1 and (m is None or nl <= m.start()):
                sent = self._buf[:nl].strip()
                self._buf = self._buf[nl + 1 :]
                if sent:
                    out.append(sent)
                continue
            if m is None:
                break
            sent = self._buf[: m.end()].strip()
            self._buf = self._buf[m.end() :]
            if sent:
                out.append(sent)
        return out

    def flush(self) -> list[str]:
        rest = self._buf.strip()
        self._buf = ""
        return [rest] if rest else []


# --- голосовые команды управления ответом ---

COMMANDS: dict[str, tuple[str, ...]] = {
    "repeat": ("повтори", "повтори ещё", "повтори еще", "ещё раз", "еще раз", "repeat", "encore"),
    "shorter": ("короче", "покороче", "совсем короче", "shorter"),
    "stop": ("стоп", "stop", "отмена", "хватит", "молчи"),
}


def detect_command(text: str) -> str | None:
    """Распознаёт «повтори» / «короче» / «стоп». Только когда фраза — сама команда."""
    n = normalize_text(text)
    if not n:
        return None
    words = n.split()
    if len(words) > 4:
        return None
    for cmd, phrases in COMMANDS.items():
        for phrase in phrases:
            pw = phrase.split()
            if len(words) >= len(pw) and words[: len(pw)] == pw and len(words) <= len(pw) + 1:
                return cmd
    return None
