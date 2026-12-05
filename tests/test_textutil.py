import pytest

from aether.textutil import (
    SentenceSplitter,
    detect_command,
    find_keyword,
    normalize_text,
)


class TestNormalize:
    def test_basic(self):
        assert normalize_text("Эфир, скажи «привет»!") == "эфир скажи привет"

    def test_yo(self):
        assert normalize_text("ПовторЁ") == "повторе"

    def test_empty(self):
        assert normalize_text("   ") == ""
        assert normalize_text("") == ""


class TestFindKeyword:
    def test_exact_single_word(self):
        m = find_keyword("Эфир, сколько кипеть яйцу?", "эфир")
        assert m is not None
        assert m.ratio == 1.0
        assert m.trailing == "сколько кипеть яйцу"

    def test_exact_in_middle(self):
        m = find_keyword("так эфир скажи пожалуйста", "эфир")
        assert m is not None
        assert m.trailing == "скажи пожалуйста"

    def test_no_keyword(self):
        assert find_keyword("сколько кипеть яйцу", "эфир") is None

    def test_fuzzy_hit(self):
        # «эфира» vs «эфир»: SequenceMatcher ratio ≈ 0.89
        m = find_keyword("эфира скажи", "эфир", fuzzy=0.85)
        assert m is not None
        assert m.trailing == "скажи"

    def test_fuzzy_miss_below_threshold(self):
        assert find_keyword("совсем другое слово", "эфир", fuzzy=0.9) is None

    def test_multiword(self):
        m = find_keyword("эй джарвис включи музыку", "эй джарвис")
        assert m is not None
        assert m.trailing == "включи музыку"

    def test_keyword_longer_than_text(self):
        assert find_keyword("эфир", "эй джарвис") is None

    def test_empty_keyword(self):
        assert find_keyword("что-нибудь", "") is None


class TestSentenceSplitter:
    def test_streaming_sentences(self):
        sp = SentenceSplitter()
        assert sp.feed("Привет. Как де") == ["Привет."]
        assert sp.feed("ла? Всё") == ["Как дела?"]
        assert sp.flush() == ["Всё"]

    def test_decimal_not_split(self):
        sp = SentenceSplitter()
        # точка в конце без пробела не отдаётся до flush — «3.5» не разорвать
        assert sp.feed("Закипает за 3.5 минуты.") == []
        assert sp.flush() == ["Закипает за 3.5 минуты."]

    def test_decimal_midstream_safe(self):
        sp = SentenceSplitter()
        assert sp.feed("Около 3.") == []
        assert sp.feed("5 секунд.") == []
        assert sp.feed(" Потом пошёл.") == ["Около 3.5 секунд."]
        assert sp.flush() == ["Потом пошёл."]

    def test_newline_boundary(self):
        sp = SentenceSplitter()
        out = sp.feed("Первая строка\nВторая")
        assert out == ["Первая строка"]
        assert sp.flush() == ["Вторая"]

    def test_ellipsis(self):
        sp = SentenceSplitter()
        assert sp.feed("Ну...") == []          # хвост без пробела — подождём
        assert sp.flush() == ["Ну..."]
        assert sp.feed("Ну... дальше") == ["Ну..."]


class TestCommands:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Повтори", "repeat"),
            ("повтори пожалуйста", "repeat"),
            ("ещё раз", "repeat"),
            ("Короче", "shorter"),
            ("Сток", None),  # «сток» ≠ «стоп»
            ("стоп", "stop"),
            ("хватит", "stop"),
            ("сколько кипеть яйцу", None),
            ("повтори и объясни почему так получилось вообще", None),  # длинная фраза — не команда
        ],
    )
    def test_detect(self, text, expected):
        assert detect_command(text) == expected
