"""Сквозные тесты конвейера: сценарии из aether.selftest + дополнительные проверки."""

from aether.selftest import run_scenarios


def test_all_selftest_scenarios_pass():
    results = run_scenarios(verbose=False)
    failed = [name for name, ok, detail in results if not ok]
    assert not failed, f"Провалились сценарии: {failed}"


def test_scenarios_cover_key_behaviors():
    names = [name for name, _ok, _detail in run_scenarios()]
    joined = " ".join(names).lower()
    assert "в одном дыхании" in joined
    assert "окно" in joined
    assert "таймаут" in joined
    assert "повтори" in joined
    assert "без кодового слова" in joined
