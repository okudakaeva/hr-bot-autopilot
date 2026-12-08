import json
import pytest
import hr_autopilot.dictionary as dict_mod
from hr_autopilot.dialog_service import ScreeningSessionManager, estimate_human_delays


def test_load_slang_dictionary_raises_on_corrupted_json(tmp_path, monkeypatch):
    broken_file = tmp_path / "broken_slang.json"
    broken_file.write_text("{ invalid json !!!", encoding="utf-8")

    dict_mod._read_slang_json.cache_clear()
    monkeypatch.setattr(dict_mod, "SLANG_DICT_PATH", broken_file)
    monkeypatch.setattr(dict_mod, "EXAMPLE_SLANG_DICT_PATH", broken_file)

    with pytest.raises(json.JSONDecodeError):
        dict_mod.load_slang_dictionary()
    dict_mod._read_slang_json.cache_clear()


def test_estimate_human_delays_respects_bounds():
    short_read, short_type = estimate_human_delays(10, 15)
    assert 1.8 <= short_read <= 7.5
    assert 2.5 <= short_type <= 28.0

    long_read, long_type = estimate_human_delays(1000, 1000)
    assert short_read <= long_read <= 7.5
    assert short_type <= long_type <= 28.0


@pytest.mark.asyncio
async def test_session_manager_reset_dialog_memory_clears_question_counters(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    manager = ScreeningSessionManager()

    async def fake_fetch(_profile: dict):
        return []

    monkeypatch.setattr("hr_autopilot.dialog_service.fetch_portfolio_works", fake_fetch)

    r1 = await manager.process_bot_message("Расскажите про ваш стек на Python?", chat_id=909)
    assert r1["total_questions"] == 1
    assert r1["tech_quiz_count"] == 1

    manager.reset_dialog_memory(909)

    r2 = await manager.process_bot_message("Какие у вас ожидания по зарплате?", chat_id=909)
    assert r2["total_questions"] == 1
    assert r2["tech_quiz_count"] == 0
