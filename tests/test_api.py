import os
import pytest
from fastapi.testclient import TestClient
import hr_autopilot.graph as graph_mod
from hr_autopilot.api import app, session_manager

client = TestClient(app)


@pytest.fixture
def isolated_templates(monkeypatch):
    example_profile = graph_mod.load_profile(graph_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROFILE_PATH", graph_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROMPTS_PATH", graph_mod.EXAMPLE_PROMPTS_PATH)
    monkeypatch.setattr(session_manager, "profile", example_profile)
    monkeypatch.setattr(app.state, "skip_net", True, raising=False)

    async def fake_works(force_refresh: bool = False):
        return []

    monkeypatch.setattr("hr_autopilot.api.session_manager.get_portfolio_works", fake_works)


def test_screen_endpoint_uses_llm_when_available(monkeypatch, isolated_templates):
    expected_llm_reply = "Коммерческий опыт 8+ лет на тайпскрипт и пайтон. Подробнее: https://github.com"

    async def fake_llm(
        bot_message: str,
        facts: list[str],
        system_prompt: str,
        is_retry: bool,
        vacancy_context: str = "",
        guardrail_feedback: str = "",
        dialog_history: list[str] | None = None,
    ) -> str:
        assert "Python" in bot_message or len(facts) > 0
        assert "Senior AI Engineer" in vacancy_context
        return expected_llm_reply

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fake_llm)

    response = client.post(
        "/screen",
        json={
            "bot_message": "Расскажите про ваш стек на Python и TypeScript.",
            "vacancy_context": "Senior AI Engineer",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "tech_stack"
    assert data["reply"] == expected_llm_reply
    assert data["passed_guardrails"] is True


def test_screen_endpoint_validation_error():
    response = client.post("/screen", json={"bot_message": ""})
    assert response.status_code == 422


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM", "").lower() != "true",
    reason="Set RUN_LIVE_LLM=true to run live GigaChat integration test",
)
def test_screen_endpoint_live_gigachat():
    response = client.post(
        "/screen",
        json={
            "bot_message": "Какой у вас коммерческий опыт и основной стек?",
            "vacancy_context": "AI Agent Engineer",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "tech_stack"
    assert data["passed_guardrails"] is True
    assert len(data["reply"]) > 20
    if data["reply"].startswith("Коммерческий опыт 20+ лет. Основной стек:"):
        pytest.skip("GigaChat API returned empty response or hit rate limit; fallback triggered")
