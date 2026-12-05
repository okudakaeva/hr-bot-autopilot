import pytest
import hr_autopilot.graph as graph_mod
from hr_autopilot.graph import build_screening_graph, load_profile
from hr_autopilot.schemas import QuestionIntent


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(graph_mod, "PROFILE_PATH", graph_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROMPTS_PATH", graph_mod.EXAMPLE_PROMPTS_PATH)


def _run(message: str) -> dict:
    graph = build_screening_graph()
    return graph.invoke(
        {
            "bot_message": message,
            "vacancy_context": "AI Engineer",
            "profile": load_profile(),
            "intent": QuestionIntent.UNKNOWN,
            "context_facts": [],
            "draft_reply": "",
            "passed_guardrails": False,
            "revision_count": 0,
        }
    )


def test_salary_intent_and_guardrails():
    res = _run("Какой у Вас желаемый уровень заработной платы?")
    assert res["intent"] == QuestionIntent.SALARY
    assert "300 000" in res["draft_reply"]
    assert res["passed_guardrails"] is True


def test_education_formal_check():
    res = _run("Уточните статус высшего образования. Есть ли диплом?")
    assert res["intent"] == QuestionIntent.FORMAL_CHECK
    assert "подтверждено" in res["draft_reply"]
    assert res["passed_guardrails"] is True


def test_counter_questions_probe_remote_and_overtime():
    res = _run("Остались ли у Вас какие-либо вопросы ко мне?")
    assert res["intent"] == QuestionIntent.CANDIDATE_QUESTIONS
    assert "удалённый формат" in res["draft_reply"]
    assert res["passed_guardrails"] is True


def test_closing_audit_on_evasive_bot_reply():
    res = _run("К сожалению, этой информацией о процессах и переработках я не располагаю.")
    assert res["intent"] == QuestionIntent.CLOSING_AUDIT
    assert len(res["draft_reply"]) > 20
    assert res["passed_guardrails"] is True
