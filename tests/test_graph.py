import pytest
import hr_autopilot.graph as graph_mod
from hr_autopilot.graph import build_screening_graph, load_profile, _humanize_text
from hr_autopilot.schemas import QuestionIntent

@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(graph_mod, "PROFILE_PATH", graph_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROMPTS_PATH", graph_mod.EXAMPLE_PROMPTS_PATH)


async def _run(message: str) -> dict:
    graph = build_screening_graph()
    return await graph.ainvoke(
        {
            "bot_message": message,
            "vacancy_context": "AI Engineer",
            "profile": load_profile(),
            "portfolio_works": [],
            "intent": QuestionIntent.UNKNOWN,
            "context_facts": [],
            "draft_reply": "",
            "passed_guardrails": False,
            "guardrail_feedback": "",
            "revision_count": 0,
        }
    )


@pytest.mark.asyncio
async def test_salary_intent_and_guardrails():
    res = await _run("Какой у Вас желаемый уровень заработной платы?")
    assert res["intent"] == QuestionIntent.SALARY
    assert "300 000" in res["draft_reply"]
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
async def test_education_formal_check():
    res = await _run("Уточните статус высшего образования. Есть ли диплом?")
    assert res["intent"] == QuestionIntent.FORMAL_CHECK
    assert "подтверждено" in res["draft_reply"]
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
async def test_counter_questions_probe_remote_and_overtime():
    res = await _run("Остались ли у Вас какие-либо вопросы ко мне?")
    assert res["intent"] == QuestionIntent.CANDIDATE_QUESTIONS
    assert "удалённый формат" in res["draft_reply"]
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
async def test_closing_audit_on_evasive_bot_reply():
    res = await _run("К сожалению, этой информацией о процессах и переработках я не располагаю.")
    assert res["intent"] == QuestionIntent.CLOSING_AUDIT
    assert len(res["draft_reply"]) > 20
    assert res["passed_guardrails"] is True


def test_humanize_text_strips_ai_typography_and_non_keyboard_chars():
    dirty_ai_text = (
        "Привет\u00a0— это «чёрный ящик» с **жирным** текстом, "
        "`кодом`, буллитом •, эмодзи 🤖 и невидимым\u200b пробелом…"
    )
    cleaned = _humanize_text(dirty_ai_text)

    assert cleaned == 'Привет - это "чёрный ящик" с жирным текстом, кодом, буллитом , эмодзи и невидимым пробелом...'
    for forbidden in ("«", "»", "—", "–", "•", "🤖", "\u200b", "\u00a0", "**", "`", "…"):
        assert forbidden not in cleaned


@pytest.mark.asyncio
async def test_graph_output_is_always_humanized(monkeypatch):
    async def fake_llm(*args, **kwargs):
        return "Мой стек — «Python» и **FastAPI** 🚀\u200b"

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fake_llm)
    res = await _run("Расскажите про ваш стек на Python")
    assert res["draft_reply"] == 'Мой стек - "Python" и FastAPI'
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
async def test_graph_passes_vacancy_context_to_llm(monkeypatch):
    captured = {}

    async def spy_llm(
        bot_message,
        facts,
        system_prompt,
        is_retry,
        vacancy_context="",
        guardrail_feedback="",
    ):
        captured["vacancy_context"] = vacancy_context
        return "Готова обсудить стек под задачи Agentic Platform."

    monkeypatch.setattr(graph_mod, "_generate_with_llm", spy_llm)
    res = await _run("Расскажите про ваш опыт с агентами")
    assert captured["vacancy_context"] == "AI Engineer"
    assert res["passed_guardrails"] is True


def test_prompts_and_profile_are_cached():
    graph_mod._read_json_cached.cache_clear()
    p1 = graph_mod.load_prompts()
    p2 = graph_mod.load_prompts()
    assert p1 is p2
    assert graph_mod._read_json_cached.cache_info().hits >= 1


def test_llm_client_is_reused_for_same_credentials():
    graph_mod._get_llm_client.cache_clear()
    c1 = graph_mod._get_llm_client("key-1", "https://example.com")
    c2 = graph_mod._get_llm_client("key-1", "https://example.com")
    c3 = graph_mod._get_llm_client("key-2", "https://example.com")
    assert c1 is c2
    assert c1 is not c3

    
@pytest.mark.parametrize(
    ("message", "expected_intent"),
    [
        ("Какие у вас финансовые ожидания по компенсации?", QuestionIntent.SALARY),
        ("Расскажите про ваш образовательный бэкграунд и бакалавриат.", QuestionIntent.FORMAL_CHECK),
        ("Что привлекло в нашей компании и какова мотивация перехода?", QuestionIntent.MOTIVATION),
        ("Есть ли у вас коммерческий опыт с PostgreSQL и Docker?", QuestionIntent.TECH_STACK),
        ("Остались ли у вас вопросы по зарплате и графику работы?", QuestionIntent.CANDIDATE_QUESTIONS),
        ("Эти детали уточните на собеседовании с тимлидом.", QuestionIntent.CLOSING_AUDIT),
        ("Можем уделить пару минут, удобно ли сейчас пообщаться?", QuestionIntent.GREETING),
    ],
)
@pytest.mark.asyncio
async def test_classify_node_handles_synonyms_and_profile_stack(message, expected_intent):
    res = await _run(message)
    assert res["intent"] == expected_intent


@pytest.mark.asyncio
async def test_guardrails_rejects_monosyllabic_reply_and_retries_with_feedback(monkeypatch):
    calls: list[dict] = []

    async def fake_llm(
        bot_message,
        facts,
        system_prompt,
        is_retry,
        vacancy_context="",
        guardrail_feedback="",
    ):
        calls.append({"is_retry": is_retry, "feedback": guardrail_feedback})
        if not is_retry:
            return "Да."
        return "Да, готова пройти первичный скрининг. Рассматриваю только удалённый формат работы."

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fake_llm)
    res = await _run("Удобно ли сейчас ответить на пару вопросов?")

    assert len(calls) == 2
    assert calls[0]["is_retry"] is False
    assert calls[1]["is_retry"] is True
    assert "односложные" in calls[1]["feedback"].lower()
    assert res["passed_guardrails"] is True
    assert res["revision_count"] == 2
