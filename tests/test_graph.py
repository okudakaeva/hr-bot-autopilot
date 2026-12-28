import uuid
import pytest
import asyncio
import hr_autopilot.graph as graph_mod
from hr_autopilot.graph import (
    build_screening_graph,
    load_profile,
    _humanize_text,
    _build_diagnostic_audit,
    _count_questions_in_hr_message,
    retrieve_node,
    draft_node,
)
from hr_autopilot.schemas import QuestionIntent
import hr_autopilot.dictionary as dict_mod

@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    monkeypatch.setattr(graph_mod, "PROFILE_PATH", dict_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROMPTS_PATH", dict_mod.EXAMPLE_PROMPTS_PATH)
    monkeypatch.setattr(dict_mod, "PROFILE_PATH", dict_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(dict_mod, "PROMPTS_PATH", dict_mod.EXAMPLE_PROMPTS_PATH)
    monkeypatch.setattr(dict_mod, "SLANG_DICT_PATH", dict_mod.EXAMPLE_SLANG_DICT_PATH)
    graph_mod.clear_graph_caches()
    dict_mod.clear_dictionary_caches()


async def _run(message: str, graph=None, thread_id: str | None = None) -> dict:
    active_graph = graph or build_screening_graph()
    tid = thread_id or f"test-{uuid.uuid4()}"
    return await active_graph.ainvoke(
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
            "audit_reply": ""
        },
        config={"configurable": {"thread_id": tid}},
    )


@pytest.mark.asyncio
async def test_salary_intent_and_guardrails():
    res = await _run("Какой у Вас желаемый уровень заработной платы?")
    assert res["intent"] == QuestionIntent.SALARY
    assert "100 000" in res["draft_reply"]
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
async def test_closing_audit_triggers_on_second_evasion():
    graph = build_screening_graph()
    tid = "evasion-thread"

    r1 = await _run("К сожалению, этой информацией о процессах и переработках я не располагаю.", graph=graph, thread_id=tid)
    assert r1["evasion_count"] == 1
    assert r1["intent"] == QuestionIntent.CANDIDATE_QUESTIONS
    assert r1["session_closed"] is False

    r2 = await _run("Точные условия по удалёнке уточните на собеседовании.", graph=graph, thread_id=tid)
    assert r2["evasion_count"] == 2
    assert r2["intent"] == QuestionIntent.CLOSING_AUDIT
    assert r2["session_closed"] is True
    assert len(r2["draft_reply"]) > 20
    assert "Сводка первичного скрининга:" in r2["audit_reply"]
    assert r2["passed_guardrails"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_evasion", "second_evasion"),
    [
        (
            "На этом шаге у меня нет деталей по практическому графику команд.",
            "Такие детали организации работы лучше уточнить у рекрутера на следующем этапе.",
        ),
        (
            "В публикации не описан процесс ранжирования задач и приоритетов.",
            "Информации о гибридном формате работы в описании нет.",
        ),
    ],
)
async def test_evasion_pattern_catches_gigarecruiter_phrasing(
    first_evasion: str,
    second_evasion: str,
):
    graph = build_screening_graph()
    tid = f"evasion-giga-{uuid.uuid4()}"

    r1 = await _run(first_evasion, graph=graph, thread_id=tid)
    assert r1["evasion_count"] == 1
    assert r1["intent"] == QuestionIntent.CANDIDATE_QUESTIONS
    assert r1["session_closed"] is False

    r2 = await _run(second_evasion, graph=graph, thread_id=tid)
    assert r2["evasion_count"] == 2
    assert r2["intent"] == QuestionIntent.CLOSING_AUDIT
    assert r2["session_closed"] is True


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
    monkeypatch.setenv("HUMANIZE_SLANG_RARE_PROB", "1.0")

    async def fake_llm(*args, **kwargs):
        return "Мой стек — «Python» и **FastAPI** 🚀\u200b"

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fake_llm)
    res = await _run("Расскажите про ваш стек на Python")
    assert res["draft_reply"] == 'Мой стек - "пайтон" и фастапи'
    assert res["passed_guardrails"] is True


def test_humanize_text_transliterates_it_terms_without_breaking_urls(monkeypatch):
    monkeypatch.setenv("HUMANIZE_SLANG_RARE_PROB", "1.0")
    raw = (
        "Пишу на TypeScript и Python (FastAPI, PostgreSQL, Docker), делаю REST API и Database. "
        "Макеты смотрю в Figma, задачи веду в Jira, код лежит на GitHub: https://github.com"
    )
    cleaned = _humanize_text(raw)

    assert "тайпскрипте" in cleaned
    assert "пайтон" in cleaned
    assert "фастапи" in cleaned
    assert "постгрес" in cleaned
    assert "докер" in cleaned
    assert "рест" in cleaned
    assert "бд" in cleaned
    assert "фигме" in cleaned
    assert "джире" in cleaned
    assert "гитхабе" in cleaned
    assert "https://github.com" in cleaned


@pytest.mark.asyncio
async def test_graph_passes_vacancy_context_and_history_to_llm(monkeypatch):
    captured = {}

    async def spy_llm(
        bot_message,
        facts,
        system_prompt,
        is_retry,
        vacancy_context="",
        guardrail_feedback="",
        dialog_history=None,
    ):
        captured["vacancy_context"] = vacancy_context
        captured["dialog_history"] = list(dialog_history or [])
        if not dialog_history:
            return "Здравствуйте! Да, удобно пообщаться по вакансии."
        return "Готова обсудить стек под задачи Agentic Platform."

    monkeypatch.setattr(graph_mod, "_generate_with_llm", spy_llm)
    graph = build_screening_graph()
    tid = "history-thread"

    await _run("Здравствуйте! Удобно ли пообщаться?", graph=graph, thread_id=tid)
    assert captured["dialog_history"] == []

    res = await _run("Расскажите про ваш опыт с агентами", graph=graph, thread_id=tid)
    assert captured["vacancy_context"] == "AI Engineer"
    assert len(captured["dialog_history"]) == 2
    assert captured["dialog_history"][0].startswith("HR:")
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
        ("Как вы относитесь к работе в структуре крупного бизнеса с нефинансовыми задачами?", QuestionIntent.MOTIVATION),
        ("Есть ли у вас коммерческий опыт с PostgreSQL и Docker?", QuestionIntent.TECH_STACK),
        ("Работали ли вы руками с актуальными моделями — GPT-family, LLaMA/Mistral, Kandinsky?", QuestionIntent.TECH_STACK),
        ("Насколько уверенно Вы работаете с PyTorch, Numpy, Sklearn и Pandas?", QuestionIntent.TECH_STACK),
        ("Приходилось ли Вам оптимизировать модели для продакшена с помощью ONNX или TensorRT?", QuestionIntent.TECH_STACK),
        ("Расскажите, пожалуйста, о Вашей экспертизе в проектировании баз данных: какие подходы Вы выбираете?", QuestionIntent.TECH_STACK),
        ("Расскажите немного о себе и своих увлечениях вне работы.", QuestionIntent.UNKNOWN),
        ("Остались ли у вас вопросы по зарплате и графику работы?", QuestionIntent.CANDIDATE_QUESTIONS),
        ("Можем уделить пару минут, удобно ли сейчас пообщаться?", QuestionIntent.GREETING),
    ],
)
@pytest.mark.asyncio
async def test_classify_node_handles_synonyms_and_profile_stack(message, expected_intent):
    res = await _run(message)
    assert res["intent"] == expected_intent


@pytest.mark.asyncio
async def test_ignore_intent_returns_empty_reply_for_service_notices():
    res = await _run("Спасибо, что поделились контактом! Пока можно ничего не писать 🙂")
    assert res["intent"] == QuestionIntent.IGNORE
    assert res["draft_reply"] == ""
    assert res["passed_guardrails"] is True

    closed = await _run("Спасибо за обратную связь! Оценка учтена.")
    assert closed["intent"] == QuestionIntent.IGNORE
    assert closed["draft_reply"] == ""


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
        dialog_history=None,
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
    
def test_custom_slang_dictionary_supports_non_it_professions(tmp_path, monkeypatch):
    import json
    import hr_autopilot.dictionary as dict_mod

    custom_dict = tmp_path / "slang_dictionary.json"
    custom_dict.write_text(
        json.dumps(
            {
                "always": {"Figma": "фигма", "Design System": "дизайн-система"},
                "rare": {"Illustrator": "иллюстратор"},
                "inflections": {
                    "фигма": ["фигма", "фигмы", "фигму", "фигмой", "фигме"],
                    "дизайн-система": [
                        "дизайн-система",
                        "дизайн-системы",
                        "дизайн-систему",
                        "дизайн-системой",
                        "дизайн-системе",
                    ],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    dict_mod._read_slang_json.cache_clear()
    monkeypatch.setattr(dict_mod, "SLANG_DICT_PATH", custom_dict)

    cleaned = _humanize_text("Собираю макеты в Figma и развиваю Design System.")
    assert "в фигме" in cleaned
    assert "дизайн-систему" in cleaned


@pytest.mark.asyncio
async def test_tech_quiz_overload_triggers_stuffiness_detector_and_diagnostic_audit():
    graph = build_screening_graph()
    tid = "stuffiness-thread"

    r1 = await _run("Подходит ли вам уровень зарплаты 200 000 рублей?", graph=graph, thread_id=tid)
    assert r1["intent"] == QuestionIntent.SALARY

    tech_questions = [
        "С какими задачами на Python вы работали чаще всего?",
        "Приходилось ли вам работать с базой данных SQL?",
        "Использовали ли вы Docker в своей работе?",
        "Был ли у вас опыт интеграции языковых моделей и LLM через API?",
        "Расскажите про ваш опыт проектирования архитектуру микросервисов?",
        "Как вы настраивали CI/CD пайплайны в продакшне?",
        "Какие фреймворки тестирования вы использовали в проектах?",
        "Как вы оптимизировали производительность баз данных и API?",
    ]
    for q in tech_questions:
        await _run(q, graph=graph, thread_id=tid)

    first_cq = await _run("Остались ли у Вас какие-либо вопросы ко мне?", graph=graph, thread_id=tid)
    assert first_cq["intent"] == QuestionIntent.CANDIDATE_QUESTIONS
    assert first_cq["session_closed"] is False

    final_res = await _run("Остались ли у Вас другие вопросы?", graph=graph, thread_id=tid)
    assert final_res["intent"] == QuestionIntent.TECH_QUIZ_OVERLOAD
    assert final_res["session_closed"] is True
    assert final_res["passed_guardrails"] is True
    assert "Вопросов больше нет" in final_res["draft_reply"]
    assert "Сводка первичного скрининга:" in final_res["audit_reply"]
    assert "Всего вопросов от HR-бота: 9." in final_res["audit_reply"]
    assert "ДУШНИЛА ДЕТЕКТЕД" in final_res["audit_reply"]
    assert "односторонняя асимметрия" in final_res["audit_reply"].lower()
    assert "Вопросов больше нет" not in final_res["audit_reply"]


@pytest.mark.asyncio
async def test_universal_domain_keywords_support_non_it_profile():
    designer_profile = {
        "name": "Анна Дизайнер",
        "experience_years": 6,
        "work_format": "Удалёнка",
        "salary_expectation_net": "220 000 руб.",
        "core_stack": ["Figma", "Design Tokens", "Prototyping"],
        "domain_keywords": ["ui-kit", "исследован", "типографик", "макет"],
        "key_achievements": ["Собрала дизайн-систему с нуля"],
    }
    graph = build_screening_graph()
    res = await graph.ainvoke(
        {
            "bot_message": "Расскажите, как вы развивали ui-kit и проводили исследования?",
            "vacancy_context": "Product Designer",
            "profile": designer_profile,
            "portfolio_works": [],
            "intent": QuestionIntent.UNKNOWN,
            "context_facts": [],
            "draft_reply": "",
            "passed_guardrails": False,
            "guardrail_feedback": "",
            "revision_count": 0,
            "audit_reply": ""
        },
        config={"configurable": {"thread_id": "designer-thread"}},
    )
    assert res["intent"] == QuestionIntent.UNKNOWN
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_msg",
    [
        "Похоже, случилась небольшая техническая неполадка 🙏 Пожалуйста, попробуйте написать мне немного позже. Спасибо!",
        "Вижу, что вы откликались на несколько вакансий. По какой из них вы хотели бы продолжить диалог?",
        "Пожалуйста, оцените мою работу!",
    ],
)
async def test_service_and_rating_messages_are_ignored_without_incrementing_questions(service_msg: str):
    graph = build_screening_graph()
    res = await _run(service_msg, graph=graph, thread_id=f"ignore-{hash(service_msg)}")
    assert res["intent"] == QuestionIntent.IGNORE
    assert res["draft_reply"] == ""
    assert res.get("hr_messages", []) == []


@pytest.mark.asyncio
async def test_closed_session_ignores_tail_messages_until_new_vacancy():
    graph = build_screening_graph()
    tid = "closed-session-thread"

    await _run("Этой информацией я не располагаю.", graph=graph, thread_id=tid)
    closing = await _run("Уточните на собеседовании.", graph=graph, thread_id=tid)
    assert closing["session_closed"] is True
    assert "Сводка первичного скрининга:" in closing["audit_reply"]

    tail = await _run("Любое сообщение после закрытия?", graph=graph, thread_id=tid)
    assert tail["intent"] == QuestionIntent.IGNORE
    assert tail["draft_reply"] == ""
    assert tail["audit_reply"] == ""
    assert tail["session_closed"] is True

    reopened = await _run(
        "Давайте продолжим общение по вакансии Python AI Engineer. Расскажите про стек?",
        graph=graph,
        thread_id=tid,
    )
    assert reopened["session_closed"] is False
    assert reopened["intent"] != QuestionIntent.IGNORE
    assert len(reopened.get("hr_messages", [])) == 1


def test_dump_profile_extract_log_writes_markdown_file(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_mod, "LOGS_DIR", tmp_path)
    log_path = graph_mod.dump_profile_extract_log(
        profile={"core_stack": ["Python", "TypeScript"]},
        extract_prompt="SYS_PROMPT",
        user_payload="USER_PAYLOAD",
        vacancy_context="AI Engineer",
    )
    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert "SYS_PROMPT" in content
    assert "USER_PAYLOAD" in content
    assert '"Python"' in content

    
def test_dump_profile_final_log_writes_markdown_file(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_mod, "LOGS_DIR", tmp_path)
    log_path = graph_mod.dump_profile_final_log(
        raw_response='["Факт 1", "Факт 2"]',
        extracted_facts=["Факт 1", "Факт 2"],
        vacancy_context="AI Engineer",
    )
    assert log_path.exists()
    assert log_path.name.startswith("profile_final_")
    content = log_path.read_text(encoding="utf-8")
    assert "AI Engineer" in content
    assert '"Факт 1"' in content

    
def test_dump_draft_prompt_log_writes_markdown_file(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_mod, "LOGS_DIR", tmp_path)
    log_path = graph_mod.dump_draft_prompt_log(
        system_prompt="DRAFT_SYS",
        user_prompt="DRAFT_USER",
        is_retry=True,
    )
    assert log_path.exists()
    assert log_path.name.startswith("draft_prompt_")
    content = log_path.read_text(encoding="utf-8")
    assert "DRAFT_SYS" in content
    assert "DRAFT_USER" in content
    assert "`True`" in content

    
@pytest.mark.asyncio
async def test_open_turn_strips_early_farewell_and_audit_uses_only_matched_terms(monkeypatch):
    graph = build_screening_graph()
    tid = "matched-terms-thread"

    async def fake_llm(*args, **kwargs):
        return "Расскажите про удалёнку и переработки? Вопросов больше нет, всего доброго."

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fake_llm)
    ask = await _run("Остались ли у Вас какие-либо вопросы ко мне?", graph=graph, thread_id=tid)
    assert ask["intent"] == QuestionIntent.CANDIDATE_QUESTIONS
    assert ask["session_closed"] is False
    assert "вопросов больше нет" not in ask["draft_reply"].lower()
    assert "всего доброго" not in ask["draft_reply"].lower()

    await _run("Расскажите про ваш опыт с Python?", graph=graph, thread_id=tid)
    await _run(
        "К сожалению, этой информацией о процессах и переработках я не располагаю.",
        graph=graph,
        thread_id=tid,
    )
    closing = await _run(
        "Точные детали уточните на собеседовании.",
        graph=graph,
        thread_id=tid,
    )
    assert closing["intent"] == QuestionIntent.CLOSING_AUDIT
    assert closing["session_closed"] is True

    audit_lower = closing["audit_reply"].lower()
    assert "Всего вопросов от HR-бота: 1." in closing["audit_reply"]
    assert "docker" not in audit_lower and "докер" not in audit_lower


def test_humanize_text_strips_internal_identifiers():
    raw = "Переходим в режим TECH_QUIZ_OVERLOAD и формируем CLOSING_AUDIT для API и SQL."
    cleaned = _humanize_text(raw)
    assert "TECH_QUIZ_OVERLOAD" not in cleaned
    assert "CLOSING_AUDIT" not in cleaned
    assert "апи" in cleaned
    assert "SQL" in cleaned


@pytest.mark.asyncio
async def test_guardrails_rejects_duplicate_reply_and_retries(monkeypatch):
    monkeypatch.setenv("HUMANIZE_SLANG_RARE_PROB", "0.0")
    calls: list[dict] = []

    async def fake_llm(
        bot_message,
        facts,
        system_prompt,
        is_retry,
        vacancy_context="",
        guardrail_feedback="",
        dialog_history=None,
    ):
        calls.append({"is_retry": is_retry, "feedback": guardrail_feedback})
        if len(calls) == 1:
            return "Использую модульную архитектуру и контракты Pydantic v2."
        if len(calls) == 2:
            return "Использую модульную архитектуру и контракты Pydantic v2."
        return "В проектах применяю детерминированные графы LangGraph и строгую валидацию схем."

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fake_llm)
    graph = build_screening_graph()
    tid = "duplicate-reply-thread"

    r1 = await _run("Расскажите про ваш стек на Python?", graph=graph, thread_id=tid)
    assert r1["passed_guardrails"] is True

    r2 = await _run("А как вы строите архитектуру сервисов?", graph=graph, thread_id=tid)
    assert len(calls) == 3
    assert calls[-1]["is_retry"] is True
    assert "повторяет" in calls[-1]["feedback"].lower()
    assert r2["passed_guardrails"] is True


def test_diagnostic_audit_pluralizes_questions():
    audit_1 = _build_diagnostic_audit(total_questions=1, evasion_count=1, stuffiness_detected=False)
    assert "1 вопрос " in audit_1
    assert "1 вопросов" not in audit_1

    audit_2 = _build_diagnostic_audit(total_questions=2, evasion_count=0, stuffiness_detected=False)
    assert "2 вопроса " in audit_2

    audit_8 = _build_diagnostic_audit(total_questions=8, evasion_count=0, stuffiness_detected=True)
    assert "8 вопросов " in audit_8

@pytest.mark.asyncio
async def test_classify_subtracts_courtesy_question_instead_of_zeroing():
    msg = "Какие метрики качества вы применяли в проектах? Готовы продолжить?"
    graph = build_screening_graph()
    res = await _run(msg, graph=graph, thread_id="courtesy-subtract-thread")
    assert res["intent"] == QuestionIntent.TECH_STACK
    assert _count_questions_in_hr_message(msg) == 1


@pytest.mark.asyncio
async def test_classify_counts_declarative_requirement_with_courtesy_tail_as_one_question():
    msg = "Спасибо. В этой роли также потребуется опыт кластерного и факторного анализа для сегментации клиентов. Готовы продолжить?"
    graph = build_screening_graph()
    res = await _run(msg, graph=graph, thread_id="declarative-courtesy-thread")
    assert res["intent"] == QuestionIntent.CONTINUE_PING
    assert _count_questions_in_hr_message(msg) == 0


@pytest.mark.asyncio
async def test_compress_portfolio_facts_isolates_concurrent_different_vacancies(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    async def fake_completion(system_prompt: str, user_prompt: str, temperature: float) -> str:
        await asyncio.sleep(0.01)
        if "Шаг 1" in system_prompt:
            return user_prompt
        if "Frontend" in user_prompt:
            return '["Факт Frontend"]'
        return '["Факт Backend"]'

    monkeypatch.setattr(graph_mod, "_chat_completion", fake_completion)
    monkeypatch.setattr(graph_mod, "load_resumes", lambda: [])

    profile = load_profile()
    r_fe, r_be = await asyncio.gather(
        graph_mod.compress_portfolio_facts(profile, [], vacancy_context="Frontend Developer"),
        graph_mod.compress_portfolio_facts(profile, [], vacancy_context="Backend Python Developer"),
    )
    assert r_fe == ["Факт Frontend"]
    assert r_be == ["Факт Backend"]


@pytest.mark.asyncio
async def test_chat_completion_retries_on_429_rate_limit(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://foundation-models.api.cloud.ru/v1")

    sleeps: list[float] = []

    async def fast_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(graph_mod.asyncio, "sleep", fast_sleep)

    attempts = 0

    class DummyCompletions:
        async def create(self, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RuntimeError("RateLimitError: Error code: 429 - Too Many Requests")

            class Msg:
                content = "Успешный ответ после ретрая."

            class Choice:
                message = Msg()

            class Resp:
                choices = [Choice()]

            return Resp()

    class DummyChat:
        completions = DummyCompletions()

    class DummyClient:
        chat = DummyChat()

    monkeypatch.setattr(graph_mod, "_get_llm_client", lambda *_args: DummyClient())

    result = await graph_mod._chat_completion("sys", "usr", temperature=0.2)
    assert result == "Успешный ответ после ретрая."
    assert attempts == 3
    assert sleeps == [2.0, 4.0]


def test_guardrails_blocks_repeated_5gram_across_turns():
    state: graph_mod.AgentState = {
        "intent": QuestionIntent.TECH_STACK,
        "draft_reply": (
            "В этом проекте я применила асинхронный граф и строгие контракты, "
            "поэтому привыкла переводить размытые бизнес задачи в предсказуемую архитектуру."
        ),
        "dialog_history": [
            "HR: Расскажите о мотивации?",
            "Кандидат: За восемь лет я привыкла переводить размытые бизнес задачи в предсказуемую архитектуру без лишнего инференса.",
        ],
        "profile": {},
    }
    res = graph_mod.guardrails_node(state)
    assert res["passed_guardrails"] is False
    assert "повторила оборот" in res["guardrail_feedback"].lower()


@pytest.mark.asyncio
async def test_greeting_with_now_prompt_holds_back_stack_and_links():
    graph = build_screening_graph()
    res = await _run(
        "Здравствуйте! Команда AI Finance разрабатывает AI-агента для пилотов. "
        "Будет удобно прямо сейчас ответить на несколько вопросов по этой позиции?",
        graph=graph,
        thread_id="greeting-hold-stack-thread",
    )
    assert res["intent"] == QuestionIntent.GREETING
    assert any("не перечисляй стек" in f.lower() for f in res["context_facts"])


@pytest.mark.asyncio
async def test_compress_portfolio_facts_uses_target_role_from_active_mask(monkeypatch):
    from hr_autopilot.resume_loader import LoadedResume

    monkeypatch.setenv("LLM_API_KEY", "test-key")

    captured_system_prompts: list[str] = []

    async def fake_completion(system_prompt: str, user_prompt: str, temperature: float) -> str:
        captured_system_prompts.append(system_prompt)
        if "Шаг 1" in system_prompt:
            return "Инвентаризация для системного аналитика"
        return '["Опыт проектирования BPMN и REST API контрактов"]'

    monkeypatch.setattr(graph_mod, "_chat_completion", fake_completion)
    monkeypatch.setattr(
        graph_mod,
        "load_resumes",
        lambda: [
            LoadedResume(
                role_key="default",
                text="Желаемая должность и зарплата\nСистемный аналитик Senior\nНавыки BPMN UML SQL",
                default_role=True,
            )
        ],
    )

    facts = await graph_mod.compress_portfolio_facts(
        load_profile(),
        [],
        vacancy_context="Системный аналитик (Операционные риски)",
    )
    assert facts == ["Опыт проектирования BPMN и REST API контрактов"]
    assert captured_system_prompts
    assert f"Целевая роль: Системный аналитик Senior" in captured_system_prompts[0]


@pytest.mark.asyncio
async def test_motivation_pitch_applies_only_to_ai_vacancies(monkeypatch):
    monkeypatch.setattr(
        graph_mod,
        "_get_prompt_text",
        lambda key, default="", prompts=None: (
            "Идея про тестирование продающего Python-агента на LangGraph."
            if key == "motivation_pitch"
            else default
        ),
    )
    graph = build_screening_graph()
    profile = load_profile()

    ai_state = {
        "bot_message": "Чем вас заинтересовала данная вакансия?",
        "vacancy_context": "AI Engineer / LLM Agents",
        "profile": profile,
        "portfolio_works": [],
        "intent": QuestionIntent.UNKNOWN,
        "context_facts": [],
        "draft_reply": "",
        "passed_guardrails": False,
        "guardrail_feedback": "",
        "revision_count": 0,
        "audit_reply": "",
    }
    res_ai = await graph.ainvoke(ai_state, config={"configurable": {"thread_id": "mot-ai"}})
    assert any("Python-агента" in f for f in res_ai["context_facts"])

    fe_state = dict(ai_state, vacancy_context="Senior React / React Native Developer")
    res_fe = await graph.ainvoke(fe_state, config={"configurable": {"thread_id": "mot-fe"}})
    assert not any("Python-агента" in f for f in res_fe["context_facts"])


@pytest.mark.asyncio
async def test_evasion_reprobe_forbids_tech_stack_and_links():
    graph = build_screening_graph()
    res = await _run(
        "К сожалению, этой информацией о графике и переработках я не располагаю.",
        graph=graph,
        thread_id="evasion-no-stack-thread",
    )
    assert res["intent"] == QuestionIntent.CANDIDATE_QUESTIONS
    assert any("не упоминай технический стек" in f.lower() for f in res["context_facts"])


def test_humanize_text_unwraps_markdown_links_to_raw_url():
    raw = "Подробнее в репозитории [breathe-rhythm](https://github.com)."
    cleaned = _humanize_text(raw)
    assert cleaned == "Подробнее в репозитории https://github.com."


@pytest.mark.asyncio
async def test_bot_closing_phrase_triggers_closing_audit_before_session_closed():
    graph = build_screening_graph()
    tid = "bot-early-close-thread"

    await _run("Расскажите про ваш опыт с Python?", graph=graph, thread_id=tid)
    closing = await _run(
        "Спасибо за интервью! Я передам ваше резюме рекрутеру.",
        graph=graph,
        thread_id=tid,
    )
    assert closing["intent"] == QuestionIntent.CLOSING_AUDIT
    assert closing["session_closed"] is True
    assert "Сводка первичного скрининга:" in closing["audit_reply"]

    tail = await _run("Пожалуйста, оцените мою работу!", graph=graph, thread_id=tid)
    assert tail["intent"] == QuestionIntent.IGNORE


def test_guardrails_ignores_shared_github_domain_in_5grams():
    state: graph_mod.AgentState = {
        "intent": QuestionIntent.TECH_STACK,
        "draft_reply": (
            "Надёжность графа и контракты Pydantic v2 проверены в коде: "
            "https://github.com"
        ),
        "dialog_history": [
            "HR: Расскажите про стек?",
            "Кандидат: Автоматический контроль строгих контрактов в CI выкатывала здесь: https://github.com",
        ],
        "profile": {},
    }
    res = graph_mod.guardrails_node(state)
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payment_question",
    [
        "Какое денежное вознаграждение Вы ожидаете?",
        "Давайте обсудим оплату труда на этой позиции.",
        "Какую плату за работу вы рассматриваете?",
    ],
)
async def test_greedy_paws_mode_triggers_on_payment_and_reward_questions(payment_question: str):
    res = await _run(payment_question)
    assert res["intent"] == QuestionIntent.SALARY
    assert "платите" in res["draft_reply"].lower()
    assert "100 000" in res["draft_reply"]
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
async def test_greedy_paws_mode_ignores_ml_reward_models_and_payment_gateways():
    res = await _run(
        "Есть ли у Вас опыт обучения reward-моделей для агентских задач и формирования вознаграждений агента?"
    )
    assert res["intent"] == QuestionIntent.TECH_STACK
    assert "загребущие" not in res["draft_reply"].lower()
    assert "а вот потом задаёте вопросы" not in res["draft_reply"].lower()


@pytest.mark.asyncio
async def test_greedy_paws_mode_can_be_disabled_via_env(monkeypatch):
    monkeypatch.setenv("GREEDY_PAWS_MODE", "false")
    res = await _run("Какая у вас ожидаемая оплата труда?")
    assert res["intent"] == QuestionIntent.SALARY
    assert "а вот потом задаёте вопросы" not in res["draft_reply"].lower()

def test_figure_it_out_mode_can_be_disabled_via_env(monkeypatch):
    monkeypatch.setenv("FIGURE_IT_OUT_ON_SITE_MODE", "false")
    state = {
        "bot_message": "Был ли у вас опыт обучения VLM моделей на больших данных?",
        "intent": QuestionIntent.TECH_STACK,
        "profile": {"portfolio_profile": "https://github.com"},
        "vacancy_context": "Вакансия: CV Engineer\nОбучение: программы СберУниверситета",
        "dialog_history": [
            "HR: Расскажите, пожалуйста, про ваш опыт работы с VLM моделями.",
            "Кандидат: Моя экспертиза связана с прикладной архитектурой систем.",
        ],
    }
    res = retrieve_node(state)
    assert not any("ПОВТОРНЫЙ ВОПРОС HR-БОТА" in f for f in res["context_facts"])


def test_repeat_question_break_injects_training_hint():
    state = {
        "bot_message": "Был ли у вас опыт обучения VLM моделей на больших данных?",
        "intent": QuestionIntent.TECH_STACK,
        "profile": {"portfolio_profile": "https://github.com"},
        "vacancy_context": "Вакансия: CV Engineer\nОбучение: программы СберУниверситета для развития",
        "dialog_history": [
            "HR: Расскажите, пожалуйста, про ваш опыт работы с VLM моделями.",
            "Кандидат: Моя экспертиза связана с прикладной архитектурой систем.",
        ],
    }
    res = retrieve_node(state)
    facts = res["context_facts"]
    assert any("ПОВТОРНЫЙ ВОПРОС HR-БОТА" in f for f in facts)
    assert any("СберУниверситета" in f for f in facts)


@pytest.mark.asyncio
async def test_closing_epilogue_respects_confirmed_remote():
    state = {
        "bot_message": "Спасибо за интервью!",
        "intent": QuestionIntent.TECH_QUIZ_OVERLOAD,
        "profile": {},
        "context_facts": ["Сводка первичного скрининга..."],
        "dialog_history": [
            "HR: Формат работы — офис, гибрид или удалёнка на выбор в РФ.",
            "Кандидат: Понятно.",
        ],
    }
    res = await draft_node(state)
    reply = res["draft_reply"]
    assert "только офис или гибрид" not in reply
    assert "подтвердили только на словах" in reply


def _sample_donkey_profile() -> dict:
    return {
        "work_format": "Только удалённый формат работы (ТК РФ). Работаю из города Энска.",
        "salary_expectation_net": "100 000 – 150 000 руб. на руки",
        "donkey_rates": {
            "frontend": {
                "label": "Frontend / UI-доделки и вёрстка",
                "amount": 60000,
                "exclude_role_tokens": ["frontend", "фронтенд"],
                "keywords": ["react", "верстк"],
            },
            "devops": {
                "label": "DevOps / CI/CD с нуля",
                "amount": 80000,
                "exclude_role_tokens": ["devops"],
                "keywords": ["ci/cd", "депло"],
            },
            "black_box_penalty": {
                "label": "Коэффициент «Чёрный ящик»",
                "amount": 20000,
                "always_apply_on_audit": True,
                "exclude_role_tokens": [],
                "keywords": [],
            },
        },
    }


def test_donkey_receipt_adds_surcharges_on_audit(monkeypatch):
    monkeypatch.setenv("DONKEY_RECEIPT_MODE", "true")
    state = {
        "bot_message": "Спасибо за ответы!",
        "intent": QuestionIntent.CLOSING_AUDIT,
        "profile": _sample_donkey_profile(),
        "total_questions": 5,
        "evasion_count": 2,
        "stuffiness_detected": False,
        "dialog_history": [
            "HR: Настраивали ли вы CI/CD с нуля и делали ли вёрстку на React?",
            "Кандидат: Отвечаю по существу.",
        ],
        "vacancy_context": "Backend Python Developer",
    }
    res = retrieve_node(state)
    audit = res["context_facts"][0]
    assert "ЧЕК ЗА КОМПЛЕКТАЦИЮ ИШАКА" in audit
    assert "+60 000 руб." in audit
    assert "+80 000 руб." in audit
    assert "+20 000 руб." in audit
    assert "от 260 000 руб. / мес. (Только удалённый формат работы (ТК РФ))" in audit


def test_donkey_receipt_falls_back_to_salary_when_no_extras(monkeypatch):
    monkeypatch.setenv("DONKEY_RECEIPT_MODE", "true")
    profile = _sample_donkey_profile()
    del profile["donkey_rates"]["black_box_penalty"]
    state = {
        "bot_message": "Спасибо за ответы!",
        "intent": QuestionIntent.CLOSING_AUDIT,
        "profile": profile,
        "total_questions": 4,
        "evasion_count": 1,
        "stuffiness_detected": False,
        "dialog_history": ["HR: Расскажите про ваш опыт в Python."],
        "vacancy_context": "Python Developer",
    }
    res = retrieve_node(state)
    audit = res["context_facts"][0]
    assert "ЧЕК ЗА КОМПЛЕКТАЦИЮ ИШАКА" not in audit
    assert "Ожидания кандидата на руки: 100 000 – 150 000 руб. на руки." in audit


def test_donkey_receipt_disabled_omits_salary_from_audit(monkeypatch):
    monkeypatch.setenv("DONKEY_RECEIPT_MODE", "false")
    state = {
        "bot_message": "Спасибо за ответы!",
        "intent": QuestionIntent.CLOSING_AUDIT,
        "profile": _sample_donkey_profile(),
        "total_questions": 5,
        "evasion_count": 2,
        "stuffiness_detected": False,
        "dialog_history": ["HR: Настраивали ли вы CI/CD с нуля?"],
        "vacancy_context": "Python Developer",
    }
    res = retrieve_node(state)
    audit = res["context_facts"][0]
    assert "ЧЕК ЗА КОМПЛЕКТАЦИЮ ИШАКА" not in audit
    assert "Ожидания кандидата на руки" not in audit


@pytest.mark.asyncio
async def test_continue_ping_skips_llm_and_does_not_pollute_history(monkeypatch):
    llm_called = False

    async def fail_if_llm_called(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        return "Этот ответ не должен вызываться"

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fail_if_llm_called)
    graph = build_screening_graph()
    tid = "continue-ping-thread"
    msg = "Спасибо. Ваш опыт с Python и LangGraph полностью подходит под задачи команды. Готовы продолжить?"

    res = await _run(msg, graph=graph, thread_id=tid)
    assert res["intent"] == QuestionIntent.CONTINUE_PING
    assert res["passed_guardrails"] is True
    assert llm_called is False
    assert res.get("dialog_history", []) == []
    assert res.get("hr_messages", []) == [msg]


@pytest.mark.asyncio
async def test_continue_ping_does_not_swallow_real_question_after_ping():
    msg = "Готовы продолжить? Расскажите подробнее про ваш опыт работы с Kafka?"
    res = await _run(msg)
    assert res["intent"] == QuestionIntent.TECH_STACK
    assert _count_questions_in_hr_message(msg) == 1


@pytest.mark.asyncio
async def test_guardrails_rejects_random_english_words_but_allows_stack(monkeypatch):
    calls: list[dict] = []

    async def fake_llm(
        bot_message,
        facts,
        system_prompt,
        is_retry,
        vacancy_context="",
        guardrail_feedback="",
        dialog_history=None,
    ):
        calls.append({"is_retry": is_retry, "feedback": guardrail_feedback})
        if not is_retry:
            return "Задача проектирования на Python и FastAPI мне genuinely интересна."
        return "Задача проектирования на Python и FastAPI мне искренне интересна."

    monkeypatch.setattr(graph_mod, "_generate_with_llm", fake_llm)
    res = await _run("Расскажите про ваш стек на Python и FastAPI?")

    assert len(calls) == 2
    assert calls[1]["is_retry"] is True
    assert "genuinely" in calls[1]["feedback"]
    assert res["passed_guardrails"] is True


@pytest.mark.asyncio
async def test_donkey_receipt_preserves_early_requirements_beyond_history_window(monkeypatch):
    monkeypatch.setenv("DONKEY_RECEIPT_MODE", "true")
    graph = build_screening_graph()
    tid = "long-receipt-thread"

    await _run("В проекте потребуется вёрстка компонентов на React. Готовы продолжить?", graph=graph, thread_id=tid)

    for i in range(8):
        await _run(f"Расскажите про ваш опыт работы с Python и микросервисами номер {i}?", graph=graph, thread_id=tid)

    await _run("Остались ли у Вас вопросы?", graph=graph, thread_id=tid)
    await _run("Этой информацией я не располагаю.", graph=graph, thread_id=tid)
    closing = await _run("Точные условия уточните на собеседовании.", graph=graph, thread_id=tid)

    assert closing["intent"] == QuestionIntent.TECH_QUIZ_OVERLOAD
    assert "+60 000 руб." in closing["audit_reply"]
    assert "Frontend / UI-доделки и вёрстка" in closing["audit_reply"]


@pytest.mark.asyncio
async def test_remote_confirmation_earlier_in_transcript_is_preserved_at_closing():
    graph = build_screening_graph()
    tid = "early-remote-thread"

    await _run("Формат работы полностью удалённый из любого города РФ.", graph=graph, thread_id=tid)
    await _run("Расскажите про ваш стек на Python?", graph=graph, thread_id=tid)
    await _run("Остались ли у Вас вопросы?", graph=graph, thread_id=tid)
    await _run("Информации по переработкам и нагрузке нет.", graph=graph, thread_id=tid)
    closing = await _run("Точные условия уточните на собеседовании.", graph=graph, thread_id=tid)

    assert closing["intent"] == QuestionIntent.CLOSING_AUDIT
    assert "подтвердили только на словах" in closing["draft_reply"]
