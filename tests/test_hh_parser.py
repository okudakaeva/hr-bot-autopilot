import html as html_lib
import json
import pytest
import httpx
from hr_autopilot.dialog_service import ScreeningSessionManager, estimate_human_delays
from hr_autopilot.hh_parser import (
    VacancyData,
    extract_target_from_message,
    extract_vacancy_id_from_text,
    parse_vacancy_html,
    resolve_vacancy_from_message,
    extract_training_perk,
)

@pytest.fixture(autouse=True)
def isolate_templates(monkeypatch):
    import hr_autopilot.graph as graph_mod
    import hr_autopilot.dialog_service as ds_mod

    monkeypatch.setattr(graph_mod, "PROFILE_PATH", graph_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROMPTS_PATH", graph_mod.EXAMPLE_PROMPTS_PATH)
    monkeypatch.setattr(ds_mod, "load_profile", lambda: graph_mod.load_profile(graph_mod.EXAMPLE_PROFILE_PATH))


def _wrap_initial_state(payload: dict) -> str:
    escaped = html_lib.escape(json.dumps(payload, ensure_ascii=False))
    return f'<html><body><template id="HH-Lux-InitialState">{escaped}</template></body></html>'


def test_extract_target_from_gigarecruiter_message():
    msg = (
        "Здравствуйте, Оксана! На связи ГигаРекрутер Сбера. "
        "Получил Ваш отклик на позицию Senior AI / Prompt Engineer (ядро команды Agentic Platform)."
    )
    title, company = extract_target_from_message(msg)
    assert title == "Senior AI / Prompt Engineer (ядро команды Agentic Platform)"
    assert company == "сбер"


def test_extract_vacancy_id_from_url_text():
    vid = extract_vacancy_id_from_text("Посмотрите карточку vacancy/140165668 перед интервью")
    assert vid == "140165668"


def test_parse_vacancy_html_extracts_all_fields():
    sample_state = {
        "vacancyView": {
            "id": "140165668",
            "name": "Senior AI / Prompt Engineer (ядро команды Agentic Platform)",
            "company": {"name": "СБЕР"},
            "compensation": {"name": "от 350 000 руб."},
            "workExperience": {"name": "3–6 лет"},
            "workSchedule": {"name": "Гибрид / Удалённо"},
            "keySkills": [{"name": "Python"}, {"name": "LLM"}, {"name": "LangGraph"}],
            "description": "<p>Разработка <b>агентных систем</b> для Блока строительства.</p>",
        }
    }
    raw_html = _wrap_initial_state(sample_state)
    vac = parse_vacancy_html("140165668", raw_html)

    assert vac is not None
    assert vac.id == "140165668"
    assert vac.company == "СБЕР"
    assert vac.skills == ["Python", "LLM", "LangGraph"]
    assert "агентных систем" in vac.description

    ctx = vac.to_context()
    assert "Senior AI / Prompt Engineer" in ctx
    assert "СБЕР" in ctx
    assert "LangGraph" in ctx


@pytest.mark.asyncio
async def test_resolve_vacancy_verifies_company_and_skips_wrong_matches(monkeypatch):
    search_html = '<a href="/vacancy/111111">1</a> <a href="/vacancy/140165668">2</a>'
    wrong_vac_html = _wrap_initial_state(
        {
            "v": {
                "name": "Senior AI / Prompt Engineer (ядро команды Agentic Platform)",
                "company": {"name": "Другая Компания"},
                "keySkills": [],
                "description": "Не та компания",
            }
        }
    )
    sber_vac_html = _wrap_initial_state(
        {
            "v": {
                "name": "Senior AI / Prompt Engineer (ядро команды Agentic Platform)",
                "company": {"name": "СБЕР"},
                "keySkills": [{"name": "Python"}],
                "description": "Целевая вакансия Сбера",
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "search" in url_str:
            return httpx.Response(200, text=search_html)
        if "111111" in url_str:
            return httpx.Response(200, text=wrong_vac_html)
        if "140165668" in url_str:
            return httpx.Response(200, text=sber_vac_html)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    msg = "На связи ГигаРекрутер Сбера. Получил Ваш отклик на позицию Senior AI / Prompt Engineer (ядро команды Agentic Platform)."
    vac = await resolve_vacancy_from_message(msg, delay_seconds=0.0)

    assert vac is not None
    assert vac.id == "140165668"
    assert vac.company == "СБЕР"


@pytest.mark.asyncio
async def test_session_manager_caches_vacancy_and_respects_attempt_limit(monkeypatch):
    calls = 0

    async def fake_resolve(msg: str) -> VacancyData | None:
        nonlocal calls
        calls += 1
        if "Senior AI" in msg:
            return VacancyData(id="140165668", title="Senior AI / Prompt Engineer", company="СБЕР")
        return None

    monkeypatch.setattr("hr_autopilot.dialog_service.resolve_vacancy_from_message", fake_resolve)

    manager = ScreeningSessionManager(max_lookup_attempts=2)

    await manager.process_bot_message("Здравствуйте! Вам удобно сейчас пообщаться?", chat_id=42)
    assert calls == 1

    await manager.process_bot_message("Отклик на позицию Senior AI / Prompt Engineer", chat_id=42)
    assert calls == 2

    await manager.process_bot_message("Какие ваши ожидания по зарплате?", chat_id=42)
    assert calls == 2


def test_estimate_human_delays_bounds():
    read_d, type_d = estimate_human_delays(question_len=120, reply_len=180)
    assert 1.8 <= read_d <= 7.5
    assert 2.5 <= type_d <= 30.0


@pytest.mark.asyncio
async def test_session_manager_evicts_expired_and_overflow_cache_entries(monkeypatch):
    calls = 0

    async def fake_resolve(msg: str) -> VacancyData | None:
        nonlocal calls
        calls += 1
        return VacancyData(id=str(calls), title="AI Engineer", company="СБЕР")

    monkeypatch.setattr("hr_autopilot.dialog_service.resolve_vacancy_from_message", fake_resolve)

    manager = ScreeningSessionManager(cache_maxsize=2, cache_ttl_seconds=60.0)
    await manager.process_bot_message("msg 1", chat_id=1)
    await manager.process_bot_message("msg 2", chat_id=2)
    await manager.process_bot_message("msg 3", chat_id=3)

    assert len(manager._vacancy_cache) == 2
    assert manager._vacancy_cache.get(1) is None
    assert manager._vacancy_cache.get(3) is not None

    short_ttl_manager = ScreeningSessionManager(cache_maxsize=10, cache_ttl_seconds=0.05)
    await short_ttl_manager.process_bot_message("msg ttl", chat_id=99)
    assert short_ttl_manager._vacancy_cache.get(99) is not None

    import asyncio
    await asyncio.sleep(0.06)
    assert short_ttl_manager._vacancy_cache.get(99) is None
    
@pytest.mark.asyncio
async def test_session_manager_tracks_dialog_history_and_evasion_per_chat(monkeypatch):
    async def fake_resolve(msg: str) -> VacancyData | None:
        return None

    monkeypatch.setattr("hr_autopilot.dialog_service.resolve_vacancy_from_message", fake_resolve)

    manager = ScreeningSessionManager()

    r1 = await manager.process_bot_message("Здравствуйте! Удобно пообщаться?", chat_id=777)
    assert len(r1["dialog_history"]) == 2
    assert r1["evasion_count"] == 0

    await manager.process_bot_message("Этой информацией я не располагаю.", chat_id=777)
    r3 = await manager.process_bot_message("Уточните на собеседовании.", chat_id=777)

    assert r3["evasion_count"] == 2
    assert r3["intent"].value == "closing_audit"

    manager.reset_dialog_memory(777)
    r5 = await manager.process_bot_message("Здравствуйте!", chat_id=777)
    assert r5["evasion_count"] == 0
    assert len(r5["dialog_history"]) == 2


@pytest.mark.asyncio
async def test_session_manager_compresses_and_caches_facts_once_per_session(monkeypatch):
    import hr_autopilot.dialog_service as ds_mod
    from hr_autopilot.schemas import PortfolioWork

    extract_calls = 0

    async def fake_resolve(msg: str) -> VacancyData | None:
        return VacancyData(id="999", title="Frontend Architect", company="СБЕР")

    async def fake_fetch(profile: dict) -> list[PortfolioWork]:
        return [PortfolioWork(title="ui-engine", url="https://github.com", details="Canvas 2D и Web Components")]

    async def fake_compress(profile: dict, portfolio_works: list, vacancy_context: str = "") -> list[str]:
        nonlocal extract_calls
        extract_calls += 1
        return ["Спроектировала графический движок на Canvas 2D и Web Components без зависимостей"]

    monkeypatch.setattr(ds_mod, "resolve_vacancy_from_message", fake_resolve)
    monkeypatch.setattr(ds_mod, "fetch_portfolio_works", fake_fetch)
    monkeypatch.setattr(ds_mod, "compress_portfolio_facts", fake_compress)

    manager = ScreeningSessionManager()

    r1 = await manager.process_bot_message("Расскажите про ваш опыт с Canvas?", chat_id=505)
    assert extract_calls == 1
    assert any("Canvas 2D" in f for f in r1["context_facts"])

    await manager.process_bot_message("А какой у вас стек по Web Components?", chat_id=505)
    assert extract_calls == 1


@pytest.mark.asyncio
async def test_session_manager_reloads_vacancy_context_on_new_vacancy_message(monkeypatch):
    resolved_titles: list[str] = []

    async def fake_resolve(msg: str) -> VacancyData | None:
        if "Data Scientist" in msg:
            resolved_titles.append("Data Scientist")
            return VacancyData(id="202", title="Data Scientist", company="СБЕР")
        resolved_titles.append("AI Engineer")
        return VacancyData(id="101", title="AI Engineer", company="СБЕР")

    monkeypatch.setattr("hr_autopilot.dialog_service.resolve_vacancy_from_message", fake_resolve)

    manager = ScreeningSessionManager()

    r1 = await manager.process_bot_message(
        "Здравствуйте! На связи ГигаРекрутер Сбера. Отклик на позицию AI Engineer.",
        chat_id=808,
    )
    assert "AI Engineer" in r1["vacancy_context"]

    r2 = await manager.process_bot_message(
        "Здравствуйте! На связи ГигаРекрутер Сбера. Получил Ваш отклик на позицию Data Scientist.",
        chat_id=808,
    )
    assert "Data Scientist" in r2["vacancy_context"]
    assert resolved_titles == ["AI Engineer", "Data Scientist"]


def test_extract_training_perk():
    desc = "Условия: ДМС, более 400 образовательных программ СберУниверситета для развития, спортзал."
    perk = extract_training_perk(desc)
    assert "СберУниверситета" in perk

    vac = VacancyData(id="1", title="CV Engineer", company="Сбер", training_perk=perk)
    assert "Обучение: " in vac.to_context()
