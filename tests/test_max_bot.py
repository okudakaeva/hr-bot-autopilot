import pytest
import hr_autopilot.max_bot as max_mod
from hr_autopilot.max_bot import _process_update, _resolve_ssl_verify
from hr_autopilot.schemas import QuestionIntent


def test_resolve_ssl_verify_defaults_to_true(monkeypatch):
    monkeypatch.delenv("MAX_SSL_CA_BUNDLE", raising=False)
    assert _resolve_ssl_verify() is True


def test_resolve_ssl_verify_uses_custom_ca_bundle(monkeypatch):
    monkeypatch.setenv("MAX_SSL_CA_BUNDLE", "/etc/ssl/certs/mincifry.pem")
    assert _resolve_ssl_verify() == "/etc/ssl/certs/mincifry.pem"


@pytest.mark.asyncio
async def test_max_bot_ignores_service_messages_without_sending(monkeypatch):
    sent_calls: list[dict] = []

    async def fake_works(force_refresh: bool = False):
        return []

    monkeypatch.setattr(max_mod.session_manager, "get_portfolio_works", fake_works)

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_calls.append({"url": url, **kwargs})

    update = {
        "update_type": "message_created",
        "message": {
            "sender": {"is_bot": False},
            "recipient": {"chat_id": 777},
            "body": {"text": "Пожалуйста, оцените мою работу!"},
        },
    }

    await _process_update(DummyClient(), "fake-token", update)
    assert sent_calls == []


@pytest.mark.asyncio
async def test_max_bot_reset_command_clears_memory(monkeypatch):
    sent_calls: list[dict] = []
    reset_chats: list[int] = []

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_calls.append({"url": url, **kwargs})

    monkeypatch.setattr(max_mod.session_manager, "reset_dialog_memory", lambda cid: reset_chats.append(cid))

    update = {
        "update_type": "message_created",
        "message": {
            "sender": {"is_bot": False},
            "recipient": {"chat_id": 888},
            "body": {"text": "/reset"},
        },
    }

    await _process_update(DummyClient(), "fake-token", update)
    assert reset_chats == [888]
    assert len(sent_calls) == 1
    assert "сброшены" in sent_calls[0]["json"]["text"]
    
@pytest.mark.asyncio
async def test_max_bot_sends_audit_pair_and_autoexports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sent_texts: list[str] = []

    async def fast_sleep(_delay: float) -> None:
        return None

    async def fake_typing(_client, _token: str, _chat_id: int, _duration: float) -> None:
        return None

    async def fake_process(text: str, chat_id: int | None = None) -> dict:
        return {
            "intent": QuestionIntent.CLOSING_AUDIT,
            "draft_reply": "Вопросов больше нет, всего доброго.",
            "audit_reply": "Сводка первичного скрининга:\n- Всего вопросов от HR-бота: 2.",
            "session_closed": True,
        }

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_texts.append(kwargs["json"]["text"])

    monkeypatch.setattr(max_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(max_mod, "_simulate_human_typing", fake_typing)
    monkeypatch.setattr(max_mod.session_manager, "process_bot_message", fake_process)
    max_mod._session_logs.clear()

    update = {
        "update_type": "message_created",
        "message": {
            "sender": {"is_bot": False},
            "recipient": {"chat_id": 999},
            "body": {"text": "Точные детали уточните на собеседовании."},
        },
    }

    await _process_update(DummyClient(), "fake-token", update)
    assert len(sent_texts) == 2
    assert sent_texts[0].startswith("Вопросов больше нет")
    assert sent_texts[1].startswith("Сводка первичного скрининга:")

    exported_files = list(tmp_path.glob("chat_max_999_*.md"))
    assert len(exported_files) == 1
    content = exported_files[0].read_text(encoding="utf-8")
    assert "Сводка первичного скрининга:" in content


@pytest.mark.asyncio
async def test_max_bot_full_screening_chain_to_pair_close_export_and_menu_ignore(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    import hr_autopilot.graph as graph_mod
    import hr_autopilot.dictionary as dict_mod
    from hr_autopilot.dialog_service import ScreeningSessionManager

    monkeypatch.setattr(graph_mod, "PROFILE_PATH", graph_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROMPTS_PATH", graph_mod.EXAMPLE_PROMPTS_PATH)
    monkeypatch.setattr(dict_mod, "SLANG_DICT_PATH", dict_mod.EXAMPLE_SLANG_DICT_PATH)

    manager = ScreeningSessionManager()

    async def no_vacancy(_chat_id: int, _text: str) -> str:
        return "Python AI Engineer"

    async def no_works(force_refresh: bool = False) -> list:
        return []

    async def fast_sleep(_delay: float) -> None:
        return None

    async def fake_typing(_client, _token: str, _chat_id: int, _duration: float) -> None:
        return None

    monkeypatch.setattr(manager, "get_vacancy_context", no_vacancy)
    monkeypatch.setattr(manager, "get_portfolio_works", no_works)
    monkeypatch.setattr(max_mod, "session_manager", manager)
    monkeypatch.setattr(max_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(max_mod, "_simulate_human_typing", fake_typing)
    max_mod._session_logs.clear()

    chat_id = 999001
    sent_texts: list[str] = []

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_texts.append(kwargs["json"]["text"])

    incoming_steps = [
        "Здравствуйте! На связи ГигаРекрутер Сбера. Будет удобно прямо сейчас ответить на пару вопросов?",
        "Расскажите про ваш опыт с Python?",
        "Остались ли у Вас какие-либо вопросы ко мне?",
        "Этой информацией о переработках я не располагаю.",
        "Точные условия уточните на собеседовании.",
        "Спасибо за интервью! Я передам ваше резюме рекрутеру.",
        "Вы откликались на несколько вакансий. По какой из них вы хотели бы продолжить диалог?\n1. Python AI\n2. Data Quality\n3. LLM Agents\n4. AI Agent",
    ]

    for step_text in incoming_steps:
        update = {
            "update_type": "message_created",
            "message": {
                "sender": {"is_bot": False},
                "recipient": {"chat_id": chat_id},
                "body": {"text": step_text},
            },
        }
        await _process_update(DummyClient(), "fake-token", update)

    assert len(sent_texts) == 6
    last_out_lower = sent_texts[-1].lower()
    assert "python" in last_out_lower or "пайтон" in last_out_lower
    assert "Сводка первичного скрининга:" in sent_texts[-1]
    assert "Вопросов больше нет" not in sent_texts[-1]

    exported_files = list(tmp_path.glob(f"chat_max_{chat_id}_*.md"))
    assert len(exported_files) == 1
    exported_text = exported_files[0].read_text(encoding="utf-8")
    assert "На связи ГигаРекрутер Сбера" in exported_text
    assert "Сводка первичного скрининга:" in exported_text
    assert "Вы откликались на несколько вакансий" not in exported_text
