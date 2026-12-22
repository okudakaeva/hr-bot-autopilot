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
async def test_max_ignores_service_messages_without_sending(monkeypatch):
    sent_calls: list[dict] = []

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
async def test_max_reset_command_clears_memory(monkeypatch):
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
async def test_max_sends_audit_pair_and_autoexports(tmp_path, monkeypatch):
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

    exported_files = list((tmp_path / "logs").glob("chat_max_999_*.md"))
    assert len(exported_files) == 1
    content = exported_files[0].read_text(encoding="utf-8")
    assert "Сводка первичного скрининга:" in content


@pytest.mark.asyncio
async def test_max_full_screening_chain_to_pair_close_export_and_menu_ignore(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    import hr_autopilot.graph as graph_mod
    import hr_autopilot.dictionary as dict_mod
    from hr_autopilot.dialog_service import ScreeningSessionManager

    monkeypatch.setattr(graph_mod, "PROFILE_PATH", graph_mod.EXAMPLE_PROFILE_PATH)
    monkeypatch.setattr(graph_mod, "PROMPTS_PATH", graph_mod.EXAMPLE_PROMPTS_PATH)
    monkeypatch.setattr(dict_mod, "SLANG_DICT_PATH", dict_mod.EXAMPLE_SLANG_DICT_PATH)

    manager = ScreeningSessionManager()

    async def no_vacancy(_chat_id: int, _text: str) -> str:
        return "Python AI Engineer"

    async def fast_sleep(_delay: float) -> None:
        return None

    async def fake_typing(_client, _token: str, _chat_id: int, _duration: float) -> None:
        return None

    monkeypatch.setattr(manager, "get_vacancy_context", no_vacancy)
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
    assert "Всего вопросов от HR-бота: 1." in sent_texts[-1]
    assert "Сводка первичного скрининга:" in sent_texts[-1]
    assert "Вопросов больше нет" not in sent_texts[-1]

    exported_files = list((tmp_path / "logs").glob(f"chat_max_{chat_id}_*.md"))
    assert len(exported_files) == 1
    exported_text = exported_files[0].read_text(encoding="utf-8")
    assert "На связи ГигаРекрутер Сбера" in exported_text
    assert "Сводка первичного скрининга:" in exported_text
    assert "Вы откликались на несколько вакансий" not in exported_text
    assert chat_id not in max_mod._watchdog_tasks

@pytest.mark.asyncio
async def test_max_export_command_saves_log_and_replies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sent_calls: list[dict] = []

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_calls.append({"url": url, **kwargs})

    max_mod._session_logs.clear()
    max_mod._session_logs[555] = [
        (False, "Здравствуйте!"),
        (True, "Добрый день, готов обсудить."),
    ]

    update = {
        "update_type": "message_created",
        "message": {
            "sender": {"is_bot": False},
            "recipient": {"chat_id": 555},
            "body": {"text": "/export"},
        },
    }

    await _process_update(DummyClient(), "fake-token", update)
    assert len(sent_calls) == 1
    assert "сохранён в `logs/chat_max_555_" in sent_calls[0]["json"]["text"]
    exported_files = list((tmp_path / "logs").glob("chat_max_555_*.md"))
    assert len(exported_files) == 1


@pytest.mark.asyncio
async def test_max_watchdog_ping_sends_once_and_logs(monkeypatch):
    sent_texts: list[str] = []
    max_mod._pinged_turn.clear()
    max_mod._watchdog_tasks.clear()
    max_mod._session_logs.clear()

    async def fast_sleep(_delay: float) -> None:
        return None

    async def fake_typing(_client, _token: str, _chat_id: int, _duration: float) -> None:
        return None

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_texts.append(kwargs["json"]["text"])

    monkeypatch.setattr(max_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(max_mod, "_simulate_human_typing", fake_typing)
    monkeypatch.setattr(max_mod, "WATCHDOG_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(max_mod, "_get_prompt_text", lambda *_args: "Вы ещё на связи?")

    client = DummyClient()
    await max_mod._watchdog_ping(client, "fake-token", 666)
    await max_mod._watchdog_ping(client, "fake-token", 666)

    assert sent_texts == ["Вы ещё на связи?"]
    assert max_mod._session_logs[666] == [(True, "Вы ещё на связи?")]
    max_mod._pinged_turn.clear()


@pytest.mark.asyncio
async def test_max_cancel_watchdog_stops_pending_ping():
    max_mod._watchdog_tasks.clear()
    task = max_mod.asyncio.create_task(max_mod.asyncio.sleep(10))
    max_mod._watchdog_tasks[777] = task

    max_mod._cancel_watchdog(777)
    await max_mod.asyncio.sleep(0)

    assert task.cancelled()
    assert 777 not in max_mod._watchdog_tasks


@pytest.mark.asyncio
async def test_max_persists_stream_across_memory_restart_and_clears_on_close(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sent_texts: list[str] = []

    async def fast_sleep(_delay: float) -> None:
        return None

    async def fake_typing(_client, _token: str, _chat_id: int, _duration: float) -> None:
        return None

    async def fake_process(text: str, chat_id: int | None = None) -> dict:
        if "уточните" in text.lower():
            return {
                "intent": QuestionIntent.CLOSING_AUDIT,
                "draft_reply": "Вопросов больше нет, всего доброго.",
                "audit_reply": "Сводка первичного скрининга:\n- Всего вопросов от HR-бота: 1.",
                "session_closed": True,
            }
        return {
            "intent": QuestionIntent.TECH_STACK,
            "draft_reply": "Опыт с Python 8 лет.",
            "audit_reply": "",
            "session_closed": False,
        }

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_texts.append(kwargs["json"]["text"])

    monkeypatch.setattr(max_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(max_mod, "_simulate_human_typing", fake_typing)
    monkeypatch.setattr(max_mod.session_manager, "process_bot_message", fake_process)
    max_mod._session_logs.clear()

    chat_id = 4242
    await _process_update(
        DummyClient(),
        "fake-token",
        {
            "update_type": "message_created",
            "message": {
                "sender": {"is_bot": False},
                "recipient": {"chat_id": chat_id},
                "body": {"text": "Расскажите про ваш стек?"},
            },
        },
    )

    # Имитируем рестарт процесса (очистка оперативного словаря)
    max_mod._session_logs.clear()

    await _process_update(
        DummyClient(),
        "fake-token",
        {
            "update_type": "message_created",
            "message": {
                "sender": {"is_bot": False},
                "recipient": {"chat_id": chat_id},
                "body": {"text": "Уточните на собеседовании."},
            },
        },
    )

    exported_files = list((tmp_path / "logs").glob(f"chat_max_{chat_id}_*.md"))
    assert len(exported_files) == 1
    content = exported_files[0].read_text(encoding="utf-8")
    assert "Расскажите про ваш стек?" in content
    assert "Опыт с Python 8 лет." in content
    assert "Сводка первичного скрининга:" in content
    assert not (tmp_path / "logs" / f"max_stream_{chat_id}.jsonl").exists()


@pytest.mark.asyncio
async def test_max_paws_command_toggles_mode(monkeypatch):
    monkeypatch.setenv("GREEDY_PAWS_MODE", "true")
    sent_texts: list[str] = []

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_texts.append(kwargs["json"]["text"])

    update = {
        "update_type": "message_created",
        "message": {
            "sender": {"is_bot": False},
            "recipient": {"chat_id": 777},
            "body": {"text": "/paws"},
        },
    }

    await _process_update(DummyClient(), "fake-token", update)
    assert "ВЫКЛЮЧЕН" in sent_texts[-1]

    await _process_update(DummyClient(), "fake-token", update)
    assert "ВКЛЮЧЁН" in sent_texts[-1]
