import os
os.environ.setdefault("TG_API_ID", "123456")
os.environ.setdefault("TG_API_HASH", "0123456789abcdef0123456789abcdef")

import pytest
import asyncio
import hr_autopilot.tg_bot as tg_mod
from hr_autopilot.schemas import QuestionIntent


@pytest.mark.asyncio
async def test_try_rate_bot_message_clicks_two_stars(monkeypatch):
    clicked: list[tuple[int, int]] = []

    async def fast_sleep(_delay: float) -> None:
        return None

    async def fake_read_ack(_chat_id: int, _msg) -> None:
        return None

    monkeypatch.setattr(tg_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(tg_mod.client, "send_read_acknowledge", fake_read_ack)
    tg_mod.session_manager._last_session_metrics[12345] = {
        "stuffiness_detected": True,
        "evasion_count": 2,
        "total_questions": 8,
    }

    class DummyButton:
        def __init__(self, text: str):
            self.text = text

    class DummyMessage:
        buttons = [
            [DummyButton("★☆☆☆☆"), DummyButton("★★☆☆☆"), DummyButton("★★★☆☆")],
            [DummyButton("★★★★☆"), DummyButton("★★★★★")],
        ]

        async def click(self, row: int, col: int) -> None:
            clicked.append((row, col))

    try:
        rated = await tg_mod._try_rate_bot_message(DummyMessage(), chat_id=12345)
        assert rated is not None
        assert "★★☆☆☆" in rated
        assert clicked == [(0, 1)]
    finally:
        tg_mod.session_manager._last_session_metrics.pop(12345, None)


def test_compute_bot_rating_levels_and_never_one_star():
    mgr = tg_mod.ScreeningSessionManager()
    try:
        mgr._last_session_metrics[1] = {"stuffiness_detected": True, "evasion_count": 0, "total_questions": 9}
        assert mgr.compute_bot_rating(1) == 2

        mgr._last_session_metrics[2] = {"stuffiness_detected": False, "evasion_count": 1, "total_questions": 4}
        assert mgr.compute_bot_rating(2) == 3

        mgr._last_session_metrics[3] = {"stuffiness_detected": False, "evasion_count": 0, "total_questions": 4}
        assert mgr.compute_bot_rating(3) in (4, 5)

        mgr._last_session_metrics[4] = {"stuffiness_detected": False, "evasion_count": 0, "total_questions": 1}
        assert mgr.compute_bot_rating(4) == 5

        for cid in (1, 2, 3, 4):
            assert mgr.compute_bot_rating(cid) >= 2
    finally:
        mgr._last_session_metrics.clear()


@pytest.mark.asyncio
async def test_handle_bot_message_ignores_service_stub(monkeypatch):
    responded: list[str] = []

    async def fake_process(text: str, chat_id: int | None = None) -> dict:
        return {"intent": QuestionIntent.IGNORE, "draft_reply": ""}

    monkeypatch.setattr(tg_mod.session_manager, "process_bot_message", fake_process)

    class DummyMessage:
        raw_text = "Пожалуйста, оцените мою работу!"
        buttons = None

        async def respond(self, text: str, **kwargs) -> None:
            responded.append(text)

    await tg_mod._handle_bot_message(DummyMessage(), chat_id=12345)
    assert responded == []


@pytest.mark.asyncio
async def test_handle_bot_message_sends_draft_to_saved_messages(monkeypatch):
    saved_messages: list[str] = []

    async def fake_process(text: str, chat_id: int | None = None) -> dict:
        return {"intent": QuestionIntent.SALARY, "draft_reply": "Ожидания 300 000 руб. на руки."}

    async def fake_send_message(target: str, text: str, **kwargs) -> None:
        saved_messages.append(f"{target}:{text}")

    monkeypatch.setattr(tg_mod.session_manager, "process_bot_message", fake_process)
    monkeypatch.setattr(tg_mod, "AUTO_SEND", False)
    monkeypatch.setattr(tg_mod.client, "send_message", fake_send_message)

    class DummyMessage:
        raw_text = "Какие у вас зарплатные ожидания?"
        buttons = None

    await tg_mod._handle_bot_message(DummyMessage(), chat_id=12345)
    assert len(saved_messages) == 1
    assert saved_messages[0].startswith("me:")
    assert "300 000 руб." in saved_messages[0]

    
@pytest.mark.asyncio
async def test_export_battle_log_command_extracts_only_latest_session(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    monkeypatch.chdir(tmp_path)
    replies: list[str] = []

    class DummyMsg:
        def __init__(self, text: str, out: bool, dt: datetime):
            self.raw_text = text
            self.out = out
            self.date = dt

    t_start = datetime(2026, 12, 8, 10, 30, tzinfo=timezone.utc)
    t_mid = datetime(2026, 12, 8, 10, 35, tzinfo=timezone.utc)
    t_end = datetime(2026, 12, 8, 10, 41, tzinfo=timezone.utc)

    history = [
        DummyMsg("Сводка первичного скрининга: вопросов 2. Вопросов больше нет.", out=True, dt=t_end),
        DummyMsg("Остались ли у Вас вопросы?", out=False, dt=t_mid),
        DummyMsg("На связи ГигаРекрутер Сбера! Вы готовы начать?", out=False, dt=t_start),
        DummyMsg("Старый диалог, который не должен попасть в экспорт", out=False, dt=t_start),
    ]

    async def fake_get_entity(_target):
        return object()

    async def fake_get_messages(_entity, limit: int = 60):
        return history

    monkeypatch.setattr(tg_mod.client, "get_entity", fake_get_entity)
    monkeypatch.setattr(tg_mod.client, "get_messages", fake_get_messages)

    class DummyEvent:
        async def reply(self, text: str) -> None:
            replies.append(text)

    await tg_mod.on_export_battle_log_command(DummyEvent())

    start_local = t_start.astimezone()
    end_local = t_end.astimezone()
    expected_name = f"chat_{start_local:%Y-%m-%d}_{start_local:%H.%M}-{end_local:%H.%M}.md"

    exported_file = tmp_path / "logs" / expected_name
    assert exported_file.exists()
    content = exported_file.read_text(encoding="utf-8")
    assert "На связи ГигаРекрутер Сбера!" in content
    assert "Сводка первичного скрининга:" in content
    assert "Старый диалог" not in content
    assert len(replies) == 1
    assert "3 сообщ." in replies[0]
    assert expected_name in replies[0]


@pytest.mark.asyncio
async def test_handle_bot_message_sends_audit_pair_and_autoexports(monkeypatch):
    events_order: list[str] = []

    async def fast_sleep(_delay: float) -> None:
        return None

    async def fake_typing(_chat_id: int, _duration: float) -> None:
        return None

    async def fake_process(text: str, chat_id: int | None = None) -> dict:
        return {
            "intent": QuestionIntent.CLOSING_AUDIT,
            "draft_reply": "Вопросов больше нет, всего доброго.",
            "audit_reply": "Сводка первичного скрининга:\n- Всего вопросов от HR-бота: 3.",
            "session_closed": True,
        }

    async def fake_send_message(target, text: str, **kwargs) -> None:
        events_order.append(f"audit:{target}:{text}")

    async def fake_export(entity) -> tuple[str, int]:
        events_order.append("export")
        return "chat_test.md", 4

    monkeypatch.setattr(tg_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(tg_mod, "_simulate_human_typing", fake_typing)
    monkeypatch.setattr(tg_mod.session_manager, "process_bot_message", fake_process)
    monkeypatch.setattr(tg_mod, "AUTO_SEND", True)
    monkeypatch.setattr(tg_mod.client, "send_message", fake_send_message)
    monkeypatch.setattr(tg_mod, "export_battle_log", fake_export)

    class DummyMessage:
        raw_text = "Не могу подсказать."
        buttons = None
        chat = None

        async def respond(self, text: str, **kwargs) -> None:
            events_order.append(f"reply:{text}")

    await tg_mod._handle_bot_message(DummyMessage(), chat_id=12345)
    assert len(events_order) == 3
    assert events_order[0].startswith("reply:Вопросов больше нет")
    assert events_order[1].startswith("audit:12345:Сводка первичного скрининга:")
    assert events_order[2] == "export"
    
@pytest.mark.asyncio
async def test_full_screening_chain_to_pair_close_export_and_menu_ignore(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tg_mod, "AUTO_SEND", True)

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

    async def fake_typing(_chat_id: int, _duration: float) -> None:
        return None

    monkeypatch.setattr(manager, "get_vacancy_context", no_vacancy)
    monkeypatch.setattr(tg_mod, "session_manager", manager)
    monkeypatch.setattr(tg_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(tg_mod, "_simulate_human_typing", fake_typing)

    chat_id = 777001
    transcript: list[tuple[bool, str]] = []

    class FakeMsg:
        def __init__(self, raw_text: str, out: bool = False) -> None:
            self.raw_text = raw_text
            self.out = out
            self.buttons = None
            self.chat = None
            self.date = None

        async def respond(self, text: str, **kwargs) -> None:
            transcript.append((True, text))

    async def fake_send_message(target, text: str, **kwargs) -> None:
        if target == chat_id:
            transcript.append((True, text))

    async def fake_get_messages(_entity, limit: int = 60) -> list[FakeMsg]:
        return [FakeMsg(t, out=is_out) for is_out, t in reversed(transcript)]

    monkeypatch.setattr(tg_mod.client, "send_message", fake_send_message)
    monkeypatch.setattr(tg_mod.client, "get_messages", fake_get_messages)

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
        transcript.append((False, step_text))
        await tg_mod._handle_bot_message(FakeMsg(step_text, out=False), chat_id=chat_id)

    outgoing = [text for is_out, text in transcript if is_out]
    assert len(outgoing) == 6
    assert "Всего вопросов от HR-бота: 1." in outgoing[-1]
    assert "Сводка первичного скрининга:" in outgoing[-1]
    assert "Вопросов больше нет" not in outgoing[-1]

    exported = tmp_path / "logs" / "chat_export.md"
    assert exported.exists()
    exported_text = exported.read_text(encoding="utf-8")
    assert "На связи ГигаРекрутер Сбера" in exported_text
    assert "Сводка первичного скрининга:" in exported_text
    assert "Вы откликались на несколько вакансий" not in exported_text
    assert chat_id not in tg_mod._watchdog_tasks


@pytest.mark.asyncio
async def test_watchdog_ping_sends_configured_message_once(monkeypatch):
    sent: list[tuple[int, str]] = []
    tg_mod._pinged_turn.clear()
    tg_mod._watchdog_tasks.clear()

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(tg_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(tg_mod, "WATCHDOG_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(tg_mod, "_get_prompt_text", lambda *_args: "Вы ещё на связи?")

    class DummyAction:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    monkeypatch.setattr(tg_mod.client, "action", lambda *_args: DummyAction())

    async def fake_send(chat_id: int, text: str, **_kwargs):
        sent.append((chat_id, text))

    monkeypatch.setattr(tg_mod.client, "send_message", fake_send)

    await tg_mod._watchdog_ping(777)
    await tg_mod._watchdog_ping(777)

    assert sent == [(777, "Вы ещё на связи?")]
    tg_mod._pinged_turn.clear()


@pytest.mark.asyncio
async def test_cancel_watchdog_stops_pending_ping():
    tg_mod._watchdog_tasks.clear()
    task = asyncio.create_task(asyncio.sleep(10))
    tg_mod._watchdog_tasks[888] = task

    tg_mod._cancel_watchdog(888)
    await asyncio.sleep(0)

    assert task.cancelled()
    assert 888 not in tg_mod._watchdog_tasks


@pytest.mark.asyncio
async def test_paws_command_toggles_mode(monkeypatch):
    monkeypatch.setenv("GREEDY_PAWS_MODE", "true")
    replies: list[str] = []

    class DummyEvent:
        async def reply(self, text: str):
            replies.append(text)

    await tg_mod.on_toggle_paws_command(DummyEvent())
    assert "ВЫКЛЮЧЕН" in replies[-1]
    assert tg_mod.os.getenv("GREEDY_PAWS_MODE") == "false"

    await tg_mod.on_toggle_paws_command(DummyEvent())
    assert "ВКЛЮЧЁН" in replies[-1]
    assert tg_mod.os.getenv("GREEDY_PAWS_MODE") == "true"
