import os
os.environ.setdefault("TG_API_ID", "123456")
os.environ.setdefault("TG_API_HASH", "0123456789abcdef0123456789abcdef")

import pytest
import hr_autopilot.tg_userbot as tg_mod
from hr_autopilot.schemas import QuestionIntent


@pytest.mark.asyncio
async def test_try_rate_bot_message_clicks_two_stars(monkeypatch):
    clicked: list[tuple[int, int]] = []

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(tg_mod.asyncio, "sleep", fast_sleep)

    class DummyButton:
        def __init__(self, text: str):
            self.text = text

    class DummyMessage:
        buttons = [
            [DummyButton("★☆☆☆☆"), DummyButton("★★☆☆☆"), DummyButton("★★★☆☆")],
            [DummyButton("★★★★☆"), DummyButton("★★★★★")],
        ]

        async def click(self, r_idx: int, c_idx: int) -> None:
            clicked.append((r_idx, c_idx))

    rated = await tg_mod._try_rate_bot_message(DummyMessage())
    assert rated is True
    assert clicked == [(0, 1)]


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

    exported_file = tmp_path / expected_name
    assert exported_file.exists()
    content = exported_file.read_text(encoding="utf-8")
    assert "На связи ГигаРекрутер Сбера!" in content
    assert "Сводка первичного скрининга:" in content
    assert "Старый диалог" not in content
    assert len(replies) == 1
    assert "3 сообщ." in replies[0]
    assert expected_name in replies[0]
