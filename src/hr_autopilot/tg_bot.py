import asyncio
import os
import random
from dotenv import load_dotenv
from telethon import TelegramClient, events
from hr_autopilot.dialog_service import (
    ScreeningSessionManager,
    estimate_human_delays,
    write_battle_log,
    enable_console_log,
)
from hr_autopilot.graph import _get_prompt_text
from hr_autopilot.schemas import QuestionIntent
from hr_autopilot.dictionary import NEW_VACANCY_PATTERN

load_dotenv()

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
TARGET_BOT = os.getenv("HR_BOT_USERNAME", "Giga_recruiter_bot")
AUTO_SEND = os.getenv("AUTO_SEND", "false").lower() == "true"
WATCHDOG_TIMEOUT_SECONDS = float(os.getenv("BOT_WATCHDOG_SECONDS", "300"))

client = TelegramClient("hr_autopilot_session", API_ID, API_HASH)
session_manager = ScreeningSessionManager()
_chat_locks: dict[int, asyncio.Lock] = {}
_watchdog_tasks: dict[int, asyncio.Task] = {}
_pinged_turn: set[int] = set()


async def _simulate_human_typing(chat_id: int, duration: float) -> None:
    remaining = duration
    while remaining > 0:
        chunk = min(4.5, remaining)
        async with client.action(chat_id, "typing"):
            await asyncio.sleep(chunk)
        remaining -= chunk


async def _try_rate_bot_message(message, chat_id: int) -> str | None:
    buttons = getattr(message, "buttons", None)
    if not buttons:
        return None

    flat_texts = [(btn.text or "").strip() for row in buttons for btn in row]
    has_digit_scale = any(t.startswith("1") for t in flat_texts) and any(t.startswith("5") for t in flat_texts)
    has_star_scale = len(flat_texts) >= 5 and all(("★" in t or "⭐" in t) for t in flat_texts[:5])
    if not (has_digit_scale or has_star_scale):
        return None

    target_stars = session_manager.compute_bot_rating(chat_id)
    target_str = str(target_stars)

    for row_idx, row in enumerate(buttons):
        for col_idx, btn in enumerate(row):
            btn_text = (btn.text or "").strip()
            star_count = btn_text.count("★") + btn_text.count("⭐")
            if (
                btn_text == target_str
                or btn_text.startswith(f"{target_str} ")
                or btn_text.startswith(f"{target_str}⭐")
                or star_count == target_stars
            ):
                await asyncio.sleep(random.uniform(1.8, 3.2))
                try:
                    await client.send_read_acknowledge(chat_id, message)
                    answer = await message.click(row_idx, col_idx)
                    note = getattr(answer, "message", None) or "ok"
                    return f"нажата кнопка {btn_text!r} ({note})"
                except Exception as exc:
                    return f"ошибка клика по {btn_text!r}: {type(exc).__name__}: {exc}"

    return None


def _cancel_watchdog(chat_id: int) -> None:
    task = _watchdog_tasks.pop(chat_id, None)
    if task and not task.done():
        task.cancel()


async def _watchdog_ping(chat_id: int) -> None:
    try:
        await asyncio.sleep(WATCHDOG_TIMEOUT_SECONDS)
        if chat_id in _pinged_turn:
            return
        async with _chat_locks.setdefault(chat_id, asyncio.Lock()):
            _pinged_turn.add(chat_id)
            ping_text = _get_prompt_text("watchdog_ping", "Ау?")
            async with client.action(chat_id, "typing"):
                await asyncio.sleep(3)
            await client.send_message(chat_id, ping_text, link_preview=False)
            print(f"⏰ [Watchdog 5m] Отправлен пинг в чат {chat_id}: {ping_text}")
    except asyncio.CancelledError:
        return
    except Exception as exc:
        print(f"[WATCHDOG ERROR]: {type(exc).__name__}: {exc}")


async def _handle_bot_message(message, chat_id: int) -> None:
    text = (message.raw_text or "").strip()
    if not text:
        return

    async with _chat_locks.setdefault(chat_id, asyncio.Lock()):
        _cancel_watchdog(chat_id)
        _pinged_turn.discard(chat_id)
        print(f"\n📩 [Входящий от @{TARGET_BOT}]: {text}")

        rate_status = await _try_rate_bot_message(message, chat_id)
        if rate_status:
            print(f"⭐ [Автооценка] чат {chat_id}: {rate_status}")

        result = await session_manager.process_bot_message(text, chat_id=chat_id)
        reply = result["draft_reply"].strip()

        if result["intent"] == QuestionIntent.IGNORE or not reply:
            print(f"⏭ [Игнор технической заглушки] Intent={result['intent'].value}")
            return

        print(f"🧠 [Intent: {result['intent'].value}] Сгенерирован ответ ({len(reply)} симв.)")

        audit_reply = (result.get("audit_reply") or "").strip()

        if AUTO_SEND:
            read_delay, typing_delay = estimate_human_delays(len(text), len(reply))
            print(f"⏳ [Имитация человека] Чтение: {read_delay}с, набор текста: {typing_delay}с...")
            await asyncio.sleep(read_delay)
            await client.send_read_acknowledge(chat_id, message)
            await _simulate_human_typing(chat_id, typing_delay)
            await message.respond(reply, link_preview=False)
            print(f"🚀 [Отправлено в чат]: {reply}")

            if audit_reply:
                await asyncio.sleep(0.25)
                await client.send_message(chat_id, audit_reply, link_preview=False)
                print(f"📋 [Сводка отправлена вторым сообщением]: {audit_reply}")
                await asyncio.sleep(0.3)
        else:
            draft_body = f"🤖 **Вопрос HR-бота ({result['intent'].value}):**\n{text}\n\n✅ **Готовый ответ:**\n`{reply}`"
            if audit_reply:
                draft_body += f"\n\n📋 **Сводка (вторым сообщением):**\n`{audit_reply}`"
            await client.send_message("me", draft_body, link_preview=False)
            print("📌 [Черновик отправлен в Избранное]")

        if result.get("session_closed"):
            exported_file, count = await export_battle_log(message.chat or chat_id)
            print(f"💾 [Автоэкспорт завершённой сессии]: {exported_file} ({count} сообщ.)")
            _pinged_turn.discard(chat_id)
            _chat_locks.pop(chat_id, None)

        if AUTO_SEND and not result.get("session_closed") and WATCHDOG_TIMEOUT_SECONDS > 0:
            _watchdog_tasks[chat_id] = asyncio.create_task(_watchdog_ping(chat_id))


async def export_battle_log(entity) -> tuple[str, int]:
    messages = await client.get_messages(entity, limit=60)

    session_messages = []
    for m in messages:
        text = (m.raw_text or "").strip()
        if not text:
            continue
        session_messages.append(m)
        if not m.out and NEW_VACANCY_PATTERN.search(text):
            break

    chronological = list(reversed(session_messages))
    first_dt = getattr(chronological[0], "date", None) if chronological else None
    last_dt = getattr(chronological[-1], "date", None) if chronological else None

    if first_dt and last_dt:
        start_local = first_dt.astimezone()
        end_local = last_dt.astimezone()
        filename = (
            f"chat_{start_local:%Y-%m-%d}_"
            f"{start_local:%H.%M}-{end_local:%H.%M}.md"
        )
    else:
        filename = "chat_export.md"

    write_battle_log(
        filename,
        [(bool(m.out), (m.raw_text or "").strip()) for m in chronological],
    )
    return filename, len(chronological)


@client.on(events.NewMessage(from_users=TARGET_BOT))
async def on_hr_bot_message(event: events.NewMessage.Event) -> None:
    if event.chat_id is not None:
        await _handle_bot_message(event.message, event.chat_id)


@client.on(events.NewMessage(chats="me", pattern=r"^/last\b"))
async def on_process_last_message_command(event: events.NewMessage.Event) -> None:
    entity = await client.get_entity(TARGET_BOT)
    messages = await client.get_messages(entity, limit=5)
    last_bot_msg = next((m for m in messages if not m.out and (m.raw_text or "").strip()), None)
    if not last_bot_msg:
        await event.reply(f"⚠️ Не нашла входящих сообщений от @{TARGET_BOT}.")
        return
    await event.reply(f"▶️ Подхватываю последнее сообщение от @{TARGET_BOT}...")
    await _handle_bot_message(last_bot_msg, entity.id)


@client.on(events.NewMessage(chats="me", pattern=r"^/refresh\b"))
async def on_refresh_portfolio_command(event: events.NewMessage.Event) -> None:
    session_manager.invalidate_portfolio_cache()
    works = await session_manager.get_portfolio_works(force_refresh=True)
    titles = ", ".join(w.title for w in works) or "пусто"
    await event.reply(f"🔄 Кэш портфолио обновлён ({len(works)} работ): {titles}")


@client.on(events.NewMessage(chats="me", pattern=r"^/reset\b"))
async def on_reset_session_command(event: events.NewMessage.Event) -> None:
    entity = await client.get_entity(TARGET_BOT)
    session_manager.reset_dialog_memory(entity.id)
    session_manager.invalidate_portfolio_cache()
    _cancel_watchdog(entity.id)
    _pinged_turn.discard(entity.id)
    await event.reply(f"🧹 Память диалога и кэш для @{TARGET_BOT} полностью сброшены.")


@client.on(events.NewMessage(chats="me", pattern=r"^/export\b"))
async def on_export_battle_log_command(event: events.NewMessage.Event) -> None:
    entity = await client.get_entity(TARGET_BOT)
    filename, count = await export_battle_log(entity)

    await event.reply(
        f"📜 Последний диалог ({count} сообщ., от «На связи ГигаРекрутер Сбера») "
        f"сохранён в `logs/{filename}`!"
    )


@client.on(events.NewMessage(chats="me", pattern=r"^/paws\b"))
async def on_toggle_paws_command(event: events.NewMessage.Event) -> None:
    _, status_text = session_manager.toggle_greedy_paws()
    print(f"⚙️ [Команда /paws]: {status_text}")
    await event.reply(status_text)


async def _main() -> None:
    enable_console_log("console_tg")
    print(f"🤖 HR-Bot Autopilot запущен (TARGET=@{TARGET_BOT}, AUTO_SEND={AUTO_SEND})...")
    try:
        while True:
            try:
                if not client.is_connected():
                    await client.start()
                await client.run_until_disconnected()
                break
            except (ConnectionError, OSError) as exc:
                print(f"⚠️ [Сеть] Потеряно соединение с Telegram ({type(exc).__name__}: {exc}). Повтор через 15с...")
                await asyncio.sleep(15)
    finally:
        if client.is_connected():
            await client.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        print("\n🛑 HR-Bot Autopilot остановлен пользователем.")
