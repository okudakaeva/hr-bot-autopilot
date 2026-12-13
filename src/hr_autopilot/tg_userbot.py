import asyncio
import os
import random
from dotenv import load_dotenv
from pathlib import Path
from telethon import TelegramClient, events
from hr_autopilot.dialog_service import ScreeningSessionManager, estimate_human_delays
from hr_autopilot.schemas import QuestionIntent
from hr_autopilot.dictionary import NEW_VACANCY_PATTERN

load_dotenv()

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
TARGET_BOT = os.getenv("HR_BOT_USERNAME", "Giga_recruiter_bot")
AUTO_SEND = os.getenv("AUTO_SEND", "false").lower() == "true"

client = TelegramClient("hr_autopilot_session", API_ID, API_HASH)
session_manager = ScreeningSessionManager()


async def _simulate_human_typing(chat_id: int, duration: float) -> None:
    remaining = duration
    while remaining > 0:
        chunk = min(4.5, remaining)
        async with client.action(chat_id, "typing"):
            await asyncio.sleep(chunk)
        remaining -= chunk


async def _try_rate_bot_message(message) -> bool:
    buttons = getattr(message, "buttons", None)
    if not buttons:
        return False

    flat_texts = [(btn.text or "").strip() for row in buttons for btn in row]
    has_digit_scale = any(t.startswith("1") for t in flat_texts) and any(t.startswith("5") for t in flat_texts)
    has_star_scale = len(flat_texts) >= 5 and all(("★" in t or "⭐" in t) for t in flat_texts[:5])
    if not (has_digit_scale or has_star_scale):
        return False

    for r_idx, row in enumerate(buttons):
        for c_idx, btn in enumerate(row):
            btn_text = (btn.text or "").strip()
            star_count = btn_text.count("★") + btn_text.count("⭐")
            if btn_text == "2" or btn_text.startswith("2 ") or btn_text.startswith("2⭐") or star_count == 2:
                await asyncio.sleep(random.uniform(1.5, 3.0))
                await message.click(r_idx, c_idx)
                return True
    return False


async def _handle_bot_message(message, chat_id: int) -> None:
    text = (message.raw_text or "").strip()
    if not text:
        return

    print(f"\n📩 [Входящий от @{TARGET_BOT}]: {text}")

    if await _try_rate_bot_message(message):
        print(f"⭐ [Автооценка]: поставлена оценка '2' в чате {chat_id}")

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

    lines: list[str] = [f"## 🎭 Боевой лог скрининга ({filename})\n"]
    for m in chronological:
        text = (m.raw_text or "").strip()
        author = "🦾 HR-Bot Autopilot (GigaChat):" if m.out else "🤖 ГигаРекрутер:"
        quoted = "\n".join(f"> {line}" for line in text.splitlines())
        lines.append(f"> **{author}**\n{quoted}\n\n---\n")

    Path(filename).write_text("\n".join(lines), encoding="utf-8")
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
    await event.reply(f"🧹 Память диалога и кэш для @{TARGET_BOT} полностью сброшены.")


@client.on(events.NewMessage(chats="me", pattern=r"^/export\b"))
async def on_export_battle_log_command(event: events.NewMessage.Event) -> None:
    entity = await client.get_entity(TARGET_BOT)
    filename, count = await export_battle_log(entity)

    await event.reply(
        f"📜 Последний диалог ({count} сообщ., от «На связи ГигаРекрутер Сбера») "
        f"сохранён в `{filename}`!"
    )


async def _main() -> None:
    print(f"🤖 HR-Bot Autopilot запущен (TARGET=@{TARGET_BOT}, AUTO_SEND={AUTO_SEND})...")
    await client.start()
    try:
        await client.run_until_disconnected()
    finally:
        await client.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        print("\n🛑 HR-Bot Autopilot остановлен пользователем.")
