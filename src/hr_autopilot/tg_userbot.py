import asyncio
import os
import random
from dotenv import load_dotenv
from telethon import TelegramClient, events
from hr_autopilot.dialog_service import ScreeningSessionManager, estimate_human_delays
from hr_autopilot.schemas import QuestionIntent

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
    has_scale = any(t.startswith("1") for t in flat_texts) and any(t.startswith("5") for t in flat_texts)
    if not has_scale:
        return False

    for r_idx, row in enumerate(buttons):
        for c_idx, btn in enumerate(row):
            btn_text = (btn.text or "").strip()
            if btn_text == "2" or btn_text.startswith("2 ") or btn_text.startswith("2⭐"):
                await asyncio.sleep(random.uniform(1.5, 3.0))
                await message.click(r_idx, c_idx)
                return True
    return False


@client.on(events.NewMessage(from_users=TARGET_BOT))
async def on_hr_bot_message(event: events.NewMessage.Event) -> None:
    text = (event.raw_text or "").strip()
    chat_id = event.chat_id
    if not text or chat_id is None:
        return

    print(f"\n📩 [Входящий от @{TARGET_BOT}]: {text}")

    if await _try_rate_bot_message(event.message):
        print(f"⭐ [Автооценка]: поставлена оценка '2' в чате {chat_id}")

    result = await session_manager.process_bot_message(text, chat_id=chat_id)
    reply = result["draft_reply"].strip()

    if result["intent"] == QuestionIntent.IGNORE or not reply:
        print(f"⏭ [Игнор технической заглушки] Intent={result['intent'].value}")
        return

    print(f"🧠 [Intent: {result['intent'].value}] Сгенерирован ответ ({len(reply)} симв.)")

    if AUTO_SEND:
        read_delay, typing_delay = estimate_human_delays(len(text), len(reply))
        print(f"⏳ [Имитация человека] Чтение: {read_delay}с, набор текста: {typing_delay}с...")
        await asyncio.sleep(read_delay)
        await _simulate_human_typing(chat_id, typing_delay)
        await event.respond(reply, link_preview=False)
        print(f"🚀 [Отправлено в чат]: {reply}")
    else:
        await client.send_message(
            "me",
            f"🤖 **Вопрос HR-бота ({result['intent'].value}):**\n{text}\n\n✅ **Готовый ответ:**\n`{reply}`",
            link_preview=False,
        )
        print("📌 [Черновик отправлен в Избранное]")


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


if __name__ == "__main__":
    print(f"🤖 HR-Bot Autopilot запущен (TARGET=@{TARGET_BOT}, AUTO_SEND={AUTO_SEND})...")
    client.start()
    client.run_until_disconnected()
