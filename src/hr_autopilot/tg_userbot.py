import asyncio
import os
import random
from dotenv import load_dotenv
from telethon import TelegramClient, events
from hr_autopilot.graph import build_screening_graph, load_profile
from hr_autopilot.schemas import QuestionIntent

load_dotenv()

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
TARGET_BOT = os.getenv("HR_BOT_USERNAME", "Giga_recruiter_bot")
AUTO_SEND = os.getenv("AUTO_SEND", "false").lower() == "true"

# Скорость живой печати: ~5.5–7 символов в секунду (330–420 зн./мин)
MIN_CPS = 5.5
MAX_CPS = 7.0
MAX_TYPING_SECONDS = 28.0

client = TelegramClient("hr_autopilot_session", API_ID, API_HASH)
graph = build_screening_graph()
profile = load_profile()


def _estimate_human_delays(question_len: int, reply_len: int) -> tuple[float, float]:
    """Рассчитывает паузу на чтение вопроса и длительность набора ответа."""
    read_delay = min(6.0, max(1.8, question_len / 45.0)) + random.uniform(0.5, 1.5)
    cps = random.uniform(MIN_CPS, MAX_CPS)
    typing_delay = min(MAX_TYPING_SECONDS, max(2.5, reply_len / cps))
    return round(read_delay, 2), round(typing_delay, 2)


async def _simulate_human_typing(chat_id: int, duration: float) -> None:
    """Поддерживает статус 'печатает...' в Telegram на протяжении всей длительности."""
    remaining = duration
    while remaining > 0:
        chunk = min(4.5, remaining)
        async with client.action(chat_id, "typing"):
            await asyncio.sleep(chunk)
        remaining -= chunk


@client.on(events.NewMessage(from_users=TARGET_BOT))
async def on_hr_bot_message(event: events.NewMessage.Event) -> None:
    text = (event.raw_text or "").strip()
    if not text:
        return

    print(f"\n📩 [Входящий от @{TARGET_BOT}]: {text}")

    result = graph.invoke(
        {
            "bot_message": text,
            "vacancy_context": "",
            "profile": profile,
            "intent": QuestionIntent.UNKNOWN,
            "context_facts": [],
            "draft_reply": "",
            "passed_guardrails": False,
            "revision_count": 0,
        }
    )
    reply = result["draft_reply"]
    print(f"🧠 [Intent: {result['intent'].value}] Сгенерирован ответ ({len(reply)} симв.)")

    if AUTO_SEND:
        read_delay, typing_delay = _estimate_human_delays(len(text), len(reply))
        print(f"⏳ [Имитация человека] Чтение: {read_delay}с, набор текста: {typing_delay}с...")
        await asyncio.sleep(read_delay)
        await _simulate_human_typing(event.chat_id, typing_delay)
        await event.respond(reply)
        print(f"🚀 [Отправлено в чат]: {reply}")
    else:
        await client.send_message(
            "me",
            f"🤖 **Вопрос HR-бота ({result['intent'].value}):**\n{text}\n\n✅ **Готовый ответ:**\n`{reply}`",
        )
        print("📌 [Черновик отправлен в Избранное]")


if __name__ == "__main__":
    print(f"🤖 HR-Bot Autopilot запущен (TARGET=@{TARGET_BOT}, AUTO_SEND={AUTO_SEND})...")
    client.start()
    client.run_until_disconnected()
