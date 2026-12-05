import asyncio
import os
import random
import httpx
from dotenv import load_dotenv
from hr_autopilot.graph import build_screening_graph, load_profile
from hr_autopilot.schemas import QuestionIntent

load_dotenv()

MAX_BOT_TOKEN = os.environ["MAX_BOT_TOKEN"]
MAX_API_BASE = os.getenv("MAX_API_BASE", "https://platform-api2.max.ru")

MIN_CPS = 5.5
MAX_CPS = 7.0
MAX_TYPING_SECONDS = 28.0

graph = build_screening_graph()
profile = load_profile()


def _estimate_human_delays(question_len: int, reply_len: int) -> tuple[float, float]:
    """Рассчитывает паузу на чтение вопроса и длительность набора ответа."""
    read_delay = min(6.0, max(1.8, question_len / 45.0)) + random.uniform(0.5, 1.5)
    cps = random.uniform(MIN_CPS, MAX_CPS)
    typing_delay = min(MAX_TYPING_SECONDS, max(2.5, reply_len / cps))
    return round(read_delay, 2), round(typing_delay, 2)


async def _simulate_human_typing(client: httpx.AsyncClient, chat_id: int, duration: float) -> None:
    """Отправляет статус typing_on в чат MAX на протяжении всей длительности набора."""
    remaining = duration
    while remaining > 0:
        chunk = min(4.5, remaining)
        try:
            await client.post(
                f"{MAX_API_BASE}/chats/{chat_id}/actions",
                headers={"Authorization": MAX_BOT_TOKEN},
                json={"action": "typing_on"},
            )
        except Exception:
            pass
        await asyncio.sleep(chunk)
        remaining -= chunk


async def _process_update(client: httpx.AsyncClient, update: dict) -> None:
    if update.get("update_type") != "message_created":
        return

    message = update.get("message", {})
    sender = message.get("sender", {})
    if sender.get("is_bot"):
        return

    text = (message.get("body", {}).get("text") or "").strip()
    chat_id = message.get("recipient", {}).get("chat_id")
    if not text or not chat_id:
        return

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

    read_delay, typing_delay = _estimate_human_delays(len(text), len(reply))
    await asyncio.sleep(read_delay)
    await _simulate_human_typing(client, chat_id, typing_delay)

    await client.post(
        f"{MAX_API_BASE}/messages",
        headers={"Authorization": MAX_BOT_TOKEN},
        params={"chat_id": chat_id},
        json={"text": reply},
    )


async def run_max_polling() -> None:
    marker: int | None = None
    async with httpx.AsyncClient(timeout=40.0, verify=False) as client:
        while True:
            try:
                params: dict[str, int | str] = {"types": "message_created", "timeout": 30}
                if marker is not None:
                    params["marker"] = marker

                resp = await client.get(
                    f"{MAX_API_BASE}/updates",
                    headers={"Authorization": MAX_BOT_TOKEN},
                    params=params,
                )
                resp.raise_for_status()
                payload = resp.json()

                marker = payload.get("marker", marker)
                for upd in payload.get("updates", []):
                    asyncio.create_task(_process_update(client, upd))
            except Exception as exc:
                print(f"[MAX POLLING ERROR]: {type(exc).__name__}: {exc}")
                await asyncio.sleep(3.0)


if __name__ == "__main__":
    asyncio.run(run_max_polling())
