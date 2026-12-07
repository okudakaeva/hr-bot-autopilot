import asyncio
import os
import httpx
from dotenv import load_dotenv
from hr_autopilot.dialog_service import ScreeningSessionManager, estimate_human_delays

load_dotenv()

MAX_BOT_TOKEN = os.environ["MAX_BOT_TOKEN"]
MAX_API_BASE = os.getenv("MAX_API_BASE", "https://platform-api2.max.ru")

session_manager = ScreeningSessionManager()


async def _simulate_human_typing(client: httpx.AsyncClient, chat_id: int, duration: float) -> None:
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
    if message.get("sender", {}).get("is_bot"):
        return

    text = (message.get("body", {}).get("text") or "").strip()
    chat_id = message.get("recipient", {}).get("chat_id")
    if not text or not chat_id:
        return

    result = await session_manager.process_bot_message(text, chat_id=chat_id)
    reply = result["draft_reply"]

    read_delay, typing_delay = estimate_human_delays(len(text), len(reply))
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
