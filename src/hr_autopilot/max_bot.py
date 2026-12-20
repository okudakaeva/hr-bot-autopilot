import asyncio
import os
from datetime import datetime
import httpx
from dotenv import load_dotenv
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

MAX_API_BASE = os.getenv("MAX_API_BASE", "https://platform-api2.max.ru")
WATCHDOG_TIMEOUT_SECONDS = float(os.getenv("BOT_WATCHDOG_SECONDS", "300"))

session_manager = ScreeningSessionManager()
_session_logs: dict[int, list[tuple[bool, str]]] = {}
_chat_locks: dict[int, asyncio.Lock] = {}
_watchdog_tasks: dict[int, asyncio.Task] = {}
_pinged_turn: set[int] = set()


def _export_max_battle_log(chat_id: int) -> tuple[str, int]:
    entries = _session_logs.get(chat_id, [])
    ts = datetime.now().astimezone().strftime("%Y-%m-%d_%H.%M")
    filename = f"chat_max_{chat_id}_{ts}.md"
    write_battle_log(filename, entries)
    return filename, len(entries)


def _resolve_ssl_verify() -> bool | str:
    ca_bundle = os.getenv("MAX_SSL_CA_BUNDLE", "").strip()
    if ca_bundle:
        return ca_bundle
    return True


async def _simulate_human_typing(
    client: httpx.AsyncClient,
    token: str,
    chat_id: int,
    duration: float,
) -> None:
    remaining = duration
    while remaining > 0:
        chunk = min(4.5, remaining)
        try:
            await client.post(
                f"{MAX_API_BASE}/chats/{chat_id}/actions",
                headers={"Authorization": token},
                json={"action": "typing_on"},
            )
        except Exception:
            pass
        await asyncio.sleep(chunk)
        remaining -= chunk


def _cancel_watchdog(chat_id: int) -> None:
    task = _watchdog_tasks.pop(chat_id, None)
    if task and not task.done():
        task.cancel()


async def _watchdog_ping(
    client: httpx.AsyncClient,
    token: str,
    chat_id: int,
) -> None:
    try:
        await asyncio.sleep(WATCHDOG_TIMEOUT_SECONDS)
        if chat_id in _pinged_turn:
            return
        async with _chat_locks.setdefault(chat_id, asyncio.Lock()):
            _pinged_turn.add(chat_id)
            ping_text = _get_prompt_text("watchdog_ping", "Ау?")
            await _simulate_human_typing(client, token, chat_id, 3)
            await client.post(
                f"{MAX_API_BASE}/messages",
                headers={"Authorization": token},
                params={"chat_id": chat_id},
                json={"text": ping_text},
            )
            _session_logs.setdefault(chat_id, []).append((True, ping_text))
            print(f"⏰ [MAX Watchdog 5m] Отправлен пинг в чат {chat_id}: {ping_text}")
    except asyncio.CancelledError:
        return
    except Exception as exc:
        print(f"[MAX WATCHDOG ERROR]: {type(exc).__name__}: {exc}")


async def _process_update(client: httpx.AsyncClient, token: str, update: dict) -> None:
    if update.get("update_type") != "message_created":
        return

    message = update.get("message", {})
    if message.get("sender", {}).get("is_bot"):
        return

    text = (message.get("body", {}).get("text") or "").strip()
    chat_id = message.get("recipient", {}).get("chat_id")
    if not text or not chat_id:
        return

    async with _chat_locks.setdefault(chat_id, asyncio.Lock()):
        _cancel_watchdog(chat_id)
        _pinged_turn.discard(chat_id)

        if text.startswith("/reset"):
            session_manager.reset_dialog_memory(chat_id)
            session_manager.invalidate_portfolio_cache()
            _session_logs.pop(chat_id, None)
            _pinged_turn.discard(chat_id)
            await client.post(
                f"{MAX_API_BASE}/messages",
                headers={"Authorization": token},
                params={"chat_id": chat_id},
                json={"text": "🧹 Память диалога и кэш портфолио сброшены."},
            )
            return

        if text.startswith("/refresh"):
            session_manager.invalidate_portfolio_cache()
            works = await session_manager.get_portfolio_works(force_refresh=True)
            titles = ", ".join(w.title for w in works) or "пусто"
            await client.post(
                f"{MAX_API_BASE}/messages",
                headers={"Authorization": token},
                params={"chat_id": chat_id},
                json={"text": f"🔄 Кэш портфолио обновлён ({len(works)} работ): {titles}"},
            )
            return

        if text.startswith("/export"):
            exported_file, count = _export_max_battle_log(chat_id)
            await client.post(
                f"{MAX_API_BASE}/messages",
                headers={"Authorization": token},
                params={"chat_id": chat_id},
                json={"text": f"📜 Лог диалога ({count} сообщ.) сохранён в `logs/{exported_file}`!"},
            )
            return

        if NEW_VACANCY_PATTERN.search(text):
            _session_logs[chat_id] = []

        result = await session_manager.process_bot_message(text, chat_id=chat_id)
        reply = result["draft_reply"].strip()

        if result["intent"] == QuestionIntent.IGNORE or not reply:
            print(f"⏭ [MAX Игнор технической заглушки] Intent={result['intent'].value}")
            return

        history_buf = _session_logs.setdefault(chat_id, [])
        history_buf.append((False, text))

        read_delay, typing_delay = estimate_human_delays(len(text), len(reply))
        print(f"⏳ [MAX Имитация человека] Чтение: {read_delay}с, набор текста: {typing_delay}с...")
        await asyncio.sleep(read_delay)
        await _simulate_human_typing(client, token, chat_id, typing_delay)

        await client.post(
            f"{MAX_API_BASE}/messages",
            headers={"Authorization": token},
            params={"chat_id": chat_id},
            json={"text": reply},
        )
        history_buf.append((True, reply))

        audit_reply = (result.get("audit_reply") or "").strip()
        if audit_reply:
            await asyncio.sleep(0.25)
            await client.post(
                f"{MAX_API_BASE}/messages",
                headers={"Authorization": token},
                params={"chat_id": chat_id},
                json={"text": audit_reply},
            )
            history_buf.append((True, audit_reply))

        if result.get("session_closed"):
            exported_file, count = _export_max_battle_log(chat_id)
            print(f"💾 [MAX Автоэкспорт завершённой сессии]: {exported_file} ({count} сообщ.)")
        elif WATCHDOG_TIMEOUT_SECONDS > 0:
            _watchdog_tasks[chat_id] = asyncio.create_task(_watchdog_ping(client, token, chat_id))


async def run_max_polling() -> None:
    enable_console_log("console_max")
    token = os.environ["MAX_BOT_TOKEN"]
    marker: int | None = None
    print("🤖 MAX Bot Autopilot запущен...")
    async with httpx.AsyncClient(timeout=40.0, verify=_resolve_ssl_verify()) as client:
        while True:
            try:
                params: dict[str, int | str] = {"types": "message_created", "timeout": 30}
                if marker is not None:
                    params["marker"] = marker

                resp = await client.get(
                    f"{MAX_API_BASE}/updates",
                    headers={"Authorization": token},
                    params=params,
                )
                resp.raise_for_status()
                payload = resp.json()

                marker = payload.get("marker", marker)
                for upd in payload.get("updates", []):
                    asyncio.create_task(_process_update(client, token, upd))
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[MAX POLLING ERROR]: {type(exc).__name__}: {exc}")
                await asyncio.sleep(3.0)


if __name__ == "__main__":
    try:
        asyncio.run(run_max_polling())
    except KeyboardInterrupt:
        print("\n🛑 MAX Bot Autopilot остановлен пользователем.")
