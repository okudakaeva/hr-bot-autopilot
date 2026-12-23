import os
from collections import OrderedDict
import random
import time
import uuid
from pathlib import Path
from datetime import datetime
import sys
import hr_autopilot.graph as graph_mod
from hr_autopilot.graph import (
    build_screening_graph,
    clear_graph_caches,
    compress_portfolio_facts,
    load_profile,
    is_greedy_paws_enabled,
)
from hr_autopilot.hh_parser import resolve_vacancy_from_message
from hr_autopilot.portfolio_loader import fetch_portfolio_works
from hr_autopilot.schemas import QuestionIntent
import hr_autopilot.dictionary as dict_mod
from hr_autopilot.dictionary import NEW_VACANCY_PATTERN

MIN_CPS = 14.0
MAX_CPS = 21.0
MAX_TYPING_SECONDS = 30.0
DEFAULT_CACHE_MAXSIZE = 512
DEFAULT_CACHE_TTL_SECONDS = 86_400.0


class _TeeStream:
    def __init__(self, primary, log_file) -> None:
        self._primary = primary
        self._log_file = log_file

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._log_file.write(data)
        self._log_file.flush()
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._log_file.flush()


def enable_console_log(prefix: str = "console") -> Path:
    graph_mod.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().astimezone().strftime("%Y-%m-%d_%H.%M.%S")
    log_path = graph_mod.LOGS_DIR / f"{prefix}_{ts}.log"
    log_file = log_path.open("a", encoding="utf-8")
    sys.stdout = _TeeStream(sys.stdout, log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    return log_path


def write_battle_log(filename: str, entries: list[tuple[bool, str]]) -> Path:
    lines: list[str] = [f"## 🎭 Боевой лог скрининга ({filename})\n"]
    for is_out, body in entries:
        author = "🦾 HR-Bot Autopilot (GigaChat):" if is_out else "🤖 ГигаРекрутер:"
        quoted = "\n".join(f"> {line}" for line in body.splitlines())
        lines.append(f"> **{author}**\n{quoted}\n\n---\n")
    graph_mod.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = graph_mod.LOGS_DIR / Path(filename).name
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


class _BoundedTTLCache:
    def __init__(self, maxsize: int = DEFAULT_CACHE_MAXSIZE, ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS) -> None:
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[int, tuple[float, object]] = OrderedDict()

    def get(self, key: int, default=None):
        item = self._store.get(key)
        if item is None:
            return default
        expires_at, value = item
        if time.monotonic() >= expires_at:
            del self._store[key]
            return default
        self._store.move_to_end(key)
        return value

    def __setitem__(self, key: int, value: object) -> None:
        now = time.monotonic()
        if key in self._store:
            del self._store[key]
        elif len(self._store) >= self.maxsize:
            self._purge_expired(now)
            if len(self._store) >= self.maxsize:
                self._store.popitem(last=False)
        self._store[key] = (now + self.ttl_seconds, value)

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._store.items() if now >= exp]
        for k in expired:
            del self._store[k]

    def __len__(self) -> int:
        self._purge_expired(time.monotonic())
        return len(self._store)

    def clear(self) -> None:
        self._store.clear()
        
    def pop(self, key: int) -> None:
        self._store.pop(key, None)



def estimate_human_delays(question_len: int, reply_len: int) -> tuple[float, float]:
    read_delay = min(6.5, max(1.6, question_len / 55.0)) + random.uniform(0.4, 1.8)
    cps = random.uniform(MIN_CPS, MAX_CPS)
    base_typing = reply_len / cps
    hesitation = random.uniform(3.0, 8.5) if random.random() < 0.3 else random.uniform(0.0, 2.0)
    typing_delay = min(MAX_TYPING_SECONDS, max(3.5, base_typing + hesitation))
    return round(read_delay, 2), round(typing_delay, 2)


class ScreeningSessionManager:
    def __init__(
        self,
        max_lookup_attempts: int = 2,
        cache_maxsize: int = DEFAULT_CACHE_MAXSIZE,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self.graph = build_screening_graph()
        self.profile = load_profile()
        self.max_lookup_attempts = max_lookup_attempts
        self._vacancy_cache = _BoundedTTLCache(maxsize=cache_maxsize, ttl_seconds=cache_ttl_seconds)
        self._lookup_attempts = _BoundedTTLCache(maxsize=cache_maxsize, ttl_seconds=cache_ttl_seconds)
        self._portfolio_cache = _BoundedTTLCache(maxsize=4, ttl_seconds=cache_ttl_seconds)
        self._facts_cache = _BoundedTTLCache(maxsize=cache_maxsize, ttl_seconds=cache_ttl_seconds)
        self._last_session_metrics: dict[int, dict] = {}

    async def get_portfolio_works(self, force_refresh: bool = False) -> list:
        if not force_refresh:
            cached = self._portfolio_cache.get(0)
            if cached is not None:
                return cached
        works = await fetch_portfolio_works(self.profile)
        self._portfolio_cache[0] = works
        return works

    async def get_vacancy_context(self, chat_id: int, message_text: str) -> str:
        cached = self._vacancy_cache.get(chat_id)
        if cached:
            return cached

        attempts = self._lookup_attempts.get(chat_id, 0)
        if attempts < self.max_lookup_attempts:
            self._lookup_attempts[chat_id] = attempts + 1
            vac = await resolve_vacancy_from_message(message_text)
            if vac:
                ctx = vac.to_context()
                self._vacancy_cache[chat_id] = ctx
                print(f"📄 [Вакансия загружена]: {vac.title} | {vac.company} (ID {vac.id})")
                return ctx

        return ""

    def reset_dialog_memory(self, chat_id: int) -> None:
        thread_id = f"chat:{chat_id}"
        self._last_session_metrics[chat_id] = {}
        if hasattr(self.graph.checkpointer, "storage"):
            self.graph.checkpointer.storage.pop(thread_id, None)
        if hasattr(self.graph.checkpointer, "writes"):
            for key in [k for k in self.graph.checkpointer.writes if k and k[0] == thread_id]:
                self.graph.checkpointer.writes.pop(key, None)

    async def process_bot_message(
        self,
        bot_message: str,
        chat_id: int | None = None,
        explicit_vacancy_context: str = "",
    ) -> dict:
        if chat_id is not None and NEW_VACANCY_PATTERN.search(bot_message):
            self.reset_dialog_memory(chat_id)
            self._vacancy_cache.pop(chat_id)
            self._lookup_attempts.pop(chat_id)
            self._facts_cache.pop(chat_id)

        vacancy_context = explicit_vacancy_context.strip()
        if not vacancy_context:
            if chat_id is not None:
                vacancy_context = await self.get_vacancy_context(chat_id, bot_message)
            else:
                vac = await resolve_vacancy_from_message(bot_message)
                vacancy_context = vac.to_context() if vac else ""

        effective_vacancy_context = vacancy_context or bot_message.strip()
        portfolio_works = await self.get_portfolio_works()
        compressed_facts = await self.get_compressed_facts(
            chat_id,
            effective_vacancy_context,
            portfolio_works,
        )
        thread_id = f"chat:{chat_id}" if chat_id is not None else f"stateless:{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        res = await self.graph.ainvoke(
            {
                "bot_message": bot_message,
                "vacancy_context": vacancy_context,
                "profile": self.profile,
                "portfolio_works": portfolio_works,
                "compressed_facts": compressed_facts,
                "intent": QuestionIntent.UNKNOWN,
                "context_facts": [],
                "draft_reply": "",
                "audit_reply": "",
                "passed_guardrails": False,
                "guardrail_feedback": "",
                "revision_count": 0,
            },
            config=config,
        )
        if chat_id is not None:
            self._last_session_metrics[chat_id] = {
                "stuffiness_detected": bool(res.get("stuffiness_detected", False)),
                "evasion_count": int(res.get("evasion_count", 0)),
                "total_questions": int(res.get("total_questions", 0)),
            }
        return res

    def invalidate_portfolio_cache(self) -> None:
        self._portfolio_cache.clear()
        self._facts_cache.clear()
        self._vacancy_cache.clear()
        clear_graph_caches()
        dict_mod.clear_dictionary_caches()
        self.profile = load_profile()

    async def get_compressed_facts(
        self,
        chat_id: int | None,
        vacancy_context: str,
        portfolio_works: list,
    ) -> list[str]:
        if not portfolio_works and not vacancy_context.strip():
            return []
        if chat_id is not None:
            cached = self._facts_cache.get(chat_id)
            if cached is not None:
                return cached
        facts = await compress_portfolio_facts(
            profile=self.profile,
            portfolio_works=portfolio_works,
            vacancy_context=vacancy_context,
        )
        if chat_id is not None and facts:
            self._facts_cache[chat_id] = facts
        return facts

    def compute_bot_rating(self, chat_id: int) -> int:
        metrics = self._last_session_metrics.get(chat_id, {})
        stuffiness = bool(metrics.get("stuffiness_detected", False))
        evasion = int(metrics.get("evasion_count", 0))
        total_q = int(metrics.get("total_questions", 0))

        if stuffiness or evasion >= 2 or total_q > 7:
            score = 2
        elif evasion == 1 or total_q >= 6:
            score = 3
        elif total_q >= 3:
            score = 4
        else:
            score = 5

        if not stuffiness and evasion == 0 and score < 5 and random.random() < 0.25:
            score += 1

        return max(2, min(5, score))

    def toggle_greedy_paws(self) -> tuple[bool, str]:
        new_state = not is_greedy_paws_enabled()
        os.environ["GREEDY_PAWS_MODE"] = "true" if new_state else "false"
        status_text = (
            "🐾 Режим «Горящие глаза — загребущие лапки» ВКЛЮЧЁН (сначала деньги, потом вопросы!)."
            if new_state
            else "💼 Режим «Горящие глаза — загребущие лапки» ВЫКЛЮЧЕН (стандартный ответ по вилке)."
        )
        return new_state, status_text

