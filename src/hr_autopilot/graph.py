import difflib
from functools import lru_cache
import json
import os
import random
import re
import asyncio
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import StateGraph, END
from hr_autopilot.dictionary import (
    PROFILE_PATH,
    EXAMPLE_PROFILE_PATH,
    PROMPTS_PATH,
    EXAMPLE_PROMPTS_PATH,
    EVASION_PATTERN,
    CANDIDATE_QUESTION_PATTERNS,
    IGNORE_PATTERN,
    BOT_CLOSING_PATTERN,
    INTENT_PATTERNS,
    KEYBOARD_WHITELIST,
    PROFANITY_PATTERN,
    TYPOGRAPHY_REPLACEMENTS,
    URL_MASK_PATTERN,
    GENITIVE_TRIGGERS,
    ACCUSATIVE_TRIGGERS,
    INSTRUMENTAL_TRIGGERS,
    PREPOSITIONAL_TRIGGERS,
    NEW_VACANCY_PATTERN,
    NON_QUESTION_PROMPT_PATTERN,
    INTERNAL_IDENTIFIER_PATTERN,
    GREEDY_PAWS_PATTERN,
    HR_REMOTE_MENTION_PATTERN,
    HR_OFFICE_ONLY_PATTERN,
    HR_FILLER_STRIP_PATTERN,
    CONTINUE_PING_PATTERN,
    load_slang_dictionary,
    load_tech_stack_pattern,
    get_allowed_latin_tokens,
)
from hr_autopilot.schemas import (
    AgentState, 
    QuestionIntent,
    PortfolioWork
)
from hr_autopilot.portfolio_loader import (
    build_manual_works_from_profile,
    extract_relevant_doc_sections,
    select_relevant_works,
)
from hr_autopilot.resume_loader import load_resumes, resolve_resume_bundle

MIN_REPLY_CHARS = 20
MIN_REPLY_WORDS = 3
MAX_REVISIONS = 2
MAX_REPLY_CHARS = 650
MAX_AUDIT_CHARS = 1600
EVASION_THRESHOLD = 2
MAX_CANDIDATE_QUESTION_ROUNDS = 2
TECH_QUIZ_THRESHOLD = 7
MAX_HISTORY_ENTRIES = 12
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"
DEFAULT_LLM_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
DEFAULT_LLM_MODEL = "GigaChat/GigaChat-4-708B-A41"

load_dotenv()


def is_greedy_paws_enabled() -> bool:
    return os.getenv("GREEDY_PAWS_MODE", "true").strip().lower() in ("1", "true", "yes", "on")


def is_figure_it_out_mode_enabled() -> bool:
    return os.getenv("FIGURE_IT_OUT_ON_SITE_MODE", "true").strip().lower() in ("1", "true", "yes", "on")

def is_donkey_receipt_mode_enabled() -> bool:
    return os.getenv("DONKEY_RECEIPT_MODE", "true").strip().lower() in ("1", "true", "yes", "on")


async def _chat_completion(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
) -> str | None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    client = _get_llm_client(api_key, base_url)
    kwargs: dict = {
        "model": os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 1500,
    }
    if "openrouter" in base_url.lower():
        kwargs["extra_body"] = {"provider": {"sort": "price"}}

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            response = await client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            last_exc = exc
            err_text = f"{type(exc).__name__}: {exc}".lower()
            is_retryable = any(k in err_text for k in ("429", "ratelimit", "timeout", "502", "503", "504", "connection"))
            if not is_retryable or attempt == 2:
                raise
            await asyncio.sleep(2.0 * (attempt + 1))
    if last_exc:
        raise last_exc
    return None


def _write_markdown_log(
    prefix: str,
    title: str,
    sections: list[str],
    with_ms: bool = False,
) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%Y-%m-%d_%H.%M.%S_%f" if with_ms else "%Y-%m-%d_%H.%M.%S"
    ts = datetime.now().astimezone().strftime(fmt)
    if with_ms:
        ts = ts[:-3]
    log_path = LOGS_DIR / f"{prefix}_{ts}.md"
    content = "\n".join([f"# {title} ({ts})", "", *sections, ""])
    log_path.write_text(content, encoding="utf-8")
    return log_path


def _classify_patch(
    intent: QuestionIntent,
    evasion_count: int,
    candidate_question_rounds: int,
    session_closed: bool = False,
) -> dict:
    return {
        "intent": intent,
        "evasion_count": evasion_count,
        "candidate_question_rounds": candidate_question_rounds,
        "session_closed": session_closed,
    }


def _inflect_slang(
    base_word: str,
    prefix_text: str,
    inflections: dict[str, tuple[str, ...]],
) -> str:
    forms = inflections.get(base_word.lower())
    if not forms:
        return base_word
    if PREPOSITIONAL_TRIGGERS.search(prefix_text):
        return forms[4]
    if INSTRUMENTAL_TRIGGERS.search(prefix_text):
        return forms[3]
    if GENITIVE_TRIGGERS.search(prefix_text):
        return forms[1]
    if ACCUSATIVE_TRIGGERS.search(prefix_text):
        return forms[2]
    return forms[0]


def _transliterate_terms(text: str, rare_prob: float | None = None) -> str:
    if rare_prob is None:
        rare_prob = float(os.getenv("HUMANIZE_SLANG_RARE_PROB", "0.35"))

    always_map, rare_map, inflections = load_slang_dictionary()
    urls: list[str] = []

    def _mask_url(match: re.Match[str]) -> str:
        urls.append(match.group(0))
        return f"__URL_TOKEN_{len(urls) - 1}__"

    masked = URL_MASK_PATTERN.sub(_mask_url, text)

    active_rules: list[tuple[str, str]] = list(always_map)
    for term, slang in rare_map:
        if rare_prob >= 1.0 or (rare_prob > 0.0 and random.random() < rare_prob):
            active_rules.append((term, slang))

    for term, slang in active_rules:
        pattern = re.compile(
            rf"(?<![\w/-]){re.escape(term)}(?![\w/-])",
            re.IGNORECASE,
        )

        def _replace_with_case(m: re.Match[str], base: str = slang) -> str:
            prefix = masked[: m.start()]
            return _inflect_slang(base, prefix, inflections)

        masked = pattern.sub(_replace_with_case, masked)

    for idx, original_url in enumerate(urls):
        masked = masked.replace(f"__URL_TOKEN_{idx}__", original_url)

    return masked


def _pluralize_ru(count: int, forms: tuple[str, str, str]) -> str:
    n = abs(count) % 100
    if 11 <= n <= 19:
        return forms[2]
    last = n % 10
    if last == 1:
        return forms[0]
    if 2 <= last <= 4:
        return forms[1]
    return forms[2]


def _build_diagnostic_audit(
    total_questions: int,
    evasion_count: int,
    stuffiness_detected: bool,
    profile: dict | None = None,
    hr_messages: list[str] | None = None,
    vacancy_context: str = "",
) -> str:
    stuffiness_text = _get_prompt_text(
        "stuffiness_diagnosis",
        "ДУШНИЛА ДЕТЕКТЕД: Зафиксирован избыточный допрос на этапе первичного скрининга.",
    )
    evasion_word = _pluralize_ru(evasion_count, ("уклонении", "уклонениях", "уклонениях"))
    question_word = _pluralize_ru(total_questions, ("вопрос", "вопроса", "вопросов"))

    if stuffiness_detected:
        tone = "формально-вежливый допрос с односторонним сбором данных"
        goal_alignment = (
            f"низкое (задано {total_questions} {question_word} при пороге {TECH_QUIZ_THRESHOLD} — "
            "попытка провести экзамен вместо проверки базовых условий на входе)"
        )
    elif evasion_count > 0:
        tone = "уклончиво-шаблонный, без конкретики по условиям"
        goal_alignment = (
            f"низкое (задано {total_questions} {question_word} со стороны бота при "
            f"{evasion_count} {evasion_word} от встречных вопросов кандидата)"
        )
    else:
        tone = "деловой, но асимметричный по раскрытию условий"
        goal_alignment = f"частичное (задано {total_questions} {question_word} на первичном этапе)"

    conclusion_text = _get_prompt_text(
        "audit_conclusion",
        (
            "Вывод: налицо односторонняя асимметрия — от кандидата требуют раскрыть опыт на входе, "
            "но достоверные сведения об условиях, процессах и нагрузке не предоставлены."
        ),
    )
    lines = [
        "Сводка первичного скрининга:",
        f"- Всего вопросов от HR-бота: {total_questions}.",
        f"- Тон диалога: {tone}.",
        f"- Соответствие целям первичного отбора: {goal_alignment}.",
        conclusion_text,
    ]
    if stuffiness_detected:
        lines.append(f"- {stuffiness_text}")

    if is_donkey_receipt_mode_enabled() and profile:
        receipt_text, extra_total = build_donkey_receipt(
            profile=profile,
            hr_messages=hr_messages or [],
            vacancy_context=vacancy_context,
        )
        if extra_total > 0 and receipt_text:
            lines.append(receipt_text)
        else:
            salary_net = str(profile.get("salary_expectation_net", "")).strip()
            if salary_net:
                lines.append(f"- Ожидания кандидата на руки: {salary_net}.")

    return "\n".join(lines)


@lru_cache(maxsize=4)
def _read_json_cached(resolved_path: Path) -> dict:
    with resolved_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_prompts(path: Path | None = None) -> dict:
    target = path or (PROMPTS_PATH if PROMPTS_PATH.exists() else EXAMPLE_PROMPTS_PATH)
    return _read_json_cached(target.resolve())


def _get_prompt_text(key: str, default: str = "", prompts: dict | None = None) -> str:
    data = prompts if prompts is not None else load_prompts()
    fallbacks = data.get("fallbacks", {})
    val = fallbacks.get(key) or data.get(key) or default
    return str(val).strip()


def _get_prompt_list(key: str, default: tuple[str, ...], prompts: dict | None = None) -> tuple[str, ...]:
    data = prompts if prompts is not None else load_prompts()
    fallbacks = data.get("fallbacks", {})
    raw = fallbacks.get(key) or data.get(key)
    if isinstance(raw, list):
        cleaned = tuple(str(item).strip() for item in raw if str(item).strip())
        if cleaned:
            return cleaned
    return default


def load_profile(path: Path | None = None) -> dict:
    target = path or (PROFILE_PATH if PROFILE_PATH.exists() else EXAMPLE_PROFILE_PATH)
    return _read_json_cached(target.resolve())


@lru_cache(maxsize=2)
def _get_llm_client(api_key: str, base_url: str) -> AsyncOpenAI:
    return AsyncOpenAI(api_key=api_key, base_url=base_url)


async def _generate_with_llm(
    bot_message: str,
    facts: list[str],
    system_prompt: str,
    is_retry: bool,
    vacancy_context: str = "",
    guardrail_feedback: str = "",
    dialog_history: list[str] | None = None,
) -> str | None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return None

    retry_hint = ""
    if is_retry:
        reason = guardrail_feedback or "Сократи ответ до 2 коротких предложений без воды."
        retry_hint = f" ВНИМАНИЕ (повторная генерация): {reason}"

    vac_block = f"Данные вакансии с hh.ru:\n{vacancy_context}\n\n" if vacancy_context else ""
    history_block = ""
    if dialog_history:
        recent = "\n".join(dialog_history[-6:])
        history_block = (
            "История предыдущих реплик в этом чате (запрещено повторять дословно уже озвученные аргументы, "
            "проекты и зачины фраз вроде «Прямого опыта ... у меня нет»):\n"
            f"{recent}\n\n"
        )

    link_hint = _get_prompt_text(
        "link_usage_hint",
        (
            "Вставляй ссылку на релевантную работу или кейс из портфолио только когда она прямо подтверждает "
            "ответ по существу (не чаще чем через ход, и не на короткие отбивки); "
            "если эта работа уже упоминалась в последних ответах, выбери другой кейс из списка фактов. "
            "Вставляй только прямой URL (https://...), без markdown-скобок [текст](url)."
        ),
    ).strip()


    user_prompt = (
        f"{vac_block}"
        f"{history_block}"
        f"Вопрос HR-бота: {bot_message}\n"
        f"Подтверждённые факты кандидата: {json.dumps(facts, ensure_ascii=False)}\n"
        f"{link_hint}"
        f"Сформулируй ответ кандидата.{retry_hint}"
    )

    dump_draft_prompt_log(system_prompt, user_prompt, is_retry=is_retry)

    return await _chat_completion(system_prompt, user_prompt, temperature=0.35)


def dump_profile_extract_log(
    profile: dict,
    extract_prompt: str,
    user_payload: str,
    vacancy_context: str = "",
) -> Path:
    return _write_markdown_log(
        "profile_extract",
        "Лог экстракта профиля",
        [
            "## 1. Входной объект `profile`",
            "```json",
            json.dumps(profile, ensure_ascii=False, indent=2),
            "```",
            "",
            "## 2. Контекст вакансии",
            "```text",
            vacancy_context or "(пусто)",
            "```",
            "",
            "## 3. System prompt (`extract_prompt`)",
            "```text",
            extract_prompt,
            "```",
            "",
            "## 4. User prompt (`user_payload`)",
            "```text",
            user_payload,
            "```",
        ],
    )


def dump_profile_final_log(
    raw_response: str,
    extracted_facts: list[str],
    vacancy_context: str = "",
) -> Path:
    return _write_markdown_log(
        "profile_final",
        "Итог экстракции профиля",
        [
            "## 1. Контекст вакансии",
            "```text",
            vacancy_context or "(пусто)",
            "```",
            "",
            "## 2. Сырой ответ модели",
            "```text",
            raw_response or "(пусто)",
            "```",
            "",
            "## 3. Разобранные факты (`extracted_facts`)",
            "```json",
            json.dumps(extracted_facts, ensure_ascii=False, indent=2),
            "```",
        ],
    )


def dump_draft_prompt_log(
    system_prompt: str,
    user_prompt: str,
    is_retry: bool = False,
) -> Path:
    return _write_markdown_log(
        "draft_prompt",
        "Итоговый промпт генерации ответа",
        [
            f"- Повторная генерация (`is_retry`): `{is_retry}`",
            "",
            "## 1. System prompt (`system_prompt`)",
            "```text",
            system_prompt,
            "```",
            "",
            "## 2. User prompt (`user_prompt`)",
            "```text",
            user_prompt,
            "```",
        ],
        with_ms=True,
    )


def _collect_allowed_urls(profile: dict) -> tuple[str, set[str]]:
    fallback_url = str(profile.get("portfolio_profile", "")).strip()
    allowed: set[str] = set()
    if fallback_url:
        allowed.add(fallback_url.rstrip("/").lower())
    for raw_val in profile.get("portfolio_links", {}).values():
        for match in URL_MASK_PATTERN.findall(str(raw_val)):
            allowed.add(match.rstrip(").,;/").lower())
    return fallback_url, allowed

def _extract_target_role_from_mask(mask_text: str, mask_key: str, vacancy_context: str = "") -> str:
    match = re.search(
        r"Желаемая должность(?:\s+и\s+зарплата)?\s*\n+([^\n]+)",
        mask_text,
        flags=re.IGNORECASE,
    )
    if match:
        role_line = match.group(1).strip()
        if role_line:
            return role_line

    if mask_key and mask_key != "default":
        return mask_key.replace("_", " ").strip()

    first_vac_line = next((line.strip() for line in vacancy_context.splitlines() if line.strip()), "")
    if first_vac_line:
        return first_vac_line[:120]

    return "целевой позиции из резюме"

async def compress_portfolio_facts(
    profile: dict,
    portfolio_works: list[PortfolioWork],
    vacancy_context: str = "",
) -> list[str]:
    api_key = os.getenv("LLM_API_KEY", "").strip()

    if not api_key:
        return []

    resumes = await asyncio.to_thread(load_resumes)
    bundle = await asyncio.to_thread(
        resolve_resume_bundle,
        resumes,
        vacancy_context=vacancy_context,
    )

    selected = select_relevant_works(
        portfolio_works,
        vacancy_context=vacancy_context,
        limit=6,
    )
    chunks: list[str] = []
    for work in selected:
        header = work.to_fact(include_details=False)
        cleaned_sections = extract_relevant_doc_sections(
            work.details,
            query=vacancy_context,
            max_sections=2,
        )
        block = f"{header}\n{cleaned_sections}" if cleaned_sections else header
        chunks.append(block[:1200])

    raw_works = "\n\n".join(chunks)
    if (
        not raw_works.strip()
        and not bundle.active_mask_text.strip()
        and not bundle.master_text.strip()
        and not vacancy_context.strip()
    ):
        return []

    target_role = _extract_target_role_from_mask(
        bundle.active_mask_text,
        bundle.active_mask_key,
        vacancy_context=vacancy_context,
    )
    raw_inventory_prompt = _get_prompt_text(
        "inventory_prompt",
        (
            "Шаг 1 (полная инвентаризация без количественного лимита): выпиши все подтверждённые "
            "навыки, методологии, сертификаты и проекты/кейсы кандидата из предоставленных материалов "
            f"для целевой роли {target_role}. "
            "ПДн, имя, контакты, город и срок опыта бери СТРОГО из активного резюме-маски; из мастер-резюме "
            "добирай только недостающие профессиональные факты и кейсы, игнорируя ПДн шапки, личные вставки "
            "и детали трудовых споров. Не выдумывай факты и сохраняй точные URL каждой работы."
        ),
    )
    inventory_prompt = f"{raw_inventory_prompt.rstrip()} Целевая роль: {target_role}."
    inventory_payload = (
        f"Активное резюме-маска ({bundle.active_mask_key}):\n{bundle.active_mask_text}\n\n"
        f"Мастер-резюме (только добор технических фактов и кейсов):\n{bundle.master_text}\n\n"
        f"Портфолио и документация:\n{raw_works[:10000]}"
    )
    extract_prompt = _get_prompt_text(
        "extract_prompt",
        (
            "Шаг 2 (ролевой маппинг под вакансию): на основе полной инвентаризации отбери 8-10 кратких, "
            "точных фактов с оценкой релевантности под вакансию. В КАЖДОМ факте, где упоминается любой "
            "проект или кейс из портфолио, обязательно указывай его полный URL. Не выкидывай смежные кейсы, "
            "если их методология полезна для роли, и не подменяй авторство. "
            "Верни ответ строго в виде JSON-массива строк (например: [\"Факт 1\", \"Факт 2\"])."
        ),
    )

    combined_extract_prompt = (
        f"[ШАГ 1 — Инвентаризация]\n{inventory_prompt}\n\n"
        f"[ШАГ 2 — Ролевой маппинг]\n{extract_prompt}"
    )
    dump_profile_extract_log(profile, combined_extract_prompt, inventory_payload, vacancy_context)

    try:
        inventory_text = (
            await _chat_completion(inventory_prompt, inventory_payload, temperature=0.1)
        ) or ""
        mapping_payload = (
            f"Вакансия:\n{vacancy_context[:2500]}\n\n"
            f"Полная инвентаризация кандидата:\n{inventory_text or inventory_payload[:6000]}"
        )
        raw_text = (
            await _chat_completion(extract_prompt, mapping_payload, temperature=0.1)
        ) or ""
        combined_raw = (
            f"[ШАГ 1 — Ответ инвентаризации]\n{inventory_text or '(пусто)'}\n\n"
            f"[ШАГ 2 — Ответ маппинга]\n{raw_text or '(пусто)'}"
        )
        json_match = re.search(r"\[.*\]", raw_text, flags=re.S)
        if not json_match:
            dump_profile_final_log(combined_raw, [], vacancy_context)
            return []
        parsed = json.loads(json_match.group(0))
        extracted = (
            [str(item).strip() for item in parsed if str(item).strip()][:15]
            if isinstance(parsed, list)
            else []
        )
        dump_profile_final_log(combined_raw, extracted, vacancy_context)

        return extracted

    except Exception as exc:
        print(f"[FACT EXTRACTION ERROR]: {type(exc).__name__}: {exc}")

    return []

def _count_questions_in_hr_message(text: str) -> int:
    if (
        IGNORE_PATTERN.search(text)
        or BOT_CLOSING_PATTERN.search(text)
        or EVASION_PATTERN.search(text)
    ):
        return 0
    courtesy_hits = len(NON_QUESTION_PROMPT_PATTERN.findall(text))
    raw_q = max(0, text.count("?") - courtesy_hits)
    if raw_q == 0 and CONTINUE_PING_PATTERN.search(text):
        return 0

    if raw_q > 0:
        return raw_q
    for intent, pattern in INTENT_PATTERNS:
        active_pattern = load_tech_stack_pattern() if intent == QuestionIntent.TECH_STACK else pattern
        if active_pattern.search(text) and intent in {
            QuestionIntent.TECH_STACK,
            QuestionIntent.FORMAL_CHECK,
            QuestionIntent.SALARY,
            QuestionIntent.MOTIVATION,
        }:
            return 1
    return 0


def _analyze_hr_transcript(hr_messages: list[str]) -> tuple[int, bool, str]:
    total_q = sum(_count_questions_in_hr_message(msg) for msg in hr_messages)
    is_stuffiness = total_q > TECH_QUIZ_THRESHOLD

    remote_status = "remote_unclear"
    for msg in hr_messages:
        has_choice = bool(re.search(r"(?:на\s+выбор|или\s+удалён|или\s+удален)", msg, re.IGNORECASE))
        if HR_OFFICE_ONLY_PATTERN.search(msg) or (
            not has_choice and re.search(r"\bгибрид\w*", msg, re.IGNORECASE)
        ):
            remote_status = "office_only"
        elif HR_REMOTE_MENTION_PATTERN.search(msg) and "?" not in msg:
            remote_status = "remote_confirmed"

    return total_q, is_stuffiness, remote_status


def _get_full_hr_messages(state: AgentState) -> list[str]:
    current_msg = state.get("bot_message", "").strip()
    if NEW_VACANCY_PATTERN.search(current_msg):
        return [current_msg] if current_msg else []

    msgs = list(state.get("hr_messages", []))
    if not msgs and state.get("dialog_history"):
        msgs = [h.partition(":")[2].strip() for h in state["dialog_history"] if h.startswith("HR:")]

    if current_msg and (not msgs or msgs[-1] != current_msg):
        msgs.append(current_msg)
    return msgs


def classify_node(state: AgentState) -> dict:
    text = state["bot_message"]
    evasion_count = state.get("evasion_count", 0)
    cq_rounds = state.get("candidate_question_rounds", 0)
    session_closed = state.get("session_closed", False)
    hr_messages = [] if NEW_VACANCY_PATTERN.search(text) else list(state.get("hr_messages", []))

    if NEW_VACANCY_PATTERN.search(text):
        session_closed = False
        evasion_count = 0
        cq_rounds = 0
    elif not session_closed and BOT_CLOSING_PATTERN.search(text):
        _, is_stuffiness, _ = _analyze_hr_transcript([*hr_messages, text])
        return _classify_patch(
            QuestionIntent.TECH_QUIZ_OVERLOAD if is_stuffiness else QuestionIntent.CLOSING_AUDIT,
            evasion_count,
            cq_rounds,
        )
    elif session_closed or IGNORE_PATTERN.search(text):
        return _classify_patch(
            QuestionIntent.IGNORE,
            evasion_count,
            cq_rounds,
            session_closed,
        )

    courtesy_hits = len(NON_QUESTION_PROMPT_PATTERN.findall(text))
    raw_q = max(0, text.count("?") - courtesy_hits)

    if EVASION_PATTERN.search(text):
        new_evasion = evasion_count + 1
        new_cq_rounds = cq_rounds + 1
        should_close = new_evasion >= EVASION_THRESHOLD or new_cq_rounds > MAX_CANDIDATE_QUESTION_ROUNDS
        if should_close:
            _, is_stuffiness, _ = _analyze_hr_transcript([*hr_messages, text])
            closing_intent = QuestionIntent.TECH_QUIZ_OVERLOAD if is_stuffiness else QuestionIntent.CLOSING_AUDIT
            return _classify_patch(closing_intent, new_evasion, new_cq_rounds)
        return _classify_patch(QuestionIntent.CANDIDATE_QUESTIONS, new_evasion, new_cq_rounds)

    if raw_q == 0 and CONTINUE_PING_PATTERN.search(text):
        return _classify_patch(QuestionIntent.CONTINUE_PING, evasion_count, cq_rounds)

    if (
        is_greedy_paws_enabled()
        and GREEDY_PAWS_PATTERN.search(text)
        and not any(re.search(p, text, re.IGNORECASE) for p in CANDIDATE_QUESTION_PATTERNS)
        and not re.search(r"\breward\b", text, re.IGNORECASE)
    ):
        return _classify_patch(QuestionIntent.SALARY, evasion_count, cq_rounds)

    detected_intent: QuestionIntent | None = None
    for intent, pattern in INTENT_PATTERNS:
        active_pattern = load_tech_stack_pattern() if intent == QuestionIntent.TECH_STACK else pattern
        if active_pattern.search(text):
            detected_intent = intent
            break

    if detected_intent is None:
        detected_intent = QuestionIntent.UNKNOWN

    if detected_intent == QuestionIntent.CANDIDATE_QUESTIONS:
        new_cq_rounds = cq_rounds + 1
        _, is_stuffiness, _ = _analyze_hr_transcript([*hr_messages, text])
        if (is_stuffiness and new_cq_rounds > 1) or new_cq_rounds > MAX_CANDIDATE_QUESTION_ROUNDS:
            closing_intent = QuestionIntent.TECH_QUIZ_OVERLOAD if is_stuffiness else QuestionIntent.CLOSING_AUDIT
            return _classify_patch(closing_intent, evasion_count, new_cq_rounds)
        cq_rounds = new_cq_rounds

    return _classify_patch(detected_intent, evasion_count, cq_rounds)


def _is_hr_question_repeated(current_q: str, dialog_history: list[str], threshold: float = 0.55) -> bool:
    hr_turns = [h.partition(":")[2].strip() for h in dialog_history if h.startswith("HR:")]
    if not hr_turns:
        return False

    def _norm(text: str) -> str:
        t = HR_FILLER_STRIP_PATTERN.sub("", text.lower())
        return re.sub(r"[^a-zа-яё0-9\s]", " ", t).strip()

    norm_curr = _norm(current_q)
    curr_terms = set(re.findall(r"[a-z]{2,}", norm_curr))

    for prev_q in hr_turns[-2:]:
        norm_prev = _norm(prev_q)
        if difflib.SequenceMatcher(None, norm_curr, norm_prev).ratio() >= threshold:
            return True
        prev_terms = set(re.findall(r"[a-z]{2,}", norm_prev))
        if curr_terms and curr_terms == prev_terms:
            return True
    return False


def _parse_base_salary_net(salary_str: str) -> int:
    if not salary_str:
        return 0
    first_part = re.split(r"[–—-]", salary_str, maxsplit=1)[0]
    digits = re.sub(r"\D", "", first_part)
    return int(digits) if digits else 0


def build_donkey_receipt(
    profile: dict,
    hr_messages: list[str],
    vacancy_context: str = "",
    active_role_title: str = "",
) -> tuple[str, int]:
    rates: dict = profile.get("donkey_rates") or {}
    if not rates:
        return "", 0

    base_salary = _parse_base_salary_net(profile.get("salary_expectation_net", ""))
    if base_salary <= 0:
        return "", 0

    hr_questions = " ".join(hr_messages)
    scan_corpus = f"{hr_questions} {vacancy_context}"

    first_vac_line = next((line for line in vacancy_context.splitlines() if line.strip()), "")
    role_scope = f"{active_role_title} {first_vac_line} {profile.get('target_role', '')}".lower()

    applied_lines: list[str] = []
    extra_total = 0

    for key, cfg in rates.items():
        if not isinstance(cfg, dict):
            continue
        amount = int(cfg.get("amount", 0))
        if amount <= 0:
            continue

        exclude_tokens = [t.lower() for t in cfg.get("exclude_role_tokens", [])]
        if exclude_tokens and any(tok in role_scope for tok in exclude_tokens):
            continue

        is_penalty = bool(cfg.get("always_apply_on_audit", False))
        keywords = [str(kw) for kw in cfg.get("keywords", []) if kw]
        matched = is_penalty or any(
            re.search(kw, scan_corpus, flags=re.IGNORECASE) for kw in keywords
        )

        if matched:
            label = cfg.get("label", key)
            formatted_amt = f"{amount:,}".replace(",", " ")
            applied_lines.append(f"{label}: +{formatted_amt} руб.")
            extra_total += amount

    if extra_total == 0:
        return "", 0

    total_salary = base_salary + extra_total
    base_fmt = f"{base_salary:,}".replace(",", " ")
    total_fmt = f"{total_salary:,}".replace(",", " ")

    work_format = str(profile.get("work_format", "")).strip()
    short_format = work_format.split(".")[0].strip() if work_format else ""
    format_suffix = f" ({short_format})" if short_format else ""

    receipt_lines = [
        "",
        "🧾 ЧЕК ЗА КОМПЛЕКТАЦИЮ ИШАКА (Итоговая смета):",
        f"Базовая ставка (основной профиль): {base_fmt} руб.",
        *applied_lines,
        "-----------------------------------------",
        f"ИТОГО НА РУКИ: от {total_fmt} руб. / мес.{format_suffix}",
    ]
    return "\n".join(receipt_lines), extra_total


def retrieve_node(state: AgentState) -> dict:
    profile = state["profile"]
    intent = state["intent"]
    if intent in (QuestionIntent.IGNORE, QuestionIntent.CONTINUE_PING):
        return {"context_facts": []}

    evasion_count = state.get("evasion_count", 0)

    if intent in (QuestionIntent.CLOSING_AUDIT, QuestionIntent.TECH_QUIZ_OVERLOAD):
        full_hr = _get_full_hr_messages(state)
        total_q, is_stuffiness, _ = _analyze_hr_transcript(full_hr)
        audit_text = _build_diagnostic_audit(
            total_questions=total_q,
            evasion_count=evasion_count,
            stuffiness_detected=is_stuffiness or intent == QuestionIntent.TECH_QUIZ_OVERLOAD,
            profile=profile,
            hr_messages=full_hr,
            vacancy_context=state.get("vacancy_context", ""),
        )
        return {"context_facts": [audit_text]}

    portfolio_url = profile.get("portfolio_profile", "")
    history_blob = "\n".join(state.get("dialog_history", []))

    compressed_facts = state.get("compressed_facts") or []
    if compressed_facts:
        work_facts = list(compressed_facts)
    else:
        works = state.get("portfolio_works") or build_manual_works_from_profile(profile)
        relevant_works = select_relevant_works(works, vacancy_context=state.get("vacancy_context", ""), limit=3)

        doc_query = f"{state['bot_message']} {state.get('vacancy_context', '')}".strip()
        work_facts = []
        for idx, w in enumerate(relevant_works):
            header = w.to_fact(include_details=False)
            if w.url and w.url in history_blob:
                header = header.replace(f" ({w.url})", "")
            if idx < 2 and w.details:
                focused_details = extract_relevant_doc_sections(w.details, query=doc_query, max_sections=2)
                if focused_details:
                    header = f"{header}\nКлючевые разделы документации:\n{focused_details}"
            work_facts.append(header)

    if not work_facts and portfolio_url and portfolio_url not in history_blob:
        work_facts = [f"Портфолио: {portfolio_url}"]

    cq_rounds = state.get("candidate_question_rounds", 0)
    raw_red_flags = [
        flag for flag in profile.get("red_flags_to_probe", [])
        if "бесплатн" not in flag.lower() and "аудит" not in flag.lower()
    ]
    probe_facts = list(raw_red_flags)
    if intent == QuestionIntent.CANDIDATE_QUESTIONS and evasion_count == 0:
        if cq_rounds <= 1:
            probe_facts.insert(
                0,
                "Это первый запрос встречных вопросов от бота. Задай 2 конкретных, вежливых вопроса по пунктам ниже — НЕ прощайся, НЕ вставляй ссылки на репозитории и НЕ закрывай диалог.",
            )
        else:
            probe_facts.insert(
                0,
                "Это повторный запрос встречных вопросов. Задай 1 короткое уточнение по оставшемуся открытому пункту из списка ниже (не повторяя уже прояснённые) — НЕ прощайся, НЕ вставляй ссылки и НЕ закрывай диалог.",
            )
    elif evasion_count > 0:
        probe_facts.insert(
            0,
            f"HR-бот уклонился от прямого ответа (попытка {evasion_count} из {EVASION_THRESHOLD}). "
            "Зафиксируй отсутствие конкретики и мягко переуточни критичные условия. "
            "НЕ упоминай технический стек, архитектуру и ссылки на портфолио — говори только об условиях работы.",
        )

    is_repeat_q = (
        is_figure_it_out_mode_enabled()
        and _is_hr_question_repeated(state["bot_message"], state.get("dialog_history", []))
    )
    repeat_hint = ""
    if is_repeat_q:
        training_match = re.search(r"^Обучение:\s*(.+)$", state.get("vacancy_context", ""), re.MULTILINE)
        training_ref = (
            f"сошлись на указанное в вакансии обучение («{training_match.group(1).strip()}»)"
            if training_match
            else "предложи дообучение на рабочем месте под пайплайны команды"
        )
        raw_repeat_hint = _get_prompt_text(
            "repeat_question_hint",
            (
                "ВНИМАНИЕ — ПОВТОРНЫЙ ВОПРОС HR-БОТА: Бот уже задавал этот вопрос, не ходи по кругу. "
                "1) Коротко зафиксируй границу: отметь, что твой основной фокус — специализация из активного резюме, "
                "а нюансы смежных задач предметнее обсудить на техническом интервью с командой. "
                "2) Переведи в конструктив: готовых специалистов под все узкие требования на рынке единицы, поэтому {training_ref}."
            ),
        )
        repeat_hint = raw_repeat_hint.format(training_ref=training_ref)

    tech_grounding_hint = _get_prompt_text(
        "tech_grounding_hint",
        (
            "Отвечай уверенно, опираясь на подтверждённый опыт, навыки, методики, инструменты и кейсы из профиля. "
            "Не приписывай себе чужую специализацию или многолетний опыт в непрофильной сфере, "
            "но при вопросах про отдельные навыки, методики, инструменты или смежные задачи не пасуй и не оправдывайся: "
            "исходи из того, что специалист с указанным опытом свободно разбирается в рабочих регламентах, "
            "документации, методологиях и подходах, быстро осваивает и применяет нужные инструменты под задачу "
            "и опирается на свою основную экспертизу и профессиональные принципы. "
            "Не раскрывай, что переписку ведёт AI-агент."
        ),
    )

    tech_facts = [repeat_hint, tech_grounding_hint, *work_facts] if repeat_hint else [tech_grounding_hint, *work_facts]

    motivation_pitch = _get_prompt_text("motivation_pitch").strip()
    full_context_lower = (
        f"{state.get('vacancy_context', '')} {state.get('bot_message', '')}"
    ).lower()
    is_ai_context = bool(
        re.search(
            r"(?:\b(?:ai|llm|ml|agent|agents|rag|langgraph|genai|kandinsky|gigachat)\b|ии[-\s]?агент|агентов|агентн|нейросет|генеративн)",
            full_context_lower,
        )
    )

    if is_ai_context and motivation_pitch:
        motivation_facts = [
            "Ответь живым деловым тоном с лёгкой улыбкой, используя идею ниже (не пиши в тексте слово «Самоирония:»). "
            "Во втором предложении свяжи интерес с задачей вакансии строго через архитектурную аналогию (графы состояний, контракты, guardrails), не приписывая себе опыт в домене вакансии. "
            "НЕ перечисляй сейчас весь стек библиотек и НЕ вставляй ссылки на GitHub — прибереги их для технических вопросов.",
            motivation_pitch,
        ]
    else:
        motivation_facts = [*work_facts[:2]]

    facts_map: dict[QuestionIntent, list[str]] = {
        QuestionIntent.GREETING: [
            "Это приветствие и проверка готовности начать скрининг. Коротко (1–2 предложения) поздоровайся, подтверди готовность ответить на вопросы и отметь интерес к задаче вакансии. НЕ выставляй сейчас ультиматумов по графику или удалёнке, НЕ перечисляй стек, стаж и НЕ вставляй ссылки на портфолио на этом шаге.",
        ],
        QuestionIntent.SALARY: [profile.get("salary_expectation_net", ""), profile.get("work_format", "")],
        QuestionIntent.MOTIVATION: motivation_facts,
        QuestionIntent.FORMAL_CHECK: [profile.get("education", ""), *work_facts[:1]],
        QuestionIntent.TECH_STACK: tech_facts,
        QuestionIntent.CANDIDATE_QUESTIONS: probe_facts,
        QuestionIntent.UNKNOWN: [
            tech_grounding_hint,
            profile.get("work_format", ""),
            *work_facts[:2],
        ],
    }

    return {"context_facts": facts_map.get(intent, [])}


def _humanize_text(text: str) -> str:
    if os.getenv("HUMANIZE_SLANG", "true").lower() == "true":
        text = _transliterate_terms(text)

    for src, dst in TYPOGRAPHY_REPLACEMENTS.items():
        text = text.replace(src, dst)

    text = re.sub(r"(\*\*|__|`)", "", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r"\2", text)
    text = INTERNAL_IDENTIFIER_PATTERN.sub("", text)
    text = KEYBOARD_WHITELIST.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


async def draft_node(state: AgentState) -> dict:
    intent = state["intent"]
    if intent == QuestionIntent.IGNORE:
        return {"draft_reply": "", "audit_reply": "", "revision_count": 0}

    profile = state["profile"]
    facts = state["context_facts"]
    rev = state.get("revision_count", 0)

    if intent == QuestionIntent.CONTINUE_PING:
        ack_phrases = _get_prompt_list(
            "continue_ping_replies",
            (
                "Да, двигаемся дальше.",
                "Продолжаем, слушаю следующий вопрос.",
                "Да, идем дальше.",
            ),
        )
        return {
            "draft_reply": _humanize_text(random.choice(ack_phrases)),
            "revision_count": rev + 1,
            "audit_reply": "",
        }


    if intent == QuestionIntent.SALARY and is_greedy_paws_enabled():
        paws_template = _get_prompt_text(
            "greedy_paws_reply",
            "Начнём с того, что вы щас мне платите {salary_expectation_net}, "
            "потом платите ежемесячно на руки {salary_expectation_net}, а вот потом задаёте вопросы.",
        )
        paws_reply = paws_template.format(
            salary_expectation_net=profile.get("salary_expectation_net", ""),
            work_format=profile.get("work_format", ""),
        )
        return {"draft_reply": _humanize_text(paws_reply), "revision_count": rev + 1, "audit_reply": ""}

    if intent in (QuestionIntent.CLOSING_AUDIT, QuestionIntent.TECH_QUIZ_OVERLOAD) and facts:
        _, _, remote_status = _analyze_hr_transcript(_get_full_hr_messages(state))

        if remote_status == "remote_confirmed":
            format_note = "удалёнку формально подтвердили только на словах без деталей по команде"
        elif remote_status == "office_only":
            format_note = "формат предполагает только офис или гибрид, ведь главное — отсиживание часов в офисе, а не навыки специалиста"
        else:
            format_note = "реальный формат удалённой работы так и не подтвердили"

        epilogue_template = _get_prompt_text(
            "epilogue",
            "Понятно: по ключевым условиям труда, оплате и процессам работы команды информации у вас нет, а {format_note}. "
            "Получается односторонний «чёрный ящик»: от кандидата на входе требуют подробный разбор стека, но при этом не предоставляют достоверных сведений о вакансии. "
            "Вопросов больше нет, всего доброго.",
        )
        closing_line = (
            epilogue_template.format(format_note=format_note)
            if "{format_note}" in epilogue_template
            else epilogue_template
        )
        return {
            "draft_reply": _humanize_text(closing_line),
            "audit_reply": facts[0].strip(),
            "revision_count": rev + 1,
        }

    llm_reply = None
    try:
        llm_reply = await _generate_with_llm(
            state["bot_message"],
            facts,
            system_prompt= _get_prompt_text("system_prompt"),
            is_retry=rev > 0,
            vacancy_context=state.get("vacancy_context", ""),
            guardrail_feedback=state.get("guardrail_feedback", ""),
            dialog_history=state.get("dialog_history", []),
        )
    except Exception as exc:
        print(f"[LLM ERROR]: {type(exc).__name__}: {exc}")
        llm_reply = None

    if llm_reply:
        return {"draft_reply": _humanize_text(llm_reply), "revision_count": rev + 1, "audit_reply": ""}

    full_hr = _get_full_hr_messages(state)
    total_q, is_stuffiness, _ = _analyze_hr_transcript(full_hr)
    audit_summary = _build_diagnostic_audit(
        total_questions=total_q,
        evasion_count=state.get("evasion_count", 0),
        stuffiness_detected=is_stuffiness,
        profile=profile,
        hr_messages=full_hr,
        vacancy_context=state.get("vacancy_context", ""),
    )

    unknown = _get_prompt_text("unknown")
    template = _get_prompt_text(intent.value, unknown)
    reply = template.format(
        work_format=profile.get("work_format", ""),
        salary_expectation_net=profile.get("salary_expectation_net", ""),
        education=profile.get("education", ""),
        experience_years=profile.get("experience_years", ""),
        portfolio_profile=profile.get("portfolio_profile", ""),
        core_stack=", ".join(profile.get("core_stack", [])[:8]),
        top_achievements="; ".join(profile.get("key_achievements", [])[:2]),
        audit_summary=audit_summary,
    )
    return {"draft_reply": _humanize_text(reply), "revision_count": rev + 1, "audit_reply": ""}


def guardrails_node(state: AgentState) -> dict:
    intent = state["intent"]
    if intent in (QuestionIntent.IGNORE, QuestionIntent.CONTINUE_PING):
        return {"passed_guardrails": True, "guardrail_feedback": ""}


    reply = state["draft_reply"].strip()
    words = [w for w in re.split(r"\s+", reply) if w]
    max_chars = (
        MAX_AUDIT_CHARS
        if intent in (QuestionIntent.CLOSING_AUDIT, QuestionIntent.TECH_QUIZ_OVERLOAD)
        else MAX_REPLY_CHARS
    )

    if len(reply) > max_chars:
        return {
            "passed_guardrails": False,
            "guardrail_feedback": (
                f"Ответ слишком длинный ({len(reply)} симв.). "
                f"Сократи его строго до 2 предложений и не более {max_chars} символов без воды."
            ),
        }

    if len(reply) < MIN_REPLY_CHARS or len(words) < MIN_REPLY_WORDS:
        return {
            "passed_guardrails": False,
            "guardrail_feedback": (
                "Запрещены односложные ответы вроде 'Да' или 'Ок'. "
                "Дай развёрнутый профессиональный ответ на 2 предложения с опорой на факты профиля."
            ),
        }

    if PROFANITY_PATTERN.search(reply):
        return {
            "passed_guardrails": False,
            "guardrail_feedback": "Убери грубую лексику и сформулируй ответ строго в деловом тоне.",
        }
        
    profile = state.get("profile", {})
    fallback_url, allowed_urls = _collect_allowed_urls(profile)

    if allowed_urls:
        for found_url in URL_MASK_PATTERN.findall(reply):
            norm = found_url.rstrip(").,;/").lower()
            if norm not in allowed_urls:
                return {
                    "passed_guardrails": False,
                    "guardrail_feedback": (
                        f"Запрещено выдумывать ссылки ({found_url})! "
                        f"Используй строго ссылки из профиля: {', '.join(sorted(allowed_urls))}"
                    ),
                }

    history = state.get("dialog_history", [])
    last_candidate_turns = [h for h in history if h.startswith("Кандидат:")]

    if last_candidate_turns:
        prev_body = last_candidate_turns[-1].partition(":")[2].strip()
        if prev_body and re.sub(r"\s+", " ", prev_body).lower() == re.sub(r"\s+", " ", reply).lower():
            return {
                "passed_guardrails": False,
                "guardrail_feedback": "Ответ дословно повторяет твою предыдущую реплику. Переформулируй другими словами и с опорой на другой факт.",
            }

    if last_candidate_turns:
        no_url_reply = URL_MASK_PATTERN.sub(" ", reply)
        norm_reply = re.sub(r"[^\wа-яё\s]", " ", no_url_reply.lower())
        reply_words = [w for w in norm_reply.split() if len(w) > 2]
        if len(reply_words) >= 5:
            reply_ngrams = {" ".join(reply_words[i : i + 5]) for i in range(len(reply_words) - 4)}
            for turn in last_candidate_turns:
                past_text = URL_MASK_PATTERN.sub(" ", turn.partition(":")[2].strip())
                norm_past = re.sub(r"[^\wа-яё\s]", " ", past_text.lower())
                past_words = [w for w in norm_past.split() if len(w) > 2]
                past_ngrams = {" ".join(past_words[i : i + 5]) for i in range(len(past_words) - 4)}
                overlap = reply_ngrams & past_ngrams
                if overlap:
                    repeated_phrase = next(iter(overlap))
                    return {
                        "passed_guardrails": False,
                        "guardrail_feedback": (
                            f"Ты повторила оборот из своей прошлой реплики («{repeated_phrase}»). "
                            "Перепиши ответ свежими формулировками без копипасты прошлых фраз."
                        ),
                    }

    no_url_text = URL_MASK_PATTERN.sub(" ", reply)
    allowed_latin = get_allowed_latin_tokens(
        f"{state.get('bot_message', '')} {state.get('vacancy_context', '')} "
        f"{' '.join(state.get('context_facts', []))} {' '.join(state.get('dialog_history', []))}"
    )
    for latin_word in re.findall(r"\b[a-z]{3,}\b", no_url_text):
        if latin_word not in allowed_latin:
            return {
                "passed_guardrails": False,
                "guardrail_feedback": (
                    f"Запрещено использовать английские слова вне названий технологий ({latin_word}). "
                    "Замени его на естественный русский аналог."
                ),
            }

    return {"passed_guardrails": True, "guardrail_feedback": ""}


def commit_turn_node(state: AgentState) -> dict:
    if state["intent"] == QuestionIntent.IGNORE:
        return {"revision_count": 0, "guardrail_feedback": "", "audit_reply": ""}

    full_hr = _get_full_hr_messages(state)

    if state["intent"] == QuestionIntent.CONTINUE_PING:
        return {
            "draft_reply": state["draft_reply"].strip(),
            "audit_reply": "",
            "session_closed": False,
            "hr_messages": full_hr,
            "revision_count": 0,
            "guardrail_feedback": "",
        }

    profile = state.get("profile", {})
    fallback_url, allowed_urls = _collect_allowed_urls(profile)

    clean_reply = state["draft_reply"].strip()
    if allowed_urls and fallback_url:
        clean_reply = URL_MASK_PATTERN.sub(
            lambda m: m.group(0) if m.group(0).rstrip(").,;/").lower() in allowed_urls else fallback_url,
            clean_reply,
        )

    is_closing = state["intent"] in (QuestionIntent.CLOSING_AUDIT, QuestionIntent.TECH_QUIZ_OVERLOAD)

    if is_closing:
        total_q, is_stuffiness, _ = _analyze_hr_transcript(full_hr)
        final_audit = state.get("audit_reply", "").strip() or _build_diagnostic_audit(
            total_questions=total_q,
            evasion_count=state.get("evasion_count", 0),
            stuffiness_detected=is_stuffiness,
            profile=profile,
            hr_messages=full_hr,
            vacancy_context=state.get("vacancy_context", ""),
        )
    else:
        final_audit = ""
        trimmed = re.sub(
            r"(?:(?<=[.!?])|^)\s*(?:вопросов\s+больше\s+нет[^.!?]*[.!?]?|всего\s+доброго[.!?]?)\s*$",
            "",
            clean_reply,
            flags=re.IGNORECASE,
        ).strip()
        if trimmed:
            clean_reply = trimmed

    history = [] if NEW_VACANCY_PATTERN.search(state["bot_message"]) else list(state.get("dialog_history", []))
    history.append(f"HR: {state['bot_message'].strip()}")
    history.append(f"Кандидат: {clean_reply}")

    return {
        "draft_reply": clean_reply,
        "audit_reply": final_audit,
        "session_closed": is_closing,
        "dialog_history": history[-MAX_HISTORY_ENTRIES:],
        "hr_messages": full_hr,
        "revision_count": 0,
        "guardrail_feedback": "",
    }


def should_retry(state: AgentState) -> str:
    if state["passed_guardrails"] or state["revision_count"] >= MAX_REVISIONS:
        return "commit"
    return "revise"


def build_screening_graph(checkpointer=None):
    workflow = StateGraph(AgentState)
    workflow.add_node("classify", classify_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("draft", draft_node)
    workflow.add_node("guardrails", guardrails_node)
    workflow.add_node("commit", commit_turn_node)

    workflow.set_entry_point("classify")
    workflow.add_edge("classify", "retrieve")
    workflow.add_edge("retrieve", "draft")
    workflow.add_edge("draft", "guardrails")
    workflow.add_conditional_edges(
        "guardrails",
        should_retry,
        {"revise": "draft", "commit": "commit"},
    )
    workflow.add_edge("commit", END)
    default_saver = MemorySaver(
        serde=JsonPlusSerializer(
            allowed_msgpack_modules=[("hr_autopilot.schemas", "QuestionIntent"), ("hr_autopilot.schemas", "PortfolioWork")]
        )
    )
    return workflow.compile(checkpointer=checkpointer or default_saver)


def clear_graph_caches() -> None:
    _read_json_cached.cache_clear()
