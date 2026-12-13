from functools import lru_cache
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import StateGraph, END
from hr_autopilot.dictionary import (
    EVASION_PATTERN,
    IGNORE_PATTERN,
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
    load_slang_dictionary,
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
from hr_autopilot.resume_loader import load_resume_texts, select_relevant_resume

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
PROFILE_PATH = DATA_DIR / "candidate_profile.json"
EXAMPLE_PROFILE_PATH = DATA_DIR / "candidate_profile.example.json"
PROMPTS_PATH = DATA_DIR / "prompts.json"
EXAMPLE_PROMPTS_PATH = DATA_DIR / "prompts.example.json"
LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"
DEFAULT_LLM_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
DEFAULT_LLM_MODEL = "GigaChat/GigaChat-4-708B-A41"

load_dotenv()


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
    response = await client.chat.completions.create(
        model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=1500,
        extra_body={"provider": {"sort": "price"}},
    )
    return (response.choices[0].message.content or "").strip()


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
    total_questions: int,
    tech_quiz_count: int,
    candidate_question_rounds: int,
    matched_terms: list[str],
    stuffiness_detected: bool,
    session_closed: bool = False,
) -> dict:
    return {
        "intent": intent,
        "evasion_count": evasion_count,
        "total_questions": total_questions,
        "tech_quiz_count": tech_quiz_count,
        "candidate_question_rounds": candidate_question_rounds,
        "matched_terms": matched_terms,
        "stuffiness_detected": stuffiness_detected,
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


def _build_diagnostic_audit(
    total_questions: int,
    evasion_count: int,
    tech_quiz_count: int,
    stuffiness_detected: bool,
    matched_terms: list[str] | None = None,
) -> str:
    prompts = load_prompts()
    stuffiness_text = prompts.get(
        "stuffiness_diagnosis",
        "ДУШНИЛА ДЕТЕКТЕД: Зафиксирован избыточный энциклопедический допрос на этапе первичного скрининга.",
    )
    evasion_word = "уклонении" if evasion_count % 10 == 1 and evasion_count % 100 != 11 else "уклонениях"
    terms = [t for t in (matched_terms or []) if t]
    terms_suffix = f" (затронутые темы: {', '.join(terms)})" if terms else ""

    if stuffiness_detected:
        tone = "формально-вежливый энциклопедический допрос с односторонним сбором данных"
        goal_alignment = (
            f"низкое (задано {total_questions} вопросов, из них {tech_quiz_count} технических/формальных{terms_suffix} — "
            "попытка провести экзамен по верхушкам вместо проверки базовых условий на входе)"
        )
    elif evasion_count > 0:
        tone = "уклончиво-шаблонный, без конкретики по условиям"
        goal_alignment = (
            f"низкое (задано {total_questions} вопросов со стороны бота при {evasion_count} {evasion_word} "
            f"от встречных вопросов кандидата{terms_suffix})"
        )
    else:
        tone = "деловой, но асимметричный по раскрытию условий"
        goal_alignment = f"частичное (задано {total_questions} вопросов на первичном этапе{terms_suffix})"

    lines = [
        "Сводка первичного скрининга:",
        f"- Всего вопросов от HR-бота: {total_questions}.",
        f"- Тон диалога: {tone}.",
        f"- Соответствие целям первичного отбора: {goal_alignment}.",
        "- Вывод (Чёрный ящик): налицо односторонняя асимметрия — от кандидата требуют раскрыть стек и опыт на входе, "
        "но достоверные сведения об условиях, процессах и нагрузке не предоставлены.",
    ]
    if stuffiness_detected:
        lines.append(f"- {stuffiness_text}")
    return "\n".join(lines)


@lru_cache(maxsize=4)
def _read_json_cached(resolved_path: Path) -> dict:
    with resolved_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_prompts(path: Path | None = None) -> dict:
    target = path or (PROMPTS_PATH if PROMPTS_PATH.exists() else EXAMPLE_PROMPTS_PATH)
    return _read_json_cached(target.resolve())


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
            f"История предыдущих реплик в этом чате (не повторяй дословно уже озвученные аргументы и проекты):\n"
            f"{recent}\n\n"
        )

    user_prompt = (
        f"{vac_block}"
        f"{history_block}"
        f"Вопрос HR-бота: {bot_message}\n"
        f"Подтверждённые факты кандидата: {json.dumps(facts, ensure_ascii=False)}\n"
        "Не повторяй ссылку на репозиторий, если она уже использовалась в предыдущем твоём ответе — бери другой релевантный проект из списка фактов."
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


async def compress_portfolio_facts(
    profile: dict,
    portfolio_works: list[PortfolioWork],
    vacancy_context: str = "",
) -> list[str]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return []

    resume_block = select_relevant_resume(
        load_resume_texts(),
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
    if not raw_works.strip() and not resume_block.strip() and not vacancy_context.strip():
        return []

    inventory_prompt = (
        "Шаг 1 (полная инвентаризация без количественного лимита): выпиши все подтверждённые "
        "технологии, архитектурные паттерны (SOLID, стейт-машины, асинхронный I/O, кэширование, тесты) "
        "и проекты кандидата (включая TypeScript/Frontend и пет-проекты) для целевой роли "
        "IT-разработчик / AI Engineer. Не выдумывай факты и сохраняй точные URL каждого репозитория."
    )
    inventory_payload = (
        f"Профиль кандидата: стек={', '.join(profile.get('core_stack', []))}; "
        f"достижения={'; '.join(profile.get('key_achievements', []))}\n\n"
        f"{resume_block}\n\n"
        f"Портфолио и документация:\n{raw_works[:7200]}"
    )

    extract_prompt = (
        "Шаг 2 (ролевой маппинг под вакансию): на основе полной инвентаризации отбери 8-10 кратких, "
        "точных фактов с оценкой релевантности под вакансию. НЕ выкидывай TypeScript/Frontend-проекты "
        "(включая breathe-rhythm и existential-soul-engine): транслируй их архитектурную ценность "
        "(SOLID, стейт-машины, асинхронный I/O) строго под их собственными URL, не подменяя логин автора. "
        "Верни ответ строго в виде JSON-массива строк (например: [\"Факт 1\", \"Факт 2\"])."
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
            [str(item).strip() for item in parsed if str(item).strip()][:10]
            if isinstance(parsed, list)
            else []
        )
        dump_profile_final_log(combined_raw, extracted, vacancy_context)
        return extracted

    except Exception as exc:
        print(f"[FACT EXTRACTION ERROR]: {type(exc).__name__}: {exc}")

    return []


def _extract_matched_terms(text: str, profile_cfg: dict) -> list[str]:
    text_lower = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for raw_term in [*profile_cfg.get("core_stack", []), *profile_cfg.get("domain_keywords", [])]:
        clean = re.sub(r"\s*\([^)]*\)", "", str(raw_term)).strip()
        key = clean.lower()
        if len(key) >= 2 and key not in seen and re.search(rf"(?<!\w){re.escape(key)}", text_lower):
            seen.add(key)
            found.append(clean)
    return found


def classify_node(state: AgentState) -> dict:
    text = state["bot_message"]
    evasion_count = state.get("evasion_count", 0)
    total_questions = state.get("total_questions", 0)
    tech_quiz_count = state.get("tech_quiz_count", 0)
    cq_rounds = state.get("candidate_question_rounds", 0)
    matched_terms = list(state.get("matched_terms") or [])
    stuffiness_detected = state.get("stuffiness_detected", False)
    session_closed = state.get("session_closed", False)

    if NEW_VACANCY_PATTERN.search(text):
        session_closed = False
        evasion_count = 0
        total_questions = 0
        tech_quiz_count = 0
        cq_rounds = 0
        matched_terms = []
        stuffiness_detected = False
    elif session_closed or IGNORE_PATTERN.search(text):
        return _classify_patch(
            QuestionIntent.IGNORE,
            evasion_count,
            total_questions,
            tech_quiz_count,
            cq_rounds,
            matched_terms,
            stuffiness_detected,
            session_closed,
        )

    is_real_question = "?" in text and not NON_QUESTION_PROMPT_PATTERN.search(text)
    new_total = total_questions + (1 if is_real_question else 0)
    profile_cfg = state.get("profile", {})
    turn_terms = _extract_matched_terms(text, profile_cfg) if is_real_question else []
    existing_lower = {t.lower() for t in matched_terms}
    for term in turn_terms:
        if term.lower() not in existing_lower:
            matched_terms.append(term)
            existing_lower.add(term.lower())

    if EVASION_PATTERN.search(text):
        new_evasion = evasion_count + 1
        new_cq_rounds = cq_rounds + 1
        should_close = new_evasion >= EVASION_THRESHOLD or new_cq_rounds > MAX_CANDIDATE_QUESTION_ROUNDS
        return _classify_patch(
            QuestionIntent.CLOSING_AUDIT if should_close else QuestionIntent.CANDIDATE_QUESTIONS,
            new_evasion,
            new_total,
            tech_quiz_count,
            new_cq_rounds,
            matched_terms,
            stuffiness_detected,
        )

    detected_intent: QuestionIntent | None = None
    for intent, pattern in INTENT_PATTERNS:
        if pattern.search(text):
            detected_intent = intent
            break

    if detected_intent is None and turn_terms:
        detected_intent = QuestionIntent.TECH_STACK

    if detected_intent is None:
        detected_intent = QuestionIntent.UNKNOWN

    if is_real_question and detected_intent in (QuestionIntent.TECH_STACK, QuestionIntent.FORMAL_CHECK):
        new_tech_quiz = tech_quiz_count + 1
    else:
        new_tech_quiz = tech_quiz_count

    is_stuffiness = stuffiness_detected or (new_tech_quiz >= TECH_QUIZ_THRESHOLD)
    if detected_intent == QuestionIntent.CANDIDATE_QUESTIONS:
        new_cq_rounds = cq_rounds + 1
        if is_stuffiness:
            return _classify_patch(
                QuestionIntent.TECH_QUIZ_OVERLOAD,
                evasion_count,
                new_total,
                new_tech_quiz,
                new_cq_rounds,
                matched_terms,
                True,
            )
        if new_cq_rounds > MAX_CANDIDATE_QUESTION_ROUNDS:
            return _classify_patch(
                QuestionIntent.CLOSING_AUDIT,
                evasion_count,
                new_total,
                new_tech_quiz,
                new_cq_rounds,
                matched_terms,
                is_stuffiness,
            )
        cq_rounds = new_cq_rounds

    return _classify_patch(
        detected_intent,
        evasion_count,
        new_total,
        new_tech_quiz,
        cq_rounds,
        matched_terms,
        is_stuffiness,
    )


def retrieve_node(state: AgentState) -> dict:
    profile = state["profile"]
    intent = state["intent"]
    if intent == QuestionIntent.IGNORE:
        return {"context_facts": []}

    evasion_count = state.get("evasion_count", 0)
    total_questions = state.get("total_questions", 1)
    tech_quiz_count = state.get("tech_quiz_count", 0)
    stuffiness_detected = state.get("stuffiness_detected", False)

    if intent in (QuestionIntent.CLOSING_AUDIT, QuestionIntent.TECH_QUIZ_OVERLOAD):
        audit_text = _build_diagnostic_audit(
            total_questions=total_questions,
            evasion_count=evasion_count,
            tech_quiz_count=tech_quiz_count,
            stuffiness_detected=stuffiness_detected or intent == QuestionIntent.TECH_QUIZ_OVERLOAD,
            matched_terms=state.get("matched_terms", [])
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

    probe_facts = list(profile.get("red_flags_to_probe", []))
    if intent == QuestionIntent.CANDIDATE_QUESTIONS and evasion_count == 0:
        probe_facts.insert(
            0,
            "Это первый запрос встречных вопросов от бота. Задай 2 конкретных, вежливых вопроса по пунктам ниже — НЕ прощайся и НЕ закрывай диалог.",
        )
    elif evasion_count > 0:
        probe_facts.insert(
            0,
            f"HR-бот уклонился от прямого ответа (попытка {evasion_count} из {EVASION_THRESHOLD}). "
            "Зафиксируй отсутствие конкретики и мягко переуточни критичные условия.",
        )

    tech_grounding_hint = (
        "Отвечай уверенно, опираясь на подтверждённый стек и архитектурные паттерны из профиля "
        "(детерминированные графы состояний, контракты данных, изоляция модулей, CI/CD). "
        "Если спрашивают про узкий инструмент, которого нет в списке, честно обозначь это и переведи фокус на смежный архитектурный опыт."
    )

    achievements = profile.get("key_achievements", [])
    core_stack = profile.get("core_stack", [])

    facts_map: dict[QuestionIntent, list[str]] = {
        QuestionIntent.GREETING: [profile.get("work_format", "")],
        QuestionIntent.SALARY: [profile.get("salary_expectation_net", ""), profile.get("work_format", "")],
        QuestionIntent.MOTIVATION: [*achievements[:2], *work_facts[:2]],
        QuestionIntent.FORMAL_CHECK: [profile.get("education", ""), *work_facts[:1]],
        QuestionIntent.TECH_STACK: [
            tech_grounding_hint,
            f"Опыт: {profile.get('experience_years', '')}+ лет",
            f"Стек: {', '.join(core_stack[:15])}",
            *achievements[:3],
            *work_facts,
        ],
        QuestionIntent.CANDIDATE_QUESTIONS: probe_facts,
        QuestionIntent.UNKNOWN: [
            tech_grounding_hint,
            profile.get("work_format", ""),
            *achievements[:2],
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
    text = KEYBOARD_WHITELIST.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


async def draft_node(state: AgentState) -> dict:
    intent = state["intent"]
    if intent == QuestionIntent.IGNORE:
        return {"draft_reply": "", "audit_reply": "", "revision_count": 0}

    prompts = load_prompts()
    profile = state["profile"]
    facts = state["context_facts"]
    rev = state.get("revision_count", 0)

    if intent in (QuestionIntent.CLOSING_AUDIT, QuestionIntent.TECH_QUIZ_OVERLOAD) and facts:
        closing_line = prompts.get(
            "closing_reply",
            "Понятно, достоверных сведений по ключевым условиям работы на этом этапе нет. Вопросов больше нет, всего доброго.",
        )
        return {
            "draft_reply": _humanize_text(closing_line),
            "audit_reply": _humanize_text(facts[0]),
            "revision_count": rev + 1,
        }

    llm_reply = None
    try:
        llm_reply = await _generate_with_llm(
            state["bot_message"],
            facts,
            system_prompt=prompts["system_prompt"],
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

    audit_summary = _build_diagnostic_audit(
        total_questions=state.get("total_questions", 1),
        evasion_count=state.get("evasion_count", 0),
        tech_quiz_count=state.get("tech_quiz_count", 0),
        stuffiness_detected=state.get("stuffiness_detected", False),
        matched_terms=state.get("matched_terms", [])
    )

    template = prompts["fallbacks"].get(intent.value, prompts["fallbacks"]["unknown"])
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
    if intent == QuestionIntent.IGNORE:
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

    return {"passed_guardrails": True, "guardrail_feedback": ""}


def commit_turn_node(state: AgentState) -> dict:
    if state["intent"] == QuestionIntent.IGNORE:
        return {"revision_count": 0, "guardrail_feedback": "", "audit_reply": ""}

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
        final_audit = state.get("audit_reply", "").strip() or _humanize_text(
            _build_diagnostic_audit(
                total_questions=state.get("total_questions", 1),
                evasion_count=state.get("evasion_count", 0),
                tech_quiz_count=state.get("tech_quiz_count", 0),
                stuffiness_detected=state.get("stuffiness_detected", False),
                matched_terms=state.get("matched_terms", []),
            )
        )
    else:
        final_audit = ""
        clean_reply = re.sub(
            r"\s*(вопросов\s+больше\s+нет[^.!?]*[.!?]?|всего\s+доброго[.!?]?)",
            "",
            clean_reply,
            flags=re.IGNORECASE,
        ).strip()
        
    history = list(state.get("dialog_history", []))
    history.append(f"HR: {state['bot_message'].strip()}")
    history.append(f"Кандидат: {clean_reply}")

    return {
        "draft_reply": clean_reply,
        "audit_reply": final_audit,
        "session_closed": is_closing,
        "dialog_history": history[-MAX_HISTORY_ENTRIES:],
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
