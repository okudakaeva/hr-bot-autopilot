from functools import lru_cache
import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from hr_autopilot.schemas import AgentState, QuestionIntent
from hr_autopilot.portfolio_loader import build_manual_works_from_profile, select_relevant_works

MIN_REPLY_CHARS = 20
MIN_REPLY_WORDS = 3
MAX_REVISIONS = 2
MAX_REPLY_CHARS = 650
EVASION_THRESHOLD = 3
MAX_HISTORY_ENTRIES = 12
PROFANITY_PATTERN = re.compile(r"\b(ху[йяеи]|пизд|еб[ауио]|бля)", re.IGNORECASE)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROFILE_PATH = DATA_DIR / "candidate_profile.json"
EXAMPLE_PROFILE_PATH = DATA_DIR / "candidate_profile.example.json"
PROMPTS_PATH = DATA_DIR / "prompts.json"
EXAMPLE_PROMPTS_PATH = DATA_DIR / "prompts.example.json"
KEYBOARD_WHITELIST = re.compile(
    r"[^А-Яа-яЁёA-Za-z0-9\s.,!?;:\-()\"'/@#%&*+=_<>[\]{}|\\~^$№]"
)
IGNORE_PATTERN = re.compile(
    r"(пока\s+можно\s+ничего\s+не\s+писать|поделились\s+контактом|"
    r"не\s+нашли\s+откликов|диалог\s+по\s+вакансии\s+завершился)",
    re.IGNORECASE,
)
EVASION_PATTERN = re.compile(
    r"(не\s+располага|нет\s+информаци|не\s+могу\s+подсказать|"
    r"обсуждается\s+на\s+интервью|уточните\s+на\s+собеседовани|передам\s+рекрутеру)",
    re.IGNORECASE,
)
INTENT_PATTERNS: tuple[tuple[QuestionIntent, re.Pattern[str]], ...] = (
    (
        QuestionIntent.CANDIDATE_QUESTIONS,
        re.compile(
            r"(остались\s+ли\s+у\s+вас|вопросы\s+ко\s+мне|ваши\s+вопросы|"
            r"что\s+бы\s+вы\s+хотели\s+узнать|есть\s+ли\s+вопросы)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.FORMAL_CHECK,
        re.compile(
            r"(диплом|образован|вуз|университет|бакалавр|магистр|специалитет|академ|гражданств|оформлени|тк\s+рф)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.MOTIVATION,
        re.compile(
            r"(почему\s+рассматрива|чем\s+заинтересовал|мотивац|почему\s+именно\s+мы|"
            r"причин[аы]\s+поиска|что\s+привлекло|как\s+вы\s+относит|вне\s+классической)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.SALARY,
        re.compile(
            r"(?<!\w)(зарплат|заработн|оплат|доход|ожидан|вилк|финанс|компенсац|вознагражден|оклад|net|gross)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.TECH_STACK,
        re.compile(
            r"(опыт|стек|архитектур|коммерческ|разработ|проектирован|бэкенд|фронтенд|"
            r"инструмент|фреймворк|баз[аы]\s+данных|продакшн|prod|"
            r"gpt|llm|llama|mistral|kandinsky|gigachat|нейросет|модел|промпт|prompt|агент|rag|mlops|mlflow|kubeflow|docker|контейнер)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.GREETING,
        re.compile(
            r"(удобно\s+ли|готовы\s+ответить|начн[её]м|пообщаться|пару\s+вопросов|уделить\s+время)",
            re.IGNORECASE,
        ),
    ),
)

load_dotenv()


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
        f"Сформулируй ответ кандидата.{retry_hint}"
    )

    base_url = os.getenv("LLM_BASE_URL", "https://foundation-models.api.cloud.ru/v1")
    client = _get_llm_client(api_key, base_url)
    response = await client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "GigaChat/GigaChat-4-708B-A41"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=2500,
        extra_body={"provider": {"sort": "price"}},
    )
    return (response.choices[0].message.content or "").strip()


def classify_node(state: AgentState) -> dict:
    text = state["bot_message"]
    text_lower = text.lower()
    evasion_count = state.get("evasion_count", 0)

    if IGNORE_PATTERN.search(text):
        return {"intent": QuestionIntent.IGNORE, "evasion_count": evasion_count}

    if EVASION_PATTERN.search(text):
        new_evasion = evasion_count + 1
        if new_evasion >= EVASION_THRESHOLD:
            return {"intent": QuestionIntent.CLOSING_AUDIT, "evasion_count": new_evasion}
        return {"intent": QuestionIntent.CANDIDATE_QUESTIONS, "evasion_count": new_evasion}

    for intent, pattern in INTENT_PATTERNS:
        if pattern.search(text):
            return {"intent": intent, "evasion_count": evasion_count}

    core_stack = state.get("profile", {}).get("core_stack", [])
    for tech in core_stack:
        clean_tech = re.sub(r"\s*\([^)]*\)", "", tech).strip().lower()
        if len(clean_tech) >= 2 and re.search(rf"(?<!\w){re.escape(clean_tech)}(?!\w)", text_lower):
            return {"intent": QuestionIntent.TECH_STACK, "evasion_count": evasion_count}

    return {"intent": QuestionIntent.UNKNOWN, "evasion_count": evasion_count}


def retrieve_node(state: AgentState) -> dict:
    profile = state["profile"]
    intent = state["intent"]
    if intent == QuestionIntent.IGNORE:
        return {"context_facts": []}

    evasion_count = state.get("evasion_count", 0)
    portfolio_url = profile.get("portfolio_profile", "")
    history_blob = "\n".join(state.get("dialog_history", []))

    works = state.get("portfolio_works") or build_manual_works_from_profile(profile)
    relevant_works = select_relevant_works(works, vacancy_context=state.get("vacancy_context", ""), limit=3)

    work_facts: list[str] = []
    for idx, w in enumerate(relevant_works):
        raw_fact = w.to_fact(include_details=(idx < 2))
        if w.url and w.url in history_blob:
            raw_fact = raw_fact.replace(f" ({w.url})", "")
        work_facts.append(raw_fact)

    if not work_facts and portfolio_url and portfolio_url not in history_blob:
        work_facts = [f"Портфолио: {portfolio_url}"]

    probe_facts = list(profile["red_flags_to_probe"])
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

    facts_map: dict[QuestionIntent, list[str]] = {
        QuestionIntent.GREETING: [profile["work_format"]],
        QuestionIntent.SALARY: [profile["salary_expectation_net"], profile["work_format"]],
        QuestionIntent.MOTIVATION: [*profile["key_achievements"][:2], *work_facts[:2]],
        QuestionIntent.FORMAL_CHECK: [profile["education"], *work_facts[:1]],
        QuestionIntent.TECH_STACK: [
            tech_grounding_hint,
            f"Опыт: {profile['experience_years']}+ лет",
            f"Стек: {', '.join(profile['core_stack'][:15])}",
            *profile["key_achievements"][:3],
            *work_facts,
        ],
        QuestionIntent.CANDIDATE_QUESTIONS: probe_facts,
        QuestionIntent.CLOSING_AUDIT: profile["red_flags_to_probe"],
        QuestionIntent.UNKNOWN: [
            tech_grounding_hint,
            profile["work_format"],
            *profile["key_achievements"][:2],
            *work_facts[:2],
        ],
    }

    return {"context_facts": facts_map.get(intent, [])}


def _humanize_text(text: str) -> str:
    replacements = {
        "«": '"',
        "»": '"',
        "„": '"',
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "—": "-",
        "–": "-",
        "−": "-",
        "…": "...",
        "\u00a0": " ",
        "\u202f": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
        "\u00ad": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = re.sub(r"(\*\*|__|`)", "", text)

    text = KEYBOARD_WHITELIST.sub("", text)

    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


async def draft_node(state: AgentState) -> dict:
    intent = state["intent"]
    if intent == QuestionIntent.IGNORE:
        return {"draft_reply": "", "revision_count": 0}

    prompts = load_prompts()
    profile = state["profile"]
    facts = state["context_facts"]
    rev = state.get("revision_count", 0)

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
        return {"draft_reply": _humanize_text(llm_reply), "revision_count": rev + 1}

    template = prompts["fallbacks"].get(intent.value, prompts["fallbacks"]["unknown"])
    reply = template.format(
        work_format=profile.get("work_format", ""),
        salary_expectation_net=profile.get("salary_expectation_net", ""),
        education=profile.get("education", ""),
        experience_years=profile.get("experience_years", ""),
        portfolio_profile=profile.get("portfolio_profile", ""),
        core_stack=", ".join(profile.get("core_stack", [])[:8]),
        top_achievements="; ".join(profile.get("key_achievements", [])[:2]),
    )
    return {"draft_reply": _humanize_text(reply), "revision_count": rev + 1}


def guardrails_node(state: AgentState) -> dict:
    if state["intent"] == QuestionIntent.IGNORE:
        return {"passed_guardrails": True, "guardrail_feedback": ""}

    reply = state["draft_reply"].strip()
    words = [w for w in re.split(r"\s+", reply) if w]

    if len(reply) > MAX_REPLY_CHARS:
        return {
            "passed_guardrails": False,
            "guardrail_feedback": (
                f"Ответ слишком длинный ({len(reply)} симв.). "
                f"Сократи его строго до 2 предложений и не более {MAX_REPLY_CHARS} символов без воды."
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

    return {"passed_guardrails": True, "guardrail_feedback": ""}


def commit_turn_node(state: AgentState) -> dict:
    if state["intent"] == QuestionIntent.IGNORE:
        return {"revision_count": 0, "guardrail_feedback": ""}

    history = list(state.get("dialog_history", []))
    history.append(f"HR: {state['bot_message'].strip()}")
    history.append(f"Кандидат: {state['draft_reply'].strip()}")
    return {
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
    return workflow.compile(checkpointer=checkpointer or MemorySaver())
