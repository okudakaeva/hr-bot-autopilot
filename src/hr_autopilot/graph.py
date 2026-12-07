from functools import lru_cache
import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from langgraph.graph import StateGraph, END
from hr_autopilot.schemas import AgentState, QuestionIntent

MAX_REVISIONS = 2
MAX_REPLY_CHARS = 650
PROFANITY_PATTERN = re.compile(r"\b(ху[йяеи]|пизд|еб[ауио]|бля)", re.IGNORECASE)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROFILE_PATH = DATA_DIR / "candidate_profile.json"
EXAMPLE_PROFILE_PATH = DATA_DIR / "candidate_profile.example.json"
PROMPTS_PATH = DATA_DIR / "prompts.json"
EXAMPLE_PROMPTS_PATH = DATA_DIR / "prompts.example.json"
KEYBOARD_WHITELIST = re.compile(
    r"[^А-Яа-яЁёA-Za-z0-9\s.,!?;:\-()\"'/@#%&*+=_<>[\]{}|\\~^$№]"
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
) -> str | None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return None

    retry_hint = " Сократи ответ до 2 коротких предложений без воды." if is_retry else ""
    vac_block = f"Данные вакансии с hh.ru:\n{vacancy_context}\n\n" if vacancy_context else ""
    user_prompt = (
        f"{vac_block}"
        f"Вопрос HR-бота: {bot_message}\n"
        f"Подтверждённые факты кандидата: {json.dumps(facts, ensure_ascii=False)}\n"
        f"Сформулируй ответ кандидата.{retry_hint}"
    )

    base_url = os.getenv("LLM_BASE_URL", "https://cloud.ru")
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
    text = state["bot_message"].lower()

    if any(k in text for k in ("удобно ли", "готовы ответить", "начнём")):
        intent = QuestionIntent.GREETING
    elif any(k in text for k in ("зарплат", "заработн", "оплат", "доход", "ожидан", "вилка")):
        intent = QuestionIntent.SALARY
    elif any(k in text for k in ("почему рассматриваете", "чем заинтересовала", "мотивац")):
        intent = QuestionIntent.MOTIVATION
    elif any(k in text for k in ("диплом", "образован", "вуз", "университет")):
        intent = QuestionIntent.FORMAL_CHECK
    elif any(k in text for k in ("остались ли у вас", "вопросы ко мне", "ваши вопросы")):
        intent = QuestionIntent.CANDIDATE_QUESTIONS
    elif any(k in text for k in ("опыт", "стек", "python", "архитектур", "llm", "fastapi", "rag")):
        intent = QuestionIntent.TECH_STACK
    elif any(k in text for k in ("не располагаю", "нет информации", "не могу подсказать", "обсуждается на интервью")):
        intent = QuestionIntent.CLOSING_AUDIT
    else:
        intent = QuestionIntent.UNKNOWN

    return {"intent": intent}


def retrieve_node(state: AgentState) -> dict:
    profile = state["profile"]
    intent = state["intent"]
    links = [f"{name}: {url}" for name, url in profile.get("portfolio_links", {}).items()]

    facts_map: dict[QuestionIntent, list[str]] = {
        QuestionIntent.GREETING: [profile["work_format"]],
        QuestionIntent.SALARY: [profile["salary_expectation_net"], profile["work_format"]],
        QuestionIntent.MOTIVATION: [*profile["key_achievements"][:2], *links[:2]],
        QuestionIntent.FORMAL_CHECK: [profile["education"], f"GitHub: {profile['github_profile']}"],
        QuestionIntent.TECH_STACK: [
            f"Опыт: {profile['experience_years']}+ лет",
            f"Стек: {', '.join(profile['core_stack'][:8])}",
            *profile["key_achievements"][:2],
            *links,
        ],
        QuestionIntent.CANDIDATE_QUESTIONS: profile["red_flags_to_probe"],
        QuestionIntent.CLOSING_AUDIT: profile["red_flags_to_probe"],
        QuestionIntent.UNKNOWN: [profile["work_format"], *profile["key_achievements"][:1], *links[:2]],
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
    prompts = load_prompts()
    profile = state["profile"]
    intent = state["intent"]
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
        github_profile=profile.get("github_profile", ""),
        core_stack=", ".join(profile.get("core_stack", [])[:8]),
        top_achievements="; ".join(profile.get("key_achievements", [])[:2]),
    )
    return {"draft_reply": _humanize_text(reply), "revision_count": rev + 1}


def guardrails_node(state: AgentState) -> dict:
    reply = state["draft_reply"]
    within_limit = len(reply) <= MAX_REPLY_CHARS
    no_profanity = not bool(PROFANITY_PATTERN.search(reply))
    return {"passed_guardrails": within_limit and no_profanity}


def should_retry(state: AgentState) -> str:
    if state["passed_guardrails"] or state["revision_count"] >= MAX_REVISIONS:
        return "finish"
    return "revise"


def build_screening_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("classify", classify_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("draft", draft_node)
    workflow.add_node("guardrails", guardrails_node)

    workflow.set_entry_point("classify")
    workflow.add_edge("classify", "retrieve")
    workflow.add_edge("retrieve", "draft")
    workflow.add_edge("draft", "guardrails")
    workflow.add_conditional_edges(
        "guardrails",
        should_retry,
        {"revise": "draft", "finish": END},
    )
    return workflow.compile()
