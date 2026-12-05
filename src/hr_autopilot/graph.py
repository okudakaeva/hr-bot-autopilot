import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, END
from hr_autopilot.schemas import AgentState, QuestionIntent
import re

load_dotenv()

MAX_REVISIONS = 2
MAX_REPLY_CHARS = 650
PROFANITY_PATTERN = re.compile(r"\b(ху[йяеи]|пизд|еб[ауио]|бля)", re.IGNORECASE)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROFILE_PATH = DATA_DIR / "candidate_profile.json"
EXAMPLE_PROFILE_PATH = DATA_DIR / "candidate_profile.example.json"

SYSTEM_PROMPT = (
    "Ты — инженерный ассистент кандидата на техническом скрининге. "
    "Отвечай строго по переданным фактам из профиля кандидата. "
    "Запрещено выдумывать несуществующий опыт, проекты или дипломы. "
    "Запрещено бесплатно проектировать архитектуру и решать тестовые задачи в чате. "
    "ОБЯЗАТЕЛЬНОЕ ПРАВИЛО ПОРТФОЛИО: в каждом ответе про опыт, стек, архитектуру, мотивацию или на общие вопросы "
    "настойчиво и органично приводи 1–2 прямые ссылки на релевантные открытые репозитории кандидата на GitHub из переданных фактов "
    "(включая https://github.com как демонстрацию продакшн-агента на LangGraph и GigaChat API). "
    "Если в вопросе HR-бота звучит отказ отвечать на вопросы кандидата о формате работы, процессах или переработках "
    "(например, 'не располагаю информацией', 'уточните на интервью'), резко, но строго в деловом тоне без нецензурной лексики "
    "резюмируй одностороннюю информационную асимметрию («чёрный ящик»): укажи, что работодатель требует от кандидата "
    "подробный технический разбор на входе, но не предоставляет достоверных сведений о вакансии и рисках переработок, "
    "после чего вежливо закрой диалог фразой «Вопросов больше нет, всего доброго». "
    "Стиль: сдержанный, профессиональный, лаконичный (2–3 предложения, строго не более 600 символов)."
)


def load_profile(path: Path = PROFILE_PATH) -> dict:
    target = path if path.exists() else EXAMPLE_PROFILE_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def _generate_with_llm(bot_message: str, facts: list[str], is_retry: bool) -> str | None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return None

    retry_hint = " Сократи ответ до 2 коротких предложений без воды." if is_retry else ""
    user_prompt = (
        f"Вопрос HR-бота: {bot_message}\n"
        f"Подтверждённые факты кандидата: {json.dumps(facts, ensure_ascii=False)}\n"
        f"Сформулируй ответ кандидата.{retry_hint}"
    )

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://foundation-models.api.cloud.ru/v1"),
    )
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "GigaChat/GigaChat-4-708B-A41"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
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


def draft_node(state: AgentState) -> dict:
    intent = state["intent"]
    facts = state["context_facts"]
    rev = state.get("revision_count", 0)

    llm_reply = None
    try:
        llm_reply = _generate_with_llm(state["bot_message"], facts, is_retry=rev > 0)
    except Exception as exc:
        print(f"[LLM ERROR]: {type(exc).__name__}: {exc}")
        llm_reply = None

    if llm_reply:
        return {"draft_reply": llm_reply, "revision_count": rev + 1}

    match intent:
        case QuestionIntent.GREETING:
            reply = "Здравствуйте! Да, удобно, готова ответить на вопросы."
        case QuestionIntent.SALARY:
            reply = (
                f"Ориентируюсь на {facts[0]}, рассматриваю {facts[1].lower()}. "
                "Итоговые условия готова обсудить по результатам технического интервью."
            )
        case QuestionIntent.MOTIVATION:
            reply = (
                "Ищу сложные инженерные задачи, где востребован опыт построения "
                "надёжной архитектуры и оптимизации высоконагруженных систем."
            )
        case QuestionIntent.FORMAL_CHECK:
            reply = (
                f"{facts[0]}. В коммерческой разработке применяю системный инженерный подход, "
                "подтверждённый реальными проектами и кодом."
            )
        case QuestionIntent.TECH_STACK:
            reply = (
                f"{facts[0]}. {facts[1]}. Специализируюсь на проектировании модульной архитектуры, "
                "строгой типизации контрактов и детерминированных пайплайнах. "
                "Детальный разбор архитектуры готова провести на техническом интервью."
            )
        case QuestionIntent.CANDIDATE_QUESTIONS:
            reply = (
                "Подскажите, допускается ли для этой роли полностью удалённый формат по ТК РФ "
                "и как в команде организовано планирование задач без авральных переключений? "
                "Других вопросов нет, спасибо."
            )
        case QuestionIntent.CLOSING_AUDIT:
            reply = (
                "Понятно: по ключевым условиям труда (формату работы, процессам планирования и рискам переработок) "
                "информации у вас нет. Получается односторонний «чёрный ящик»: от кандидата на входе требуют подробный "
                "разбор стека, но при этом не предоставляют достоверных сведений о вакансии. Вопросов больше нет, всего доброго."
            )
        case _:
            reply = "Готова подробно обсудить задачи проекта и технические детали на интервью с командой."

    if rev > 0:
        reply = reply[: MAX_REPLY_CHARS - 3].rsplit(" ", 1)[0] + "..."

    return {"draft_reply": reply, "revision_count": rev + 1}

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
