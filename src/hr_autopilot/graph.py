import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, END
from hr_autopilot.schemas import AgentState, QuestionIntent

load_dotenv()

MAX_REVISIONS = 2
MAX_REPLY_CHARS = 650

SYSTEM_PROMPT = (
    "Ты — инженерный ассистент кандидата на техническом скрининге. "
    "Отвечай строго по переданным фактам из профиля кандидата. "
    "Запрещено выдумывать несуществующий опыт, проекты или дипломы. "
    "Запрещено бесплатно проектировать архитектуру и решать тестовые задачи в чате. "
    "Стиль: спокойный, профессиональный, лаконичный (2–3 предложения, не более 600 символов)."
)


def load_profile(path: Path | None = None) -> dict:
    target = path or Path(__file__).resolve().parents[2] / "data" / "candidate_profile.json"
    return json.loads(target.read_text(encoding="utf-8"))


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
        temperature=0.2,
        max_tokens=250,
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
    else:
        intent = QuestionIntent.UNKNOWN

    return {"intent": intent}


def retrieve_node(state: AgentState) -> dict:
    profile = state["profile"]
    intent = state["intent"]

    facts_map: dict[QuestionIntent, list[str]] = {
        QuestionIntent.GREETING: [profile["work_format"]],
        QuestionIntent.SALARY: [profile["salary_expectation_net"], profile["work_format"]],
        QuestionIntent.MOTIVATION: profile["key_achievements"][:2],
        QuestionIntent.FORMAL_CHECK: [profile["education"]],
        QuestionIntent.TECH_STACK: [
            f"Опыт: {profile['experience_years']}+ лет",
            f"Стек: {', '.join(profile['core_stack'][:8])}",
            *profile["key_achievements"],
        ],
        QuestionIntent.CANDIDATE_QUESTIONS: profile["red_flags_to_probe"],
        QuestionIntent.UNKNOWN: [profile["work_format"], *profile["key_achievements"][:1]],
    }
    return {"context_facts": facts_map.get(intent, [])}


def draft_node(state: AgentState) -> dict:
    intent = state["intent"]
    facts = state["context_facts"]
    rev = state.get("revision_count", 0)

    llm_reply = None
    try:
        llm_reply = _generate_with_llm(state["bot_message"], facts, is_retry=rev > 0)
    except Exception:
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
        case _:
            reply = "Готова подробно обсудить задачи проекта и технические детали на интервью с командой."

    if rev > 0:
        reply = reply[: MAX_REPLY_CHARS - 3].rsplit(" ", 1)[0] + "..."

    return {"draft_reply": reply, "revision_count": rev + 1}


def guardrails_node(state: AgentState) -> dict:
    reply = state["draft_reply"]
    within_limit = len(reply) <= MAX_REPLY_CHARS
    no_profanity = not any(bad in reply.lower() for bad in ("хуй", "пизд", "еб", "бля"))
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
