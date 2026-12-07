from enum import Enum
from typing import TypedDict
from pydantic import BaseModel, Field


class QuestionIntent(str, Enum):
    GREETING = "greeting"
    MOTIVATION = "motivation"
    SALARY = "salary"
    TECH_STACK = "tech_stack"
    FORMAL_CHECK = "formal_check"
    CANDIDATE_QUESTIONS = "candidate_questions"
    CLOSING_AUDIT = "closing_audit"
    UNKNOWN = "unknown"


class ScreeningRequest(BaseModel):
    bot_message: str = Field(..., min_length=1, description="Входящее сообщение от HR-бота")
    vacancy_context: str = Field(default="", description="Текст или ключевые тезисы вакансии")


class ScreeningResponse(BaseModel):
    intent: QuestionIntent
    reply: str
    passed_guardrails: bool
    revision_count: int


class AgentState(TypedDict):
    bot_message: str
    vacancy_context: str
    profile: dict
    intent: QuestionIntent
    context_facts: list[str]
    draft_reply: str
    passed_guardrails: bool
    guardrail_feedback: str
    revision_count: int
