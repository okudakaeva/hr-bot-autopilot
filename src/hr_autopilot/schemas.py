from enum import Enum
from typing import TypedDict
from pydantic import BaseModel, Field


class QuestionIntent(str, Enum):
    IGNORE = "ignore"
    GREETING = "greeting"
    MOTIVATION = "motivation"
    SALARY = "salary"
    TECH_STACK = "tech_stack"
    FORMAL_CHECK = "formal_check"
    CANDIDATE_QUESTIONS = "candidate_questions"
    TECH_QUIZ_OVERLOAD = "tech_quiz_overload"
    CLOSING_AUDIT = "closing_audit"
    UNKNOWN = "unknown"


class PortfolioWork(BaseModel):
    title: str
    url: str
    summary: str = ""
    details: str = ""
    tags: list[str] = Field(default_factory=list)
    source: str = "manual"

    def to_fact(self, include_details: bool = False) -> str:
        parts = [f"Проект/кейс {self.title} ({self.url})"]
        if self.tags:
            parts.append(f"[{', '.join(self.tags)}]")
        if self.summary:
            parts.append(f"- {self.summary}")
        header = " ".join(parts)
        if include_details and self.details:
            return f"{header}\nПодробности и архитектура:\n{self.details}"
        return header


class ScreeningRequest(BaseModel):
    bot_message: str = Field(..., min_length=1, description="Входящее сообщение от HR-бота")
    vacancy_context: str = Field(default="", description="Текст или ключевые тезисы вакансии")


class ScreeningResponse(BaseModel):
    intent: QuestionIntent
    reply: str
    passed_guardrails: bool
    revision_count: int


class AgentState(TypedDict, total=False):
    bot_message: str
    vacancy_context: str
    profile: dict
    portfolio_works: list[PortfolioWork]
    compressed_facts: list[str]
    dialog_history: list[str]
    evasion_count: int
    total_questions: int
    tech_quiz_count: int
    candidate_question_rounds: int
    matched_terms: list[str]
    stuffiness_detected: bool
    session_closed: bool
    intent: QuestionIntent
    context_facts: list[str]
    draft_reply: str
    audit_reply: str
    passed_guardrails: bool
    guardrail_feedback: str
    revision_count: int
