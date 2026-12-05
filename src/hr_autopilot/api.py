from fastapi import FastAPI
from hr_autopilot.graph import build_screening_graph, load_profile
from hr_autopilot.schemas import ScreeningRequest, ScreeningResponse, QuestionIntent

app = FastAPI(title="HR-Bot Autopilot API", version="0.1.0")
graph = build_screening_graph()
profile = load_profile()


@app.post("/screen", response_model=ScreeningResponse)
async def handle_bot_question(payload: ScreeningRequest) -> ScreeningResponse:
    result = graph.invoke(
        {
            "bot_message": payload.bot_message,
            "vacancy_context": payload.vacancy_context,
            "profile": profile,
            "intent": QuestionIntent.UNKNOWN,
            "context_facts": [],
            "draft_reply": "",
            "passed_guardrails": False,
            "revision_count": 0,
        }
    )
    return ScreeningResponse(
        intent=result["intent"],
        reply=result["draft_reply"],
        passed_guardrails=result["passed_guardrails"],
        revision_count=result["revision_count"],
    )
