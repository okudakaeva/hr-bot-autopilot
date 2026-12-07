from fastapi import FastAPI
from hr_autopilot.dialog_service import ScreeningSessionManager
from hr_autopilot.schemas import ScreeningRequest, ScreeningResponse

app = FastAPI(title="HR-Bot Autopilot API", version="0.5.0")
session_manager = ScreeningSessionManager()


@app.post("/screen", response_model=ScreeningResponse)
async def handle_bot_question(payload: ScreeningRequest) -> ScreeningResponse:
    result = await session_manager.process_bot_message(
        bot_message=payload.bot_message,
        explicit_vacancy_context=payload.vacancy_context,
    )
    return ScreeningResponse(
        intent=result["intent"],
        reply=result["draft_reply"],
        passed_guardrails=result["passed_guardrails"],
        revision_count=result["revision_count"],
    )


@app.post("/portfolio/refresh")
async def refresh_portfolio_cache() -> dict:
    session_manager.invalidate_portfolio_cache()
    works = await session_manager.get_portfolio_works(force_refresh=True)
    return {
        "status": "ok",
        "loaded_works": len(works),
        "titles": [w.title for w in works],
    }
