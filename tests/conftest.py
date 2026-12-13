import os
import pytest
import hr_autopilot.dialog_service as ds_mod
import hr_autopilot.graph as graph_mod


@pytest.fixture(autouse=True)
def isolate_test_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_mod, "LOGS_DIR", tmp_path / "logs")
    if os.getenv("RUN_LIVE_LLM", "").lower() == "true":
        return

    monkeypatch.delenv("LLM_API_KEY", raising=False)

    async def no_vacancy(_message: str):
        return None

    async def no_portfolio(_profile: dict) -> list:
        return []
    
    async def no_read_ack(_entity, _message=None, **_kwargs) -> bool:
        return True

    os.environ.setdefault("TG_API_ID", "123456")
    os.environ.setdefault("TG_API_HASH", "0123456789abcdef0123456789abcdef")
    import hr_autopilot.tg_userbot as tg_mod
    monkeypatch.setattr(tg_mod.client, "send_read_acknowledge", no_read_ack)

    monkeypatch.setattr(ds_mod, "resolve_vacancy_from_message", no_vacancy)
    monkeypatch.setattr(ds_mod, "fetch_portfolio_works", no_portfolio)
