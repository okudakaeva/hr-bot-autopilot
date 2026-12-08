import pytest
import hr_autopilot.max_bot as max_mod
from hr_autopilot.max_bot import _process_update, _resolve_ssl_verify


def test_resolve_ssl_verify_defaults_to_true(monkeypatch):
    monkeypatch.delenv("MAX_SSL_CA_BUNDLE", raising=False)
    assert _resolve_ssl_verify() is True


def test_resolve_ssl_verify_uses_custom_ca_bundle(monkeypatch):
    monkeypatch.setenv("MAX_SSL_CA_BUNDLE", "/etc/ssl/certs/mincifry.pem")
    assert _resolve_ssl_verify() == "/etc/ssl/certs/mincifry.pem"


@pytest.mark.asyncio
async def test_max_bot_ignores_service_messages_without_sending(monkeypatch):
    sent_calls: list[dict] = []

    async def fake_works(force_refresh: bool = False):
        return []

    monkeypatch.setattr(max_mod.session_manager, "get_portfolio_works", fake_works)

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_calls.append({"url": url, **kwargs})

    update = {
        "update_type": "message_created",
        "message": {
            "sender": {"is_bot": False},
            "recipient": {"chat_id": 777},
            "body": {"text": "Пожалуйста, оцените мою работу!"},
        },
    }

    await _process_update(DummyClient(), "fake-token", update)
    assert sent_calls == []


@pytest.mark.asyncio
async def test_max_bot_reset_command_clears_memory(monkeypatch):
    sent_calls: list[dict] = []
    reset_chats: list[int] = []

    class DummyClient:
        async def post(self, url, **kwargs):
            sent_calls.append({"url": url, **kwargs})

    monkeypatch.setattr(max_mod.session_manager, "reset_dialog_memory", lambda cid: reset_chats.append(cid))

    update = {
        "update_type": "message_created",
        "message": {
            "sender": {"is_bot": False},
            "recipient": {"chat_id": 888},
            "body": {"text": "/reset"},
        },
    }

    await _process_update(DummyClient(), "fake-token", update)
    assert reset_chats == [888]
    assert len(sent_calls) == 1
    assert "сброшены" in sent_calls[0]["json"]["text"]
