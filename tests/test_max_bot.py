from hr_autopilot.max_bot import _resolve_ssl_verify


def test_resolve_ssl_verify_defaults_to_true(monkeypatch):
    monkeypatch.delenv("MAX_SSL_CA_BUNDLE", raising=False)
    assert _resolve_ssl_verify() is True


def test_resolve_ssl_verify_uses_custom_ca_bundle(monkeypatch):
    monkeypatch.setenv("MAX_SSL_CA_BUNDLE", "/etc/ssl/certs/mincifry.pem")
    assert _resolve_ssl_verify() == "/etc/ssl/certs/mincifry.pem"
