import pytest
import hr_autopilot.graph as graph_mod


@pytest.fixture(autouse=True)
def isolate_logs_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_mod, "LOGS_DIR", tmp_path / "logs")
