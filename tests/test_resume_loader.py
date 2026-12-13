from pathlib import Path
from hr_autopilot import resume_loader


def test_load_resume_texts_caches_by_file_metadata(tmp_path: Path, monkeypatch) -> None:
    resume_loader._pdf_cache.clear()
    pdf_a = tmp_path / "python_ai.pdf"
    pdf_a.write_bytes(b"%PDF-1.4 stub")

    calls: list[Path] = []

    def fake_extract(path: Path) -> str:
        calls.append(path)
        return "Python   FastAPI\n\nLangGraph   AI Agents"

    monkeypatch.setattr(resume_loader, "_extract_pdf_text", fake_extract)

    first = resume_loader.load_resume_texts(tmp_path)
    second = resume_loader.load_resume_texts(tmp_path)

    assert len(calls) == 1
    assert first == second
    assert first == [("python_ai", "Python FastAPI\nLangGraph AI Agents")]


def test_select_relevant_resume_picks_best_token_overlap() -> None:
    resumes = [
        ("frontend_ts", "TypeScript React Vite Redux CSS HTML"),
        ("python_ai", "Python FastAPI LangGraph Pydantic RAG LLM"),
    ]

    picked = resume_loader.select_relevant_resume(
        resumes,
        vacancy_context="Ищем Python AI Engineer со стеком LangGraph и RAG",
        max_chars=200,
    )

    assert picked.startswith("[Резюме: python_ai]\n")
    assert "LangGraph" in picked


def test_load_resume_texts_returns_empty_for_missing_dir(tmp_path: Path) -> None:
    assert resume_loader.load_resume_texts(tmp_path / "does_not_exist") == []
