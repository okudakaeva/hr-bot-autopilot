from pathlib import Path
from hr_autopilot import resume_loader


def test_load_resumes_caches_by_file_metadata(tmp_path: Path, monkeypatch) -> None:
    resume_loader._pdf_cache.clear()
    pdf_a = tmp_path / "ai_engineer.pdf"
    pdf_a.write_bytes(b"%PDF-1.4 stub")

    calls: list[Path] = []

    def fake_extract(path: Path) -> str:
        calls.append(path)
        return "Python   FastAPI\n\nLangGraph   AI Agents"

    monkeypatch.setattr(resume_loader, "_extract_pdf_text", fake_extract)

    first = resume_loader.load_resumes(tmp_path)
    second = resume_loader.load_resumes(tmp_path)

    assert len(calls) == 1
    assert first == second
    assert first == [
        resume_loader.LoadedResume(
            role_key="ai_engineer",
            text="Python FastAPI\nLangGraph AI Agents",
            is_master=False,
            default_role=False,
        )
    ]


def test_resolve_resume_bundle_uses_default_mask_on_unrelated_vacancy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(resume_loader, "DEFAULT_RESUMES_DIR", tmp_path)
    resumes = [
        resume_loader.LoadedResume("master", "Полный опыт 20 лет", is_master=True),
        resume_loader.LoadedResume(
            "default",
            "Желаемая должность\nСистемный аналитик\nНавыки UML BPMN SQL",
            default_role=True,
        ),
        resume_loader.LoadedResume(
            "ai_engineer",
            "Желаемая должность\nAI Engineer\nНавыки Python LangGraph RAG LLM",
        ),
    ]

    ai_bundle = resume_loader.resolve_resume_bundle(resumes, vacancy_context="Python LangGraph RAG")
    assert ai_bundle.active_mask_key == "ai_engineer"
    assert "Полный опыт 20 лет" in ai_bundle.master_text

    copywriter_bundle = resume_loader.resolve_resume_bundle(
        resumes,
        vacancy_context="Копирайтер статей для блога про путешествия",
    )
    assert copywriter_bundle.active_mask_key == "default"
    assert "Системный аналитик" in copywriter_bundle.active_mask_text


def test_resolve_resume_bundle_prepends_master_notes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(resume_loader, "DEFAULT_RESUMES_DIR", tmp_path)
    (tmp_path / "master_notes.md").write_text(
        "Git и GitFlow.\n\n11-й инженерный разряд по ЕТКС.",
        encoding="utf-8",
    )
    resumes = [
        resume_loader.LoadedResume("master", "Архивное резюме", is_master=True),
        resume_loader.LoadedResume("default", "Желаемая должность\nPython Developer", default_role=True),
    ]

    bundle = resume_loader.resolve_resume_bundle(resumes, vacancy_context="Python")
    assert bundle.master_text.startswith("Git и GitFlow.\n11-й инженерный разряд по ЕТКС.")
    assert "Архивное резюме" in bundle.master_text


def test_load_resumes_returns_empty_for_missing_dir(tmp_path: Path) -> None:
    assert resume_loader.load_resumes(tmp_path / "does_not_exist") == []


def test_resolve_resume_bundle_prefers_ai_mask_over_generic_developer_title(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(resume_loader, "DEFAULT_RESUMES_DIR", tmp_path)
    resumes = [
        resume_loader.LoadedResume(
            role_key="senior_angular",
            text=(
                "Желаемая должность и зарплата\n"
                "Senior Angular Developer / Старший фронтенд-разработчик\n"
                "Навыки Angular TypeScript RxJS Signals REST API"
            ),
        ),
        resume_loader.LoadedResume(
            role_key="ai_engineer",
            text=(
                "Желаемая должность и зарплата\n"
                "AI Engineer / Solution & LLM Architect (Python, LangGraph)\n"
                "Навыки Python LangGraph LLM AI Agents Guardrails FastAPI Pydantic RAG"
            ),
        ),
    ]
    bundle = resume_loader.resolve_resume_bundle(
        resumes,
        vacancy_context="Вакансия: Разработчик ИИ агентов (СБЕР, ID 140865885)",
    )
    assert bundle.active_mask_key == "ai_engineer"

