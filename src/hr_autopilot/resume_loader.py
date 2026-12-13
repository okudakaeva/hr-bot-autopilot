from pathlib import Path
import re
from hr_autopilot.portfolio_loader import _tokenize
from pypdf import PdfReader

DEFAULT_RESUMES_DIR = Path(__file__).resolve().parents[2] / "data" / "resumes"
_pdf_cache: dict[tuple[Path, int, int], str] = {}


def _extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _normalize_resume_text(raw_text: str) -> str:
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def load_resume_texts(resumes_dir: Path | None = None) -> list[tuple[str, str]]:
    target_dir = resumes_dir or DEFAULT_RESUMES_DIR
    if not target_dir.exists():
        return []

    loaded: list[tuple[str, str]] = []
    for pdf_path in sorted(target_dir.glob("*.pdf")):
        resolved = pdf_path.resolve()
        stat = resolved.stat()
        cache_key = (resolved, stat.st_mtime_ns, stat.st_size)
        text = _pdf_cache.get(cache_key)
        if text is None:
            text = _normalize_resume_text(_extract_pdf_text(resolved))
            _pdf_cache[cache_key] = text
        if text:
            loaded.append((pdf_path.stem, text))
    return loaded


def select_relevant_resume(
    resumes: list[tuple[str, str]],
    vacancy_context: str = "",
    max_chars: int = 4500,
) -> str:
    if not resumes:
        return ""
    if len(resumes) == 1 or not vacancy_context.strip():
        name, text = resumes[0]
        return f"[Резюме: {name}]\n{text[:max_chars]}"

    vac_tokens = _tokenize(vacancy_context)
    best_name, best_text = max(
        resumes,
        key=lambda item: len(vac_tokens & _tokenize(f"{item[0]} {item[1]}")),
    )
    return f"[Резюме: {best_name}]\n{best_text[:max_chars]}"
