from dataclasses import dataclass
from pathlib import Path
import re
from pypdf import PdfReader
from hr_autopilot.dictionary import load_role_matching_rules
from hr_autopilot.portfolio_loader import _tokenize

DEFAULT_RESUMES_DIR = Path(__file__).resolve().parents[2] / "data" / "resumes"
_pdf_cache: dict[tuple[Path, int, int], str] = {}

@dataclass(frozen=True)
class LoadedResume:
    role_key: str
    text: str
    is_master: bool = False
    default_role: bool = False


@dataclass(frozen=True)
class ResolvedResumeBundle:
    master_text: str
    active_mask_key: str
    active_mask_text: str


def _expand_domain_tokens(tokens: set[str], synonyms: dict[str, frozenset[str]]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        if tok in synonyms:
            expanded.update(synonyms[tok])
    return expanded


def _extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _normalize_resume_text(raw_text: str) -> str:
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _read_cached_pdf(pdf_path: Path) -> str:
    resolved = pdf_path.resolve()
    stat = resolved.stat()
    cache_key = (resolved, stat.st_mtime_ns, stat.st_size)
    text = _pdf_cache.get(cache_key)
    if text is None:
        text = _normalize_resume_text(_extract_pdf_text(resolved))
        _pdf_cache[cache_key] = text
    return text

def load_master_notes(resumes_dir: Path | None = None) -> str:
    notes_path = (resumes_dir or DEFAULT_RESUMES_DIR) / "master_notes.md"
    if not notes_path.exists():
        return ""
    return _normalize_resume_text(notes_path.read_text(encoding="utf-8"))

def load_resumes(resumes_dir: Path | None = None) -> list[LoadedResume]:
    target_dir = resumes_dir or DEFAULT_RESUMES_DIR
    if not target_dir.exists():
        return []

    items: list[LoadedResume] = []
    for pdf_path in sorted(target_dir.glob("*.pdf")):
        text = _read_cached_pdf(pdf_path)
        if not text:
            continue
        stem = pdf_path.stem.strip().lower()
        is_master = stem == "master"
        default_role = (not is_master) and stem == "default"
        items.append(
            LoadedResume(
                role_key=stem,
                text=text,
                is_master=is_master,
                default_role=default_role,
            )
        )
    return items


def _extract_mask_sections(text: str) -> tuple[str, str, str]:
    title_match = re.search(
        r"Желаемая должность[^\n]*\n(.+?)(?:\nСпециализации:|\nТип занятости:|\nОпыт работы|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    skills_match = re.search(
        r"\nНавыки\s+(.+?)(?:\nДополнительная информация|\nОбо мне|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    title_part = title_match.group(1) if title_match else text[:400]
    skills_part = skills_match.group(1) if skills_match else ""
    return title_part, skills_part, text


def _score_mask(
    mask: LoadedResume,
    vac_tokens: set[str],
    generic_tokens: frozenset[str],
    synonyms: dict[str, frozenset[str]],
) -> int:
    if not vac_tokens:
        return 0
    expanded_vac = _expand_domain_tokens(vac_tokens, synonyms)
    title_part, skills_part, full_text = _extract_mask_sections(mask.text)
    title_tokens = _expand_domain_tokens(_tokenize(f"{mask.role_key} {title_part}"), synonyms)
    skills_tokens = _expand_domain_tokens(_tokenize(skills_part), synonyms)
    body_tokens = _expand_domain_tokens(_tokenize(full_text), synonyms)

    title_overlap = expanded_vac & title_tokens
    specific_title_hits = len(title_overlap - generic_tokens)
    generic_title_hits = len(title_overlap & generic_tokens)

    skills_hits = len(expanded_vac & skills_tokens)
    body_hits = len(expanded_vac & body_tokens)
    return specific_title_hits * 5 + generic_title_hits + skills_hits * 3 + body_hits


def resolve_resume_bundle(
    resumes: list[LoadedResume],
    vacancy_context: str = "",
    min_score: int = 4,
    max_mask_chars: int = 6500,
    max_master_chars: int = 6500,
) -> ResolvedResumeBundle:
    master = next((r for r in resumes if r.is_master), None)
    masks = [r for r in resumes if not r.is_master]
    notes_text = load_master_notes()
    combined_master = "\n\n".join(
        part for part in (notes_text, master.text if master else "") if part
    )
    master_text = combined_master[:max_master_chars]

    if not masks:
        return ResolvedResumeBundle(
            master_text=master_text,
            active_mask_key="master" if master else "",
            active_mask_text="",
        )

    default_mask = next((m for m in masks if m.default_role), masks[0])
    vac_tokens = _tokenize(vacancy_context)
    if not vac_tokens:
        chosen = default_mask
    else:
        generic_tokens, synonyms = load_role_matching_rules()
        scored = [(m, _score_mask(m, vac_tokens, generic_tokens, synonyms)) for m in masks]
        best_mask, best_score = max(scored, key=lambda pair: (pair[1], pair[0].default_role))
        chosen = best_mask if best_score >= min_score else default_mask

    return ResolvedResumeBundle(
        master_text=master_text,
        active_mask_key=chosen.role_key,
        active_mask_text=chosen.text[:max_mask_chars],
    )
