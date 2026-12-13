import asyncio
import html as html_lib
import re
import urllib.parse
import httpx
from hr_autopilot.schemas import PortfolioWork

NOISE_SECTION_PATTERN = re.compile(
    r"(установк|install|запуск|quickstart|лицензи|license|структур[аы]\s+проект|скрижал|боевой\s+лог|coming\s+soon|contributing)",
    re.IGNORECASE,
)
HTML_BOILERPLATE_PATTERN = re.compile(
    r"^(?:войти|регистрация|зарегистрироваться|подписаться|cookie|cookies|"
    r"политика\s+конфиденциальности|согласие\s+на\s+обработку|все\s+права\s+защищены|©\s*\d{4})",
    re.IGNORECASE,
)
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
MAX_FETCH_BYTES = 512 * 1024
RAW_GH_HOST = "https://raw.githubusercontent.com"
TOKEN_PATTERN = re.compile(r"[a-zа-яё0-9+#\-]{2,}")


def _tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    for token in TOKEN_PATTERN.findall(text.lower()):
        tokens.add(token)
        if "-" in token:
            for part in token.split("-"):
                if len(part) >= 2:
                    tokens.add(part)
    return tokens


def resolve_primary_profile_url(profile: dict) -> str:
    return str(profile.get("portfolio_profile") or "").strip()


def _strip_tags(raw: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", raw)
    cleaned = html_lib.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_markdown_text(raw_md: str) -> str:
    text = re.sub(r"<!--.*?-->", "", raw_md, flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def extract_relevant_doc_sections(
    details: str,
    query: str = "",
    max_sections: int = 2,
) -> str:
    if not details.strip():
        return ""

    sections: list[tuple[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in details.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line.lstrip("#").strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))

    meaningful = [
        (h, body)
        for h, body in sections
        if body and not NOISE_SECTION_PATTERN.search(h)
    ]
    if not meaningful:
        meaningful = [(h, body) for h, body in sections if body]

    if not query.strip():
        return "\n\n".join(body for _, body in meaningful[:max_sections])

    q_tokens = _tokenize(query)

    def _section_score(item: tuple[str, str]) -> tuple[int, int]:
        heading, body = item
        s_tokens = _tokenize(f"{heading} {body}")
        overlap = len(q_tokens & s_tokens)
        is_arch = 1 if re.search(r"(архитектур|стек|возможност|решен|pipeline|пайплайн|roadmap)", heading, re.I) else 0
        return (overlap, is_arch)

    ranked = sorted(meaningful, key=_section_score, reverse=True)
    return "\n\n".join(body for _, body in ranked[:max_sections])


def extract_readable_html_text(raw_html: str) -> str:
    cleaned = re.sub(
        r"<(script|style|noscript|svg|head|nav|header|footer|aside|form|button|iframe|canvas)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.S | re.I,
    )
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.S)
    cleaned = re.sub(r"<[^>]+>", "\n", cleaned)
    cleaned = html_lib.unescape(cleaned)

    seen: set[str] = set()
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = re.sub(r"[ \t]{2,}", " ", raw_line).strip()
        if len(line) < 12:
            continue
        if not re.search(r"[А-Яа-яЁёA-Za-z]{3,}", line):
            continue
        if HTML_BOILERPLATE_PATTERN.search(line):
            continue
        norm = line.lower()
        if norm in seen:
            continue
        seen.add(norm)
        lines.append(line)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


async def _fetch_text_limited(
    client: httpx.AsyncClient,
    url: str,
    max_bytes: int = MAX_FETCH_BYTES,
) -> str | None:
    try:
        async with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                return None
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                if not chunk:
                    continue
                remaining = max_bytes - total
                if remaining <= 0:
                    break
                chunks.append(chunk[:remaining])
                total += len(chunks[-1])
                if total >= max_bytes:
                    break
            raw_bytes = b"".join(chunks)
            encoding = resp.encoding or "utf-8"
            return raw_bytes.decode(encoding, errors="replace")
    except Exception:
        return None


def _is_github_profile_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url.strip())
    host = parsed.netloc.lower()
    if host != "github.com" and not host.endswith(".github.com"):
        return False
    segments = [s for s in parsed.path.split("/") if s]
    return len(segments) == 1


def _extract_github_repo_slug(repo_url: str) -> str | None:
    parsed = urllib.parse.urlparse(repo_url.strip())
    host = parsed.netloc.lower()
    if host != "github.com" and not host.endswith(".github.com"):
        return None
    segments = [s for s in parsed.path.split("/") if s]
    if len(segments) >= 2:
        return f"{segments[0]}/{segments[1]}"
    return None


def parse_github_pinned_html(raw_html: str, base_url: str = "https://github.com") -> list[PortfolioWork]:
    works: list[PortfolioWork] = []
    card_blocks = re.findall(
        r"<li[^>]*pinned-item-list-item[^>]*>(.*?)</li>",
        raw_html,
        flags=re.S | re.I,
    )

    for block in card_blocks:
        link_match = re.search(
            r'<a[^>]*href=["\'](/[^"\'#?]+)["\'][^>]*>(.*?)</a>',
            block,
            flags=re.S | re.I,
        )
        if not link_match:
            continue

        rel_href = link_match.group(1).strip()
        repo_url = urllib.parse.urljoin(base_url, rel_href)
        title = _strip_tags(link_match.group(2)) or rel_href.rstrip("/").split("/")[-1]

        desc_match = re.search(
            r'<p[^>]*pinned-item-desc[^>]*>(.*?)</p>',
            block,
            flags=re.S | re.I,
        )
        summary = _strip_tags(desc_match.group(1)) if desc_match else ""

        lang_match = re.search(
            r'itemprop=["\']programmingLanguage["\'][^>]*>(.*?)</',
            block,
            flags=re.S | re.I,
        )
        tags = [_strip_tags(lang_match.group(1))] if lang_match else []

        works.append(
            PortfolioWork(
                title=title,
                url=repo_url,
                summary=summary,
                tags=[t for t in tags if t],
                source="github_pinned",
            )
        )

    return works


def parse_opengraph_html(url: str, raw_html: str, fallback_title: str = "") -> PortfolioWork | None:
    def _meta(prop_or_name: str) -> str:
        pattern = re.compile(
            rf'<meta[^>]+(?:property|name)=["\']{re.escape(prop_or_name)}["\'][^>]+content=["\'](.*?)["\']|'
            rf'<meta[^>]+content=["\'](.*?)["\'][^>]+(?:property|name)=["\']{re.escape(prop_or_name)}["\']',
            flags=re.S | re.I,
        )
        m = pattern.search(raw_html)
        if not m:
            return ""
        return _strip_tags(m.group(1) or m.group(2) or "")

    title = _meta("og:title") or _meta("twitter:title")
    if not title:
        t_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.S | re.I)
        title = _strip_tags(t_match.group(1)) if t_match else fallback_title

    summary = _meta("og:description") or _meta("description")
    readable_body = extract_readable_html_text(raw_html)

    if not title and not summary and not readable_body:
        return None

    return PortfolioWork(
        title=title or fallback_title or url,
        url=url,
        summary=summary,
        details=readable_body,
        tags=[],
        source="opengraph",
    )


def build_manual_works_from_profile(profile: dict) -> list[PortfolioWork]:
    primary_url = resolve_primary_profile_url(profile)
    works: list[PortfolioWork] = []
    for name, raw_val in profile.get("portfolio_links", {}).items():
        val = str(raw_val).strip()
        url_match = re.search(r"https?://\S+", val)
        url = url_match.group(0).rstrip(").,;") if url_match else primary_url
        summary = val.replace(url, "").strip(" ()-—:") if url_match else val
        works.append(
            PortfolioWork(
                title=name,
                url=url,
                summary=summary,
                tags=[],
                source="manual",
            )
        )
    return works


async def _enrich_github_work_docs(client: httpx.AsyncClient, work: PortfolioWork) -> PortfolioWork:
    slug = _extract_github_repo_slug(work.url)
    if not slug:
        return work

    readme_url = f"{RAW_GH_HOST}/{slug}/HEAD/README.md"
    roadmap_url = f"{RAW_GH_HOST}/{slug}/HEAD/ROADMAP.md"

    readme_raw, roadmap_raw = await asyncio.gather(
        _fetch_text_limited(client, readme_url),
        _fetch_text_limited(client, roadmap_url),
    )

    sections: list[str] = []
    if readme_raw:
        cleaned_readme = clean_markdown_text(readme_raw)
        if cleaned_readme:
            sections.append(f"[README.md]\n{cleaned_readme}")
    if roadmap_raw:
        cleaned_roadmap = clean_markdown_text(roadmap_raw)
        if cleaned_roadmap:
            sections.append(f"[ROADMAP.md]\n{cleaned_roadmap}")

    if sections:
        work.details = "\n\n".join(sections)
    return work


async def fetch_portfolio_works(profile: dict, timeout: float = 15.0) -> list[PortfolioWork]:
    collected: list[PortfolioWork] = []
    seen_urls: set[str] = set()

    def _add(work: PortfolioWork) -> None:
        norm_url = work.url.rstrip("/")
        if norm_url and norm_url not in seen_urls:
            seen_urls.add(norm_url)
            collected.append(work)

    for manual in build_manual_works_from_profile(profile):
        _add(manual)

    profile_url = resolve_primary_profile_url(profile)
    if not profile_url:
        return collected

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=timeout,
    ) as client:
        page_html = await _fetch_text_limited(client, profile_url)
        if page_html:
            if _is_github_profile_url(profile_url):
                for pinned in parse_github_pinned_html(page_html):
                    _add(pinned)
            else:
                og_work = parse_opengraph_html(profile_url, page_html)
                if og_work:
                    _add(og_work)

        gh_works = [w for w in collected if _extract_github_repo_slug(w.url)]
        if gh_works:
            await asyncio.gather(*(_enrich_github_work_docs(client, w) for w in gh_works))

    return collected


def select_relevant_works(
    works: list[PortfolioWork],
    vacancy_context: str = "",
    limit: int = 3,
) -> list[PortfolioWork]:
    if not works:
        return []
    if not vacancy_context.strip():
        return works[:limit]

    vac_tokens = _tokenize(vacancy_context)

    def _score(work: PortfolioWork) -> tuple[int, int]:
        haystack = f"{work.title} {work.summary} {work.details} {' '.join(work.tags)}".lower()
        work_tokens = _tokenize(haystack)
        overlap = len(vac_tokens & work_tokens)
        has_rich_info = 1 if (work.details or work.summary) else 0
        return (overlap, has_rich_info)

    ranked = sorted(works, key=_score, reverse=True)
    return ranked[:limit]
