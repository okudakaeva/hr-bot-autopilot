import html as html_lib
import re
import urllib.parse
import httpx
from hr_autopilot.schemas import PortfolioWork

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def resolve_primary_profile_url(profile: dict) -> str:
    """Возвращает основную ссылку на витрину кандидата (portfolio_profile или legacy github_profile)."""
    return str(
        profile.get("portfolio_profile")
        or profile.get("github_profile")
        or ""
    ).strip()


def _strip_tags(raw: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", raw)
    cleaned = html_lib.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_github_profile_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url.strip())
    host = parsed.netloc.lower()
    if host != "github.com" and not host.endswith(".github.com"):
        return False
    segments = [s for s in parsed.path.split("/") if s]
    return len(segments) == 1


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
    """Универсальный парсер OpenGraph/meta-тегов для любых сайтов, блогов и портфолио."""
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
    if not title and not summary:
        return None

    return PortfolioWork(
        title=title or fallback_title or url,
        url=url,
        summary=summary,
        tags=[],
        source="opengraph",
    )


def build_manual_works_from_profile(profile: dict) -> list[PortfolioWork]:
    """Преобразует статический словарь portfolio_links из профиля в список PortfolioWork."""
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


async def fetch_portfolio_works(profile: dict, timeout: float = 12.0) -> list[PortfolioWork]:
    """Собирает работы из основной витрины (portfolio_profile), соцсетей и ручного portfolio_links."""
    collected: list[PortfolioWork] = []
    seen_urls: set[str] = set()

    def _add(work: PortfolioWork) -> None:
        norm_url = work.url.rstrip("/")
        if norm_url and norm_url not in seen_urls:
            seen_urls.add(norm_url)
            collected.append(work)

    for manual in build_manual_works_from_profile(profile):
        _add(manual)

    urls_to_fetch: list[str] = []
    primary_url = resolve_primary_profile_url(profile)
    if primary_url:
        urls_to_fetch.append(primary_url)
    for extra_url in profile.get("social_profiles", []):
        if str(extra_url).strip():
            urls_to_fetch.append(str(extra_url).strip())

    if not urls_to_fetch:
        return collected

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=timeout,
    ) as client:
        for url in urls_to_fetch:
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    continue
                if _is_github_profile_url(url):
                    for pinned in parse_github_pinned_html(resp.text):
                        _add(pinned)
                else:
                    og_work = parse_opengraph_html(url, resp.text)
                    if og_work:
                        _add(og_work)
            except Exception:
                continue

    return collected


def select_relevant_works(
    works: list[PortfolioWork],
    vacancy_context: str = "",
    limit: int = 3,
) -> list[PortfolioWork]:
    """Ранжирует кейсы и проекты по релевантности к тексту вакансии."""
    if not works:
        return []
    if not vacancy_context.strip():
        return works[:limit]

    vac_tokens = {
        tok for tok in re.findall(r"[a-zа-яё0-9+#\-]{2,}", vacancy_context.lower())
    }

    def _score(work: PortfolioWork) -> tuple[int, int]:
        haystack = f"{work.title} {work.summary} {' '.join(work.tags)}".lower()
        work_tokens = set(re.findall(r"[a-zа-яё0-9+#\-]{2,}", haystack))
        overlap = len(vac_tokens & work_tokens)
        has_summary = 1 if work.summary else 0
        return (overlap, has_summary)

    ranked = sorted(works, key=_score, reverse=True)
    return ranked[:limit]
