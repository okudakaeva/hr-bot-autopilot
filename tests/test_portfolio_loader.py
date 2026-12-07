import pytest
import httpx
from hr_autopilot.dialog_service import ScreeningSessionManager
from hr_autopilot.portfolio_loader import (
    MAX_FETCH_BYTES,
    clean_markdown_text,
    extract_readable_html_text,
    extract_relevant_doc_sections,
    fetch_portfolio_works,
    parse_github_pinned_html,
    parse_opengraph_html,
    select_relevant_works,
)
from hr_autopilot.schemas import PortfolioWork


def test_parse_github_pinned_html_extracts_repos():
    sample_html = """
    <ol class="d-flex flex-wrap list-style-none gutter-condensed mb-4">
      <li class="mb-3 d-flex flex-content-stretch col-12 col-md-6 col-lg-6 pinned-item-list-item">
        <div class="Box pinned-item-list-item-content">
          <a href="/alex-candidate/agent-orchestrator" class="text-bold">
            <span class="repo">agent-orchestrator</span>
          </a>
          <p class="pinned-item-desc color-fg-muted text-small mt-2 mb-0">
            Детерминированный LangGraph-агент для автоматизации диалогов
          </p>
          <p class="mb-0 f6 color-fg-muted">
            <span itemprop="programmingLanguage">Python</span>
          </p>
        </div>
      </li>
      <li class="pinned-item-list-item">
        <a href="/alex-candidate/ui-canvas-engine"><span class="repo">ui-canvas-engine</span></a>
        <p class="pinned-item-desc">Нативный декларативный графический движок</p>
        <span itemprop="programmingLanguage">TypeScript</span>
      </li>
    </ol>
    """
    works = parse_github_pinned_html(sample_html)
    assert len(works) == 2
    assert works[0].title == "agent-orchestrator"
    assert works[0].url.endswith("/alex-candidate/agent-orchestrator")
    assert "LangGraph" in works[0].summary
    assert works[0].tags == ["Python"]
    assert works[1].title == "ui-canvas-engine"
    assert works[1].tags == ["TypeScript"]


def test_parse_opengraph_html_for_non_code_showcase():
    html = """
    <html>
      <head>
        <meta property="og:title" content="Кейс: Дизайн-система финтех-платформы" />
        <meta property="og:description" content="Проектирование UX/UI и компонентной библиотеки с нуля." />
      </head>
      <body><p>Детальный разбор компонентов и токенов.</p></body>
    </html>
    """
    work = parse_opengraph_html("https://example.com", html)
    assert work is not None
    assert work.title == "Кейс: Дизайн-система финтех-платформы"
    assert "компонентной библиотеки" in work.summary
    assert "Детальный разбор компонентов" in work.details
    assert work.source == "opengraph"


def test_clean_markdown_strips_badges_and_comments():
    raw_md = """
    <!-- hidden comment -->
    # Project Title
    ![Badge](https://example.com)
    [![Clickable](https://example.com)](https://example.com)
    Архитектура построена на **SOLID** и нативных ES-модулях.
    """
    cleaned = clean_markdown_text(raw_md)
    assert "hidden comment" not in cleaned
    assert "badge.svg" not in cleaned
    assert "Архитектура построена на **SOLID** и нативных ES-модулях." in cleaned


def test_extract_readable_html_strips_scripts_and_styles():
    raw_html = """
    <html>
      <head><style>.cls { color: red; }</style><script>alert(1)</script></head>
      <body><h1>Дизайн-система</h1><p>Компоненты и токены.</p></body>
    </html>
    """
    text = extract_readable_html_text(raw_html)
    assert "alert(1)" not in text
    assert "color: red" not in text
    assert "Дизайн-система" in text
    assert "Компоненты и токены." in text


def test_select_relevant_works_prioritizes_matching_vacancy():
    works = [
        PortfolioWork(
            title="landing-layout-kit",
            url="https://example.com",
            summary="Адаптивная вёрстка на SCSS",
            tags=["SCSS"],
        ),
        PortfolioWork(
            title="agent-orchestrator",
            url="https://example.com",
            summary="Агентный пайплайн на LangGraph, FastAPI и Pydantic v2",
            tags=["Python"],
        ),
    ]
    ranked = select_relevant_works(works, vacancy_context="Ищем Python AI Engineer со знанием LangGraph", limit=1)
    assert len(ranked) == 1
    assert ranked[0].title == "agent-orchestrator"


@pytest.mark.asyncio
async def test_fetch_portfolio_works_combines_profile_and_manual_links(monkeypatch):
    gh_html = """
    <ul>
      <li class="pinned-item-list-item">
        <a href="/alex-candidate/semantic-reader">semantic-reader</a>
        <p class="pinned-item-desc">Движок разметки смыслов на TypeScript</p>
        <span itemprop="programmingLanguage">TypeScript</span>
      </li>
    </ul>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith(("/README.md", "/ROADMAP.md")):
            return httpx.Response(404)
        return httpx.Response(200, text=gh_html)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    profile = {
        "portfolio_profile": "https://github.com/alex-candidate",
        "portfolio_links": {
            "Product Case": "https://example.com (Архитектура и дизайн системы)",
        },
    }
    works = await fetch_portfolio_works(profile)
    assert len(works) == 2
    assert {w.title for w in works} == {"semantic-reader", "Product Case"}


@pytest.mark.asyncio
async def test_fetch_portfolio_enriches_github_readme_and_roadmap(monkeypatch):
    gh_html = """
    <ul>
      <li class="pinned-item-list-item">
        <a href="/alex-candidate/canvas-engine">canvas-engine</a>
        <p class="pinned-item-desc">Графический движок</p>
        <span itemprop="programmingLanguage">TypeScript</span>
      </li>
    </ul>
    """
    readme_md = "# Canvas Engine\n![Perf](https://example.com)\nИспользует Hexagonal Architecture и Web Components."
    roadmap_md = "# Roadmap\n- Релиз v1.2: трёхслойный холст и плавный скроллинг."

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/README.md"):
            return httpx.Response(200, text=readme_md)
        if url.endswith("/ROADMAP.md"):
            return httpx.Response(200, text=roadmap_md)
        return httpx.Response(200, text=gh_html)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    works = await fetch_portfolio_works({"portfolio_profile": "https://github.com" + "/alex-candidate"})
    assert len(works) == 1
    assert "Hexagonal Architecture" in works[0].details
    assert "трёхслойный холст" in works[0].details
    assert "p.svg" not in works[0].details

    ranked = select_relevant_works(works, vacancy_context="Ищем архитектора на Web Components", limit=1)
    assert ranked[0].title == "canvas-engine"


@pytest.mark.asyncio
async def test_fetch_portfolio_truncates_oversized_html_at_512kb(monkeypatch):
    oversized_body = "<html><body><p>" + ("A" * (MAX_FETCH_BYTES + 50_000)) + "</p></body></html>"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=oversized_body)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    works = await fetch_portfolio_works({"portfolio_profile": "https://example.com"})
    assert len(works) == 1
    assert len(works[0].details.encode("utf-8")) <= MAX_FETCH_BYTES


@pytest.mark.asyncio
async def test_session_manager_invalidate_portfolio_cache(monkeypatch):
    import hr_autopilot.dialog_service as ds_mod

    version = 0

    async def fake_fetch(profile: dict) -> list[PortfolioWork]:
        nonlocal version
        version += 1
        return [PortfolioWork(title=f"repo-v{version}", url="https://example.com")]

    monkeypatch.setattr(ds_mod, "fetch_portfolio_works", fake_fetch)

    manager = ScreeningSessionManager()
    w1 = await manager.get_portfolio_works()
    assert w1[0].title == "repo-v1"

    w2 = await manager.get_portfolio_works()
    assert w2[0].title == "repo-v1"

    manager.invalidate_portfolio_cache()
    w3 = await manager.get_portfolio_works()
    assert w3[0].title == "repo-v2"


def test_extract_relevant_doc_sections_filters_noise_and_picks_matching_sections():
    raw_md = """
## Установка и запуск
```bash
pip install -e .
uvicorn hr_autopilot.api:app --reload
```

## Архитектура пайплайна (LangGraph)
Пайплайн построен как детерминированный граф состояний на FastAPI, Pydantic v2 и LangGraph с циклом self-correction.

## Скрижали боевого лога
Отказ предоставить сведения о переработках формирует чёрный ящик.
"""
    cleaned = clean_markdown_text(raw_md)
    assert "pip install" not in cleaned

    focused = extract_relevant_doc_sections(
        cleaned,
        query="Расскажите про архитектуру на FastAPI и LangGraph",
        max_sections=1,
    )
    assert "Архитектура пайплайна" in focused
    assert "детерминированный граф состояний" in focused
    assert "Скрижали" not in focused
    assert "Установка" not in focused

def test_extract_readable_html_text_strips_navigation_and_boilerplate():
    dirty_html = """
    <html>
      <head><title>Portfolio</title></head>
      <body>
        <header><nav><a href="/login">Войти</a><a href="/reg">Регистрация</a></nav></header>
        <main>
          <h1>Архитектор сложных веб-приложений и AI-агентов</h1>
          <p>Проектирование модульных фронтенд-систем на TypeScript и детерминированных графов на Python.</p>
          <p>Проектирование модульных фронтенд-систем на TypeScript и детерминированных графов на Python.</p>
        </main>
        <footer>
          <p>Политика конфиденциальности и использование cookie</p>
          <p>© 2026 Все права защищены</p>
        </footer>
      </body>
    </html>
    """
    cleaned = extract_readable_html_text(dirty_html)

    assert "Архитектор сложных веб-приложений" in cleaned
    assert cleaned.count("Проектирование модульных фронтенд-систем") == 1
    assert "Войти" not in cleaned
    assert "cookie" not in cleaned.lower()
    assert "Все права защищены" not in cleaned
