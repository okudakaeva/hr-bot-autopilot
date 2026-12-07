import pytest
import httpx
from hr_autopilot.portfolio_loader import (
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
      <body></body>
    </html>
    """
    work = parse_opengraph_html("https://example.com", html)
    assert work is not None
    assert work.title == "Кейс: Дизайн-система финтех-платформы"
    assert "компонентной библиотеки" in work.summary
    assert work.source == "opengraph"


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
        return httpx.Response(200, text=gh_html)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    profile = {
        "portfolio_profile": "https://github.com" + "/alex-candidate",
        "portfolio_links": {
            "Product Case": "https://example.com (Архитектура и дизайн системы)",
        },
    }
    works = await fetch_portfolio_works(profile)
    assert len(works) == 2
    assert {w.title for w in works} == {"semantic-reader", "Product Case"}
