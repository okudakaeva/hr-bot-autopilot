import asyncio
import html as html_lib
import json
import re
import urllib.parse
import httpx
from pydantic import BaseModel, Field
from hr_autopilot.dictionary import TRAINING_PATTERNS


HH_SCHEME = "https"
HH_HOST = "hh.ru"
SEARCH_SEGMENTS = ("search", "vacancy")
VACANCY_SEGMENTS = ("vacancy",)
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class VacancyData(BaseModel):
    id: str
    title: str
    company: str
    salary: str = ""
    experience: str = ""
    schedule: str = ""
    training_perk: str = ""
    skills: list[str] = Field(default_factory=list)
    description: str = ""

    def to_context(self) -> str:
        parts = [f"Вакансия: {self.title} ({self.company}, ID {self.id})"]
        if self.salary:
            parts.append(f"Компенсация: {self.salary}")
        if self.experience:
            parts.append(f"Опыт: {self.experience}")
        if self.schedule:
            parts.append(f"График и формат: {self.schedule}")
        if self.training_perk:
            parts.append(f"Обучение: {self.training_perk}")
        if self.skills:
            parts.append(f"Ключевые навыки: {', '.join(self.skills)}")
        if self.description:
            parts.append(f"Описание:\n{self.description[:2500]}")
        return "\n".join(parts)


def _build_hh_url(segments: tuple[str, ...], params: dict[str, str] | None = None) -> str:
    path = "/" + "/".join(segments)
    qs = urllib.parse.urlencode(params) if params else ""
    return urllib.parse.urlunparse((HH_SCHEME, HH_HOST, path, "", qs, ""))


def extract_vacancy_id_from_text(text: str) -> str | None:
    m = re.search(r"vacancy/(\d+)", text)
    return m.group(1) if m else None


def extract_target_from_message(message: str) -> tuple[str | None, str | None]:
    target_title = None
    m_title = re.search(r"на\s+позицию\s+([^\n.!?]+)", message, re.IGNORECASE)
    if not m_title:
        m_title = re.search(r"ваканси[юяи]\s+[«\"']?([^\n.!?»\"']+)[»\"']?", message, re.IGNORECASE)
    if m_title:
        target_title = m_title.group(1).strip().rstrip(".")

    target_company = None
    if re.search(r"(гигарекрутер\s+сбера|сбербанк|сбер\b)", message, re.IGNORECASE):
        target_company = "сбер"
    else:
        m_comp = re.search(r"компани[ияю]\s+[«\"']?([А-Яа-яЁёA-Za-z0-9\s\-]+?)[»\"']?(?:[.,!?\n]|$)", message)
        if m_comp:
            target_company = m_comp.group(1).strip().lower()

    return target_title, target_company


def _parse_initial_state(raw_html: str) -> dict | list | None:
    m = re.search(
        r"<template[^>]*id=[\"']HH-Lux-InitialState[\"'][^>]*>(.*?)</template>",
        raw_html,
        re.S,
    )
    if not m:
        return None
    try:
        return json.loads(html_lib.unescape(m.group(1)))
    except Exception:
        return None


def _find_vacancy_node(obj) -> dict | None:
    if isinstance(obj, dict):
        if "name" in obj and ("company" in obj or "employer" in obj or "keySkills" in obj):
            if isinstance(obj.get("name"), str) and len(obj["name"]) > 2:
                return obj
        for v in obj.values():
            res = _find_vacancy_node(v)
            if res:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = _find_vacancy_node(item)
            if res:
                return res
    return None


def _format_field(val) -> str:
    if not val:
        return ""
    if isinstance(val, dict):
        return str(val.get("name") or val.get("title") or val)
    return str(val)


def extract_training_perk(description: str) -> str:
    if not description:
        return ""
    for pattern in TRAINING_PATTERNS:
        match = re.search(pattern, description, flags=re.IGNORECASE)
        if match:
            start = max(0, match.start() - 35)
            end = min(len(description), match.end() + 55)
            snippet = description[start:end]
            return re.sub(r"\s+", " ", snippet).strip(" .,;-•\n")
    return ""


def parse_vacancy_html(vacancy_id: str, raw_html: str) -> VacancyData | None:
    state = _parse_initial_state(raw_html)
    if not state:
        return None
    v = _find_vacancy_node(state)
    if not v:
        return None

    title = v.get("name", "")
    comp_obj = v.get("company") or v.get("employer") or {}
    company = comp_obj.get("name", "") if isinstance(comp_obj, dict) else str(comp_obj)
    skills = [s.get("name") if isinstance(s, dict) else str(s) for s in (v.get("keySkills") or [])]
    desc = re.sub(r"\n\s*\n+", "\n", re.sub(r"<[^>]+>", "\n", v.get("description") or "")).strip()

    return VacancyData(
        id=str(vacancy_id),
        title=title,
        company=company,
        salary=_format_field(v.get("compensation") or v.get("salary")),
        experience=_format_field(v.get("workExperience") or v.get("experience")),
        schedule=_format_field(v.get("workSchedule") or v.get("schedule")),
        training_perk=extract_training_perk(desc),
        skills=skills,
        description=desc,
    )


async def fetch_vacancy_by_id(client: httpx.AsyncClient, vacancy_id: str) -> VacancyData | None:
    url = _build_hh_url(VACANCY_SEGMENTS + (str(vacancy_id),))
    resp = await client.get(url)
    if resp.status_code != 200:
        return None
    return parse_vacancy_html(str(vacancy_id), resp.text)


async def resolve_vacancy_from_message(
    bot_message: str,
    max_candidates: int = 10,
    delay_seconds: float = 0.8,
) -> VacancyData | None:
    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=15.0,
    ) as client:
        direct_id = extract_vacancy_id_from_text(bot_message)
        if direct_id:
            return await fetch_vacancy_by_id(client, direct_id)

        target_title, target_company = extract_target_from_message(bot_message)
        if not target_title:
            return None

        clean_query = re.sub(r"[()/]", " ", target_title)
        clean_query = re.sub(r"\s+", " ", clean_query).strip()

        search_url = _build_hh_url(SEARCH_SEGMENTS, {"text": clean_query})
        search_resp = await client.get(search_url)
        if search_resp.status_code != 200:
            return None

        seen: set[str] = set()
        vac_ids: list[str] = []
        for vid in re.findall(r"vacancy/(\d+)", search_resp.text):
            if vid not in seen:
                seen.add(vid)
                vac_ids.append(vid)
                if len(vac_ids) >= max_candidates:
                    break

        t_title_lower = target_title.lower()
        t_comp_lower = (target_company or "").lower()

        for vid in vac_ids:
            vac = await fetch_vacancy_by_id(client, vid)
            if vac:
                title_match = t_title_lower in vac.title.lower()
                comp_match = (not t_comp_lower) or (t_comp_lower in vac.company.lower())
                if title_match and comp_match:
                    return vac
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

    return None
