from functools import lru_cache
import json
from pathlib import Path
import re
from hr_autopilot.schemas import QuestionIntent

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROFILE_PATH = DATA_DIR / "candidate_profile.json"
EXAMPLE_PROFILE_PATH = DATA_DIR / "candidate_profile.example.json"
PROMPTS_PATH = DATA_DIR / "prompts.json"
EXAMPLE_PROMPTS_PATH = DATA_DIR / "prompts.example.json"
SLANG_DICT_PATH = DATA_DIR / "slang_dictionary.json"
EXAMPLE_SLANG_DICT_PATH = DATA_DIR / "slang_dictionary.example.json"

PROFANITY_PATTERN = re.compile(r"\b(ху[йяеи]|пизд|еб[ауио]|бля)", re.IGNORECASE)

KEYBOARD_WHITELIST = re.compile(
    r"[^А-Яа-яЁёA-Za-z0-9\s.,!?;:\-()\"'/@#%&*+=_<>[\]{}|\\~^$№]"
)

IGNORE_PATTERN = re.compile(
    r"(пока\s+можно\s+ничего\s+не\s+писать|поделились\s+контактом|"
    r"не\s+нашли\s+откликов|спасибо\s+за\s+обратную\s+связь|"
    r"выберите\s+тему\s+через\s+/start|сейчас\s+у\s+вас\s+нет\s+активного\s+диалога|"
    r"актуальными\s+вакансиями\s+вы\s+всегда\s+можете\s+ознакомиться|"
    r"техническая\s+неполадка|попробуйте\s+написать\s+мне\s+немного\s+позже|"
    r"по\s+какой\s+из\s+них\s+вы\s+хотели\s+бы\s+продолжить\s+диалог|"
    r"пожалуйста,\s+оцените\s+мою\s+работу)",
    re.IGNORECASE,
)

BOT_CLOSING_PATTERN = re.compile(
    r"(спасибо\s+за\s+интервью|диалог\s+по\s+вакансии\s+завершился)",
    re.IGNORECASE,
)

NEW_VACANCY_PATTERN = re.compile(
    r"(на\s+связи\s+гигарекрутер\s+сбера|давайте\s+продолжим\s+общение\s+по\s+вакансии)",
    re.IGNORECASE,
)

EVASION_PATTERN = re.compile(
    r"(?:"
    r"нет\s+(?:информаци|данных|деталей)|"
    r"информаци[ия]\s+(?:о|об|по)\s+[^.!?\n]{1,60}\s+нет|"
    r"не\s+(?:располага[юем]|указан[оаы]?|описан[оаы]?)|"
    r"уточн\w+(?:\s+[\wа-яё-]+){0,3}\s+(?:на\s+(?:собеседован|интервью|встреч|следующем\s+этапе)|у\s+(?:рекрутера|руководителя|лида|команды))|"
    r"обсуждается\s+(?:индивидуально|на\s+интервью|с\s+рекрутером)"
    r")",
    re.IGNORECASE,
)

MOTIVATION_PATTERNS: tuple[str, ...] = (
    r"почему\s+рассматрива",
    r"чем\s+(?:вас\s+)?заинтересовал",
    r"мотивац",
    r"почему\s+именно\s+мы",
    r"причин[аы]\s+поиска",
    r"что\s+привлекло",
    r"как\s+вы\s+относит",
    r"вне\s+классической",
)

CANDIDATE_QUESTION_PATTERNS: tuple[str, ...] = (
    r"остались\s+ли\s+у\s+вас",
    r"вопросы\s+ко\s+мне",
    r"ваши\s+вопросы",
    r"что\s+бы\s+вы\s+хотели\s+узнать",
    r"есть\s+ли\s+вопросы",
)

DEFAULT_TECH_STACK_KEYWORDS: tuple[str, ...] = (
    r"опыт",
    r"стек",
    r"навык",
    r"коммерческ",
    r"портфолио",
    r"кейс",
    r"проект",
    r"продукт",
    r"владеет",
    r"работаете",
    r"применял",
    r"использовал",
    r"оптимизир",
    r"метрик",
    r"модел",
    r"бустинг",
    r"библиотек",
    r"инструмент",
    r"методик",
    r"методолог",
    r"задач",
    r"экспертиз",
)

INTENT_PATTERNS: tuple[tuple[QuestionIntent, re.Pattern[str]], ...] = (
    (QuestionIntent.MOTIVATION, re.compile("|".join(MOTIVATION_PATTERNS), re.IGNORECASE)),
    (
        QuestionIntent.GREETING,
        re.compile(
            r"(удобно\s+(?:ли|прямо\s+сейчас)|готовы\s+ответить|начн[её]м|пообщаться|"
            r"(?:пару|несколько)\s+вопросов|уделить\s+время)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.CANDIDATE_QUESTIONS,
        re.compile("|".join(CANDIDATE_QUESTION_PATTERNS), re.IGNORECASE),
    ),
    (
        QuestionIntent.FORMAL_CHECK,
        re.compile(
            r"(диплом|образован|вуз|университет|бакалавр|магистр|специалитет|академ|гражданств|оформлени|тк\s+рф)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.SALARY,
        re.compile(
            r"(?<!\w)(?:зарплат|заработн|оплат|доход|ожидан|вилк|финанс|компенсац|оклад|net|gross|вознагражден\w*(?!.*(?:reward|агент|модел)))",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.TECH_STACK,
        re.compile(
            r"(опыт|стек|навык|коммерческ|портфолио|кейс|проект|продукт)",
            re.IGNORECASE,
        ),
    ),
)

COURTESY_QUESTION_PATTERNS: tuple[str, ...] = (
    r"удобно\s+прямо\s+сейчас",
    r"готовы\s+продолжить",
    r"чем\s+(?:вас\s+)?заинтересовал\w*\s+(?:данная|эта|наша)\s+(?:вакансия|позиция)",
    *CANDIDATE_QUESTION_PATTERNS,
)

NON_QUESTION_PROMPT_PATTERN = re.compile(
    "|".join(COURTESY_QUESTION_PATTERNS),
    re.IGNORECASE,
)

URL_MASK_PATTERN = re.compile(
    r"https?://[^\s)\"']+|(?:github|gitlab|hh)\.com/[^\s)\"']+",
    re.IGNORECASE,
)

TYPOGRAPHY_REPLACEMENTS: dict[str, str] = {
    "«": '"',
    "»": '"',
    "„": '"',
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "—": "-",
    "–": "-",
    "−": "-",
    "…": "...",
    "\u00a0": " ",
    "\u202f": " ",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    "\u00ad": "",
}

GENITIVE_TRIGGERS = re.compile(
    r"(?:^|\s)(?:для|без|из|от|до|после|вокруг|внутри|на уровне)\s+$", 
    re.IGNORECASE
)
ACCUSATIVE_TRIGGERS = re.compile(
    r"(?:^|\s)(?:через|про|под|настраиваю|пишу|делаю|дергаю|дёргаю|вызываю|закрываю|поднимаю|собираю|развиваю|создаю|проектирую|внедряю)\s+$",
    re.IGNORECASE,
)
INSTRUMENTAL_TRIGGERS = re.compile(
    r"(?:^|\s)(?:с|со|между|перед|над|под)\s+$", 
    re.IGNORECASE
)
PREPOSITIONAL_TRIGGERS = re.compile(
    r"(?:^|\s)(?:на|в|во|о|об|обо|при)\s+$", 
    re.IGNORECASE
)

INTERNAL_IDENTIFIER_PATTERN = re.compile(
    r"\b(?:TECH_QUIZ_OVERLOAD|CLOSING_AUDIT|CANDIDATE_QUESTIONS|FORMAL_CHECK|TECH_STACK|"
    r"GREETING|SALARY|MOTIVATION|UNKNOWN|IGNORE|[A-Z]{2,}(?:_[A-Z0-9]{2,})+)\b"
)

GREEDY_PAWS_PATTERN = re.compile(
    r"(?:"
    r"(?<!\w)(?:оплат|зарплат|заработн|доход|компенсац|оклад|вилк)|"
    r"(?<!\w)плат[аыуе](?!\w)|"
    r"(?<!\w)вознагражден\w*(?!.*(?:reward|агент|модел))"
    r")",
    re.IGNORECASE,
)

TRAINING_PATTERNS = [
    r"(корпоративн\w+\s+университет\w*|сберуниверситет\w*|образовательн\w+\s+программ\w*|внутренн\w+\s+обучен\w+|менторств\w+|наставничеств\w+|обучаем\s+с\s+нуля|готов\w+\s+обучать)"
]

HR_REMOTE_MENTION_PATTERN = re.compile(
    r"(удалёнк|удаленк|удалённо|удаленно|дистанционн)",
    re.IGNORECASE,
)

HR_OFFICE_ONLY_PATTERN = re.compile(
    r"(только\s+офис|без\s+удаленк|без\s+удалёнк|удалёнки\s+нет|удаленки\s+нет|очный\s+формат)",
    re.IGNORECASE,
)

HR_FILLER_STRIP_PATTERN = re.compile(
    r"(?:расскажите,?\s+пожалуйста|подскажите,?\s+пожалуйста|опишите,?\s+пожалуйста|"
    r"если\s+да,?\s+приведите.*|если\s+да,?\s+опишите.*|могли\s+бы\s+вы\s+привести.*)",
    re.IGNORECASE,
)

CONTINUE_PING_PATTERN = re.compile(
    r"(?:^|[.!\n]\s*)(?:готовы\s+продолжить|продолжим|двигаемся\s+дальше)\s*\?\s*$",
    re.IGNORECASE,
)


@lru_cache(maxsize=4)
def _read_slang_json(resolved_path: Path) -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    dict[str, tuple[str, ...]],
]:
    with resolved_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    always_items = sorted(raw.get("always", {}).items(), key=lambda kv: len(kv[0]), reverse=True)
    rare_items = sorted(raw.get("rare", {}).items(), key=lambda kv: len(kv[0]), reverse=True)
    inflections = {
        k.lower(): tuple(v)
        for k, v in raw.get("inflections", {}).items()
        if isinstance(v, list) and len(v) >= 5
    }
    return tuple(always_items), tuple(rare_items), inflections


def load_slang_dictionary(path: Path | None = None) -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    dict[str, tuple[str, ...]],
]:
    target = path or (SLANG_DICT_PATH if SLANG_DICT_PATH.exists() else EXAMPLE_SLANG_DICT_PATH)
    return _read_slang_json(target.resolve())


@lru_cache(maxsize=4)
def _read_tech_pattern(resolved_path: Path) -> re.Pattern[str]:
    with resolved_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    keywords = [str(k).strip() for k in raw.get("tech_stack_keywords", []) if str(k).strip()]
    if not keywords:
        keywords = list(DEFAULT_TECH_STACK_KEYWORDS)
    return re.compile("|".join(keywords), re.IGNORECASE)


def load_tech_stack_pattern(path: Path | None = None) -> re.Pattern[str]:
    target = path or (SLANG_DICT_PATH if SLANG_DICT_PATH.exists() else EXAMPLE_SLANG_DICT_PATH)
    return _read_tech_pattern(target.resolve())


def clear_dictionary_caches() -> None:
    _read_slang_json.cache_clear()
    _read_tech_pattern.cache_clear()
    _read_role_matching_rules.cache_clear()
    _build_allowed_latin_tokens.cache_clear()


@lru_cache(maxsize=4)
def _read_role_matching_rules(resolved_path: Path) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    with resolved_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    generic_tokens = frozenset(
        str(t).strip().lower()
        for t in raw.get("generic_role_tokens", [])
        if str(t).strip()
    )
    synonyms: dict[str, frozenset[str]] = {}
    for key, vals in raw.get("cross_lang_synonyms", {}).items():
        if isinstance(vals, list):
            k_norm = str(key).strip().lower()
            v_norm = frozenset(str(v).strip().lower() for v in vals if str(v).strip())
            if k_norm and v_norm:
                synonyms[k_norm] = v_norm
    return generic_tokens, synonyms


def load_role_matching_rules(path: Path | None = None) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    target = path or (SLANG_DICT_PATH if SLANG_DICT_PATH.exists() else EXAMPLE_SLANG_DICT_PATH)
    return _read_role_matching_rules(target.resolve())


@lru_cache(maxsize=4)
def _build_allowed_latin_tokens(
    slang_path: Path,
    profile_path: Path,
    prompts_path: Path,
) -> frozenset[str]:
    tokens: set[str] = {"http", "https", "url", "id", "md", "pdf", "json", "xml", "yaml", "csv"}
    for path in (slang_path, profile_path, prompts_path):
        if not path.exists():
            continue
        raw_text = path.read_text(encoding="utf-8")
        # Убираем регулярки вида \b и ?-i: перед извлечением слов
        cleaned = re.sub(r"\\[bBwWdDsS]|\(\?[a-z-]+\:", " ", raw_text)
        for tok in re.findall(r"[a-zA-Z]{2,}", cleaned):
            tokens.add(tok.lower())
    return frozenset(tokens)


def get_allowed_latin_tokens(extra_context: str = "") -> frozenset[str]:
    slang_p = (SLANG_DICT_PATH if SLANG_DICT_PATH.exists() else EXAMPLE_SLANG_DICT_PATH).resolve()
    prof_p = (PROFILE_PATH if (PROFILE_PATH).exists() else EXAMPLE_PROFILE_PATH).resolve()
    prom_p = (PROMPTS_PATH if (PROMPTS_PATH).exists() else EXAMPLE_PROMPTS_PATH).resolve()

    base = _build_allowed_latin_tokens(slang_p, prof_p, prom_p)
    if not extra_context:
        return base

    extra = {tok.lower() for tok in re.findall(r"[a-zA-Z]{2,}", extra_context)}
    return base | extra
