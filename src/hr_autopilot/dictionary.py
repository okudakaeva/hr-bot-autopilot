from functools import lru_cache
import json
from pathlib import Path
import re
from hr_autopilot.schemas import QuestionIntent

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SLANG_DICT_PATH = DATA_DIR / "slang_dictionary.json"
EXAMPLE_SLANG_DICT_PATH = DATA_DIR / "slang_dictionary.example.json"

PROFANITY_PATTERN = re.compile(r"\b(ху[йяеи]|пизд|еб[ауио]|бля)", re.IGNORECASE)

KEYBOARD_WHITELIST = re.compile(
    r"[^А-Яа-яЁёA-Za-z0-9\s.,!?;:\-()\"'/@#%&*+=_<>[\]{}|\\~^$№]"
)

IGNORE_PATTERN = re.compile(
    r"(пока\s+можно\s+ничего\s+не\s+писать|поделились\s+контактом|"
    r"не\s+нашли\s+откликов|диалог\s+по\s+вакансии\s+завершился)",
    re.IGNORECASE,
)

EVASION_PATTERN = re.compile(
    r"(не\s+располага|нет\s+информаци|не\s+могу\s+подсказать|"
    r"обсуждается\s+на\s+интервью|уточните\s+на\s+собеседовани|передам\s+рекрутеру)",
    re.IGNORECASE,
)

INTENT_PATTERNS: tuple[tuple[QuestionIntent, re.Pattern[str]], ...] = (
    (
        QuestionIntent.CANDIDATE_QUESTIONS,
        re.compile(
            r"(остались\s+ли\s+у\s+вас|вопросы\s+ко\s+мне|ваши\s+вопросы|"
            r"что\s+бы\s+вы\s+хотели\s+узнать|есть\s+ли\s+вопросы)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.FORMAL_CHECK,
        re.compile(
            r"(диплом|образован|вуз|университет|бакалавр|магистр|специалитет|академ|гражданств|оформлени|тк\s+рф)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.MOTIVATION,
        re.compile(
            r"(почему\s+рассматрива|чем\s+заинтересовал|мотивац|почему\s+именно\s+мы|"
            r"причин[аы]\s+поиска|что\s+привлекло|как\s+вы\s+относит|вне\s+классической)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.SALARY,
        re.compile(
            r"(?<!\w)(зарплат|заработн|оплат|доход|ожидан|вилк|финанс|компенсац|вознагражден|оклад|net|gross)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.TECH_STACK,
        re.compile(
            r"(опыт|стек|архитектур|коммерческ|разработ|проектирован|бэкенд|фронтенд|"
            r"инструмент|фреймворк|баз(?:а|ы|е|у|ой|ою|ах|ами|ам)?\s+данных|продакшн|prod|"
            r"gpt|llm|llama|mistral|kandinsky|gigachat|нейросет|модел|промпт|prompt|агент|rag|mlops|mlflow|kubeflow|docker|контейнер)",
            re.IGNORECASE,
        ),
    ),
    (
        QuestionIntent.GREETING,
        re.compile(
            r"(удобно\s+ли|готовы\s+ответить|начн[её]м|пообщаться|пару\s+вопросов|уделить\s+время)",
            re.IGNORECASE,
        ),
    ),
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

STUFFINESS_DIAGNOSIS = (
    "ДУШНИЛА ДЕТЕКТЕД: Зафиксирован характерный паттерн первичного скрининга — опросник собран методом прямого "
    "копирования всех и любых громких и набивших оскомину ключевых слов из недавних статей (от ETL и SQL до Docker, "
    "NER и LoRA) без учёта реальной вилки и границ роли. Такой академическо-энциклопедический допрос на входе отлично "
    "отсеивает живых инженеров, но редко (в зн. никогда) помогает найти тех, кто работает и способен довести систему "
    "до продакшена — поэтому закрывать эти задачи, судя по всему, сейчас и некому. Свой релевантный стек я подтвердила "
    "выше; предметный разговор готова продолжить на техническом интервью."
)

BLACK_BOX_EPILOGUE = (
    "Понятно: по ключевым условиям труда (формату работы, процессам планирования и рискам переработок) "
    "информации у вас нет. Получается односторонний «чёрный ящик»: от кандидата на входе требуют подробный "
    "разбор стека, но при этом не предоставляют достоверных сведений о вакансии. Вопросов больше нет, всего доброго."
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
