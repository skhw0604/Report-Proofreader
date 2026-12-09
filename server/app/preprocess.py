"""OCR 라인 전처리 — 워크시트 폼 라벨/채점 루브릭 제거.

Task 1 실측에서 루브릭("Periods/Capitals/...")과 폼 헤더가 본문에 섞여 LLM까지 가는 문제 확인.
보수적으로 접근: 라인 전체가 폼 문구일 때만 버리고, 아이가 쓴 값이 섞였을 수 있는 라인은 남긴다.

2026-07-31 재작성 — 실제 학습지 양식이 32종(수준별 코드 1-06, 2-03-2, nf-01 등)인데 예전
`_FORM_PHRASES`는 손으로 타이핑한 문구라 사실상 1종(5W1H)만 커버했음(사용자 지적). 이제
`training/build_template_lines.py`로 뽑은 양식별 실제 인쇄 문구(`training/template_lines.json`)와
라인을 fuzzy 매칭 — 페이지 우측 상단에 찍힌 코드로 어느 양식인지 먼저 식별한 뒤, 그 양식의
문구와만 대조한다. 코드를 못 찾거나 라이브러리에 없는 양식(예: 책별 북리포트)은 예전 방식으로 폴백.
"""
import difflib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# NFKD 분해로 안 벗겨지는 라틴 확장 문자 수동 매핑 (Vision이 영어 글자를 이걸로 오독함)
_LATIN_MANUAL = {
    "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ı": "i", "İ": "I",
    "ł": "l", "Ł": "L", "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
}


def normalize_latin(text: str) -> str:
    """OCR이 영어 글자를 악센트 붙은 라틴 확장 문자로 잘못 읽은 걸 기본 알파벳으로 되돌린다.
    (ö→o, fün→fun, Ribsy gọt→Ribsy got 처럼). 영어 손글씨엔 악센트가 정상적으로 나올 일이
    없어서(전부 OCR 오독) 안전하게 벗김 — 오히려 아이가 실제로 쓴 글자를 복원하는 셈이라
    오류 보존 원칙에도 맞음. 실측(C11~C66): 특수문자 플래그 99줄 중 44줄이 이걸로 자동 복원됨.
    NFKD가 못 벗기는 ø/đ/ı/ß 등은 _LATIN_MANUAL로 처리. 진짜 기호(→ + © ° 키릴문자 등)는
    되돌릴 대상이 없으므로 그대로 남음(검수 화면에서 사람이 판단)."""
    text = "".join(_LATIN_MANUAL.get(c, c) for c in text)
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))

_TEMPLATE_LINES_PATH = Path(__file__).resolve().parent.parent / "training" / "template_lines.json"
# 우측 상단 코드 뱃지 패턴: "3-03-2", "nf 01", "nf-04-2" 등
_CODE_RE = re.compile(r"^\s*(nf\s*-?\s*\d{2}(?:-\d)?|\d-\d{2}(?:-\d)?)\s*$", re.IGNORECASE)
# 0.82 기준: 순수 양식 문구(OCR 노이즈 포함)는 0.96+, "Name : 아이이름"처럼 값이 붙은 줄은
# 0.71 이하로 실측 확인(server/CLAUDE.md 작업 기록 참고) — 둘 사이에 여유 있게 잡음.
_FUZZY_THRESHOLD = 0.82


def _load_templates() -> dict[str, list[str]]:
    if not _TEMPLATE_LINES_PATH.exists():
        return {}
    try:
        return json.loads(_TEMPLATE_LINES_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


_TEMPLATES = _load_templates()

# 라인 전체가 이것들(만)로 이뤄져 있으면 폼 텍스트로 판정 — 양식 코드를 못 찾았을 때의 폴백
_FORM_PHRASES = {
    "write a summary about the story.",
    "periods", "capitals", "spaces", "spelling", "subject & verb agreement",
    "summary 1", "5w1h", "for picture/chapter", "5w1h for picture/chapter",
    "teacher's comments:", "teacher's comments",
    "what happened in the beginning part?", "what happened in the beginning part ?",
    "what happened in the middle part?", "what happened in the middle part ?",
    "what happened in the end part?", "what happened in the end part ?",
    "2, what is the main problem of the story?",
    "3, how / why did the problem begin?",
    "4, how was the problem solved?",
}

# 체크리스트 루브릭에 쓰이는 단어들. 줄 병합(2026-08-30)을 켜면 "• Periods • Capitals" 가
# "• Periods L Capitals" 처럼 **한 덩어리**로 오는데(OCR이 두 번째 불릿을 L 로 오독), 불릿으로
# split 하는 기존 규칙은 이걸 못 잡아 양식 줄이 교정 LLM 까지 흘러갔다(C15 실측).
_RUBRIC_WORDS = {
    "periods", "capitals", "spaces", "spelling",
    "subject", "verb", "agreement", "writing", "checklist",
}


def _looks_like_rubric(line: str) -> bool:
    """'• Periods • Capitals' 계열 체크리스트 줄인지. 불릿이 살아있든 오독됐든 잡는다.

    오탐을 막으려고 **의미 있는 단어가 전부 루브릭 어휘일 때만** 참으로 본다 — 아이가 본문에
    "I put periods and capitals" 라고 써도 and/put 때문에 안 걸린다. 한 글자 토큰은 불릿
    오독(• → L, l, I)으로 보고 분모에서 뺀다."""
    words = [w for w in re.findall(r"[a-z&']+", line.lower()) if len(w) > 1]
    return len(words) >= 2 and all(w in _RUBRIC_WORDS for w in words)


# 값 없이 라벨만 있는 라인 (값이 붙어 있으면 남김 — 아이가 쓴 내용일 수 있음)
_LABEL_ONLY = re.compile(
    r"^\s*(name|date|book title|1, title|title|author|main characters|setting)\s*[:：]?\s*_*\s*$",
    re.IGNORECASE,
)
# 이름·날짜·책 제목은 손글씨 값이 붙어 있어도 보고서 본문이 아닌 양식 메타데이터다.
# Vision이 "Book Title"을 "B k Titl"로 쪼개 읽은 경우도 포함한다. 원본은 OCR 감사에 남는다.
_METADATA_PREFIX = re.compile(
    r"^\s*(?:(?:name|date|book\s*title|b\s*k\s*titl(?:e)?|title)\s*[:：]"
    r"|date\s+\d[\d/.-]*\s*$)",
    re.IGNORECASE,
)
_NOISY_FORM_CODE = re.compile(r"^\s*(?:nf\s*[- ]*)?\d(?:[-\s]*\d){2,5}[-\s]*$", re.IGNORECASE)
# 위 라벨 단어들 — clean_lines()가 쪼개진 라벨을 fuzzy로 잡을 때도 씀(_LABEL_ONLY는 정확한
# 정규식이라 "B"+"ook Title"처럼 잘린 조각의 병합 결과와는 다시 exact-anchor로 안 맞을 수 있음).
_LABEL_WORDS = ["name", "date", "book title", "title", "author", "main characters", "setting"]

# 순수 기호/불릿 라인 (문서 코드는 이제 _CODE_RE로 별도 처리하므로 여기서 제외)
_NOISE = re.compile(r"^\s*[•·◦*_\-=\s]+\s*$")


def _normalize_code(raw: str) -> str:
    return re.sub(r"\s+", "-", raw.strip().lower())


def detect_template(lines: list[str]) -> list[str] | None:
    """페이지 라인들에서 양식 코드(우측 상단 뱃지)를 찾아 그 양식의 인쇄 문구 목록을 반환.
    코드가 없거나 라이브러리에 없는 양식(책별 북리포트 등)이면 None — 폴백 필터만 적용됨."""
    for ln in lines:
        m = _CODE_RE.match(ln)
        if m:
            code = _normalize_code(m.group(1))
            if code in _TEMPLATES:
                return _TEMPLATES[code]
    return None


def _fuzzy_matches_template(line: str, template_lines: list[str]) -> bool:
    norm = line.strip().lower()
    if not norm:
        return True
    for t in template_lines:
        t_norm = t.strip().lower()
        if t_norm and difflib.SequenceMatcher(None, norm, t_norm).ratio() >= _FUZZY_THRESHOLD:
            return True
    return False


# 예전엔 정확 일치(`norm in _FORM_PHRASES`)만 봤는데, Vision이 라벨 앞글자를 흘려 씀
# ("Summary 1" → "ummary 1")도 잡아내려고 폴백 폼 문구도 같은 fuzzy 매칭을 쓴다
# (2026-08-28, 실기기 리포트에서 원문에 "ook Title"/"ate" 같은 잘린 라벨이 그대로 새는 걸 발견).
def _fuzzy_matches_form_phrase(line: str) -> bool:
    return _fuzzy_matches_template(line, _FORM_PHRASES)


def _is_form_line(line: str, template_lines: list[str] | None = None) -> bool:
    if _METADATA_PREFIX.match(line):
        return True
    norm = re.sub(r"^\s*[•·◦*]\s*", "", line).strip().lower()
    norm = re.sub(r"\s+", " ", norm)
    if not norm:
        return True
    if template_lines and _fuzzy_matches_template(line, template_lines):
        return True
    if _CODE_RE.match(line):  # 코드 뱃지 자체도 항상 노이즈
        return True
    # --- 아래는 양식 라이브러리에 없을 때의 폴백(예전 방식) ---
    if norm in _FORM_PHRASES or _fuzzy_matches_form_phrase(norm):
        return True
    # 불릿 루브릭이 한 라인에 붙어 나오는 경우: "• Periods • Capitals"
    parts = [p.strip() for p in re.split(r"[•·◦]", line.lower()) if p.strip()]
    if parts and all(p in _FORM_PHRASES for p in parts):
        return True
    if _looks_like_rubric(line):  # 병합되며 불릿이 사라진 형태까지
        return True
    if _LABEL_ONLY.match(line):
        return True
    if _NOISE.match(line):
        return True
    return False


def clean_lines(lines: list[str]) -> list[str]:
    """Vision이 인쇄 라벨을 두 줄로 쪼개 읽는 경우가 있다("Book Title" → "B" / "ook Title",
    "Date" → "D" / "ate", 드롭캡·줄바꿈 폭 문제로 보임) — 한 줄씩만 보면 어느 쪽도 라벨과
    안 닮아서 안 걸린다(실측: "B ook Title" vs "book title" 유사도 0.95, "D ate" vs "date"
    0.89 — 둘 다 병합하면 바로 잡힘). 인접한 두 줄을 합쳐서 라벨 폼 문구·라벨 단어와 fuzzy
    매칭해보고, 합친 결과가 라벨이면 둘 다 버린다(2026-08-28, 실기기 리포트에서 원문 유출
    발견 — 볼트 Task 23 참고).
    """
    template_lines = detect_template(lines)
    drop = [_is_form_line(ln, template_lines) for ln in lines]
    # 양식 코드는 상단에서만 찾는다. 본문 중 숫자열은 보존한다.
    for index, line in enumerate(lines[:4]):
        if _NOISY_FORM_CODE.fullmatch(line):
            drop[index] = True
    for i in range(len(lines) - 1):
        if drop[i] or drop[i + 1]:
            continue
        merged = f"{lines[i]} {lines[i + 1]}".strip()
        if (
            _is_form_line(merged, template_lines)
            or _fuzzy_matches_form_phrase(merged)
            or _fuzzy_matches_template(merged, _LABEL_WORDS)
        ):
            drop[i] = drop[i + 1] = True
    return [ln for ln, d in zip(lines, drop) if not d]


# --- 교정 LLM 입력 문자 정책 (볼트 Task 25, 사용자 확정 2026-09-16) ---
#
# "실데이터에서 보였다"는 이유로 OCR 잡음 문자를 허용하지 않는다. 아이 영어 리포트에 실제로
# 나올 수 있는 문자만 통과시키고, JSON 구조 문자/한국어 출력 문자는 build_lang_filter.py에서
# 별도 용도로 합친다. @와 *는 사용자 결정으로 입력 허용셋에서 제외한다.
_CHILD_WRITING_ALLOWED_RE = re.compile(
    r'''^[A-Za-z0-9\s.,;:!?"'\-()\[\]{}<>/&%#$+=_]*$'''
)

# 의미가 같은 ASCII 문장부호로만 바꾼다. 이건 아이의 철자/문법을 고치는 게 아니라 OCR이
# 선택한 유니코드 표기만 통일하는 것이라 오류 보존 원칙과 충돌하지 않는다.
_TYPOGRAPHIC_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'",
    "“": '"', "”": '"', "„": '"',
    "–": "-", "—": "-", "…": "...",
    "\u00a0": " ",
})

# 양식 불릿/장식/워터마크로만 쓰이는 문자. 본문 중간에 붙어도 단어가 합쳐지지 않게 공백으로
# 바꾼다. @, °, ·, ~ 등은 상황에 따라 의미가 있을 수 있어 조용히 지우지 않고 아래 잔존
# 검사에서 반려한다. *는 공백으로 분리된 불릿 형태일 때만 별도로 제거한다.
_DECORATION_CHARS = frozenset("•●◦○★☆→←↑↓©®™□■☑✓✔")
_STAR_BULLET_RE = re.compile(r"(^|\s)\*(?=\s|$)")

# 모양이 사실상 같은 키릴 문자만 보수적으로 라틴으로 되돌린다. и→n 같은 추측성 치환은 금지.
_CYRILLIC_HOMOGLYPHS = str.maketrans({
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x",
})


@dataclass(frozen=True)
class LlmInputSanitization:
    lines: list[str]
    changes: list[dict[str, str]]
    unsupported_chars: list[str]


def sanitize_llm_input(lines: list[str]) -> LlmInputSanitization:
    """교정 LLM에 넣기 직전 문자 정책을 적용한다.

    확실한 표기 차이/장식만 정규화한다. Vision의 허용 후보로도 읽지 못한 문자는
    임의의 다른 글자로 추측하지 않고 그 위치를 ``[unclear]``로 표시한다. 원문과 변경
    내역은 요청 감사 기록에 남긴다.
    """
    cleaned: list[str] = []
    changes: list[dict[str, str]] = []
    unsupported: set[str] = set()

    for original in lines:
        value = original.translate(_TYPOGRAPHIC_PUNCTUATION)
        if value != original:
            changes.append({"reason": "typographic_punctuation", "before": original, "after": value})

        mapped = value.translate(_CYRILLIC_HOMOGLYPHS)
        if mapped != value:
            changes.append({"reason": "cyrillic_homoglyph", "before": value, "after": mapped})
        value = mapped

        without_decorations = "".join(" " if c in _DECORATION_CHARS else c for c in value)
        without_decorations = _STAR_BULLET_RE.sub(r"\1", without_decorations)
        without_decorations = re.sub(r"[ \t]+", " ", without_decorations).strip()
        if without_decorations != value:
            changes.append({"reason": "decoration", "before": value, "after": without_decorations})
        value = without_decorations

        if not value:
            continue
        if not _CHILD_WRITING_ALLOWED_RE.fullmatch(value):
            unsupported.update(c for c in value if not _CHILD_WRITING_ALLOWED_RE.fullmatch(c))
            marked = "".join(c if _CHILD_WRITING_ALLOWED_RE.fullmatch(c) else "[unclear]" for c in value)
            changes.append({"reason": "unrecognized_character", "before": value, "after": marked})
            value = marked
        cleaned.append(value)

    return LlmInputSanitization(
        lines=cleaned,
        changes=changes,
        unsupported_chars=sorted(unsupported),
    )


# --- 특수문자 후보 판정 (검수 화면 배지용, 2026-08-09) ---
# 사용자 확정(2026-09-16): 관측 빈도가 아니라 "아이 글에 실제로 쓸 수 있는가"로 허용한다.
# 양식/장식 문자는 위 sanitize_llm_input()에서 정규화하고, @와 *는 입력 허용셋에서 제외한다.
# 이 함수는 검수 화면 후보 배지에도 같은 정책을 재사용한다.
_ALLOWED_CHAR_RE = _CHILD_WRITING_ALLOWED_RE


def has_disallowed_chars(text: str) -> bool:
    """영문·숫자·공백·기본 문장부호 밖의 문자가 하나라도 있으면 True — 특수문자 후보 판정용.
    하드 필터가 아니라 배지+기본 제외체크로만 씀(name_candidate/form_candidate와 같은 패턴) —
    진짜 특수문자를 쓴 경우까지 조용히 지워버리지 않기 위함."""
    return not _ALLOWED_CHAR_RE.match(text)
