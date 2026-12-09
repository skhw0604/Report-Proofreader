"""반려(판독 불가) 게이트 — 규칙을 한 곳에 모음(볼트 [[Task 18]] §3-4 설계 위생).

배경: OCR 텍스트만 보고 "판독 불가"를 자동 판정하는 시도(LoRA logprob·자기일관성·garble ratio)가
전부 실측으로 기각됐다 — 모델은 못 읽을 때 망설이지 않고 확신하며 틀리기 때문에(LLM은 의미를,
Vision은 글자 모양을 그럴듯하게 지어냄), 사후 텍스트 분석으로는 "정말 못 읽음"과 "그럴듯하게
틀림"을 구분할 수 없다. 자세한 실측 근거는 볼트 [[Task 18]].

그래서 지금 실제로 만들 수 있는 반려 트리거는 성격이 다른 세 가지다:

1. **이미지 품질 체크 (`check_image_quality`) — 지금 바로 프로덕션에 연결됨.**
   OCR 텍스트가 아니라 **픽셀 통계**를 보므로 "확신하며 틀림" 문제 자체가 없다. 흐림(라플라시안
   분산)·저대비(노출 문제)를 OCR 전에 값싸게 잡아 "다시 찍어줄래?"로 즉시 안내한다.
2. **글자 없음(`no_text_result`) — 지금 배선됨.** OCR은 됐는데 본문 줄이 하나도 안 남은 경우
   (빈 종이, 인쇄 양식만 있음 등).
3. **unclear 밀도 체크 (`check_unclear_density`) — 2026-09-21 요청 경로에 배선·토글 ON.**
   `[unclear]` 자가발화는 Qwen LoRA를 파인튜닝해서 학습시킨 행동이라, **지금 프로덕션 OCR인
   Apple Vision에는 이 능력 자체가 없다**(생성형 모델이 아니라 고전적 인식기). 따라서 현재
   Vision 모드에서는 무영향이고, Qwen OCR 모드에서만 실제 반려 신호가 된다.

**`code` 필드가 있는 이유**: 사진 문제(흐림·저대비·글자없음)와 글씨 문제(unclear 밀도)는 아이가
해야 할 행동이 다르다 — "다시 찍어줄래?" vs "또박또박 써줄래?"(Task 18 §3-1). 문구만 보내면 앱이
어떤 화면(아이콘·제목)을 보여줄지 문자열 내용으로 추측해야 하는데, 그건 문구가 바뀌면 깨진다.
그래서 `reason`(사람이 읽을 문장)과 별도로 `code`(앱이 분기할 안정적인 키)를 같이 내려준다.
"""
import re
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

# --- 1. 이미지 품질 (지금 배선됨) -------------------------------------------

# 흐림 임계값 — 실측 근거(2026-08-26): 아이 3명 실사진에 인위적 가우시안 블러를 단계별로 걸어
# Apple Vision 전사가 자기 자신(블러 0)의 전사 대비 얼마나 달라지는지 측정.
#   lapvar  6~10 → 변화율 4~8%  (여전히 정상 사용 가능)
#   lapvar  1.8~3.5 → 최소 한 장에서 변화율 19~61% (무너지기 시작)
#   lapvar  ~1.0 → 한 장은 완전 실패(전사 0줄)
# "관대하게 시작"(Task 14 원칙 — 억울한 반려가 검출 실패보다 나쁨) 원칙에 따라, 정상 구간(6+)에서
# 충분히 떨어진 명백한 흐림만 잡도록 낮게 잡는다. 표본 3장뿐이라 확정치 아님 — 실사용 오탐률
# 보고 조정할 것.
BLUR_LAPVAR_THRESHOLD = 3.0

# 저대비(노출 문제) 임계값 — 실측: 정상 사진 표준편차 24~43. Contrast 0.3배로 인위적으로
# 망가뜨리면 7~13, 0.15배면 3.6~6.4까지 떨어짐. 정상 구간과 충분히 떨어진 지점으로 설정.
CONTRAST_STD_THRESHOLD = 10.0

_LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

BLUR_TIPS = [
    "종이에서 손을 떼고 카메라를 고정해주세요",
    "초점이 맞을 때까지 잠깐 기다려주세요",
    "종이와 조금 더 거리를 두고 찍어보세요",
]
CONTRAST_TIPS = [
    "그림자가 지지 않는 밝은 곳에서 찍어주세요",
    "창문이나 조명 바로 아래는 피해주세요",
    "종이가 하얗게 날아가 보이지 않는지 확인해주세요",
]
NO_TEXT_TIPS = [
    "종이 네 모서리가 다 보이게 찍어주세요",
    "다른 물건에 가려지지 않았는지 확인해주세요",
    "빈 종이를 찍은 건 아닌지 확인해주세요",
]
UNCLEAR_DENSITY_TIPS = [
    "줄과 줄 사이를 넉넉하게 띄워 써주세요",
    "연필보다 조금 더 진하게 써주세요",
    "급하게 쓰지 말고 또박또박 써주세요",
]


def _laplacian_variance(gray: np.ndarray) -> float:
    """초점이 나갈수록 낮아짐 — 가장자리(edge)가 흐려져 2차 미분 응답이 죽기 때문."""
    padded = np.pad(gray, 1, mode="edge")
    windows = sliding_window_view(padded, (3, 3))
    return float(np.einsum("ijkl,kl->ij", windows, _LAPLACIAN_KERNEL).var())


@dataclass
class RejectResult:
    """모든 반려 트리거가 공유하는 응답 모양 — main.py가 이 하나만 알면 된다."""
    ok: bool
    code: str = ""              # 앱이 분기할 안정적인 키: blur | low_contrast | no_text | unclear_density
    reason: str = ""            # 사람이 읽을 한국어 한 줄 (헤드라인 아래 본문)
    tips: list[str] = field(default_factory=list)


# 이미지 품질 결과는 lapvar/contrast 실측값도 같이 들고 있어야(로그·튜닝용) 별도 타입 유지,
# RejectResult와 필드가 겹치므로 상속으로 중복을 없앤다.
@dataclass
class ImageQualityResult(RejectResult):
    blur_lapvar: float = 0.0
    contrast_std: float = 0.0


def check_image_quality(image_path: str) -> ImageQualityResult:
    """OCR 전에 호출 — 사진 자체가 문제면 OCR·LLM 비용을 아예 안 쓰고 즉시 반려한다."""
    im = Image.open(image_path).convert("L")
    # 원본 그대로면 4000px대 이미지도 있어 컨볼루션이 느려짐 — 통계값은 축소해도 안정적이므로
    # 긴 변 1024px로 줄여서 계산(속도용, 판정 자체와는 무관).
    if max(im.size) > 1024:
        ratio = 1024 / max(im.size)
        im = im.resize((int(im.width * ratio), int(im.height * ratio)), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float64)

    lapvar = _laplacian_variance(arr)
    if lapvar < BLUR_LAPVAR_THRESHOLD:
        return ImageQualityResult(
            ok=False, code="blur",
            reason="사진이 흐릿해서 글씨를 알아보기 어려워요. 초점을 맞추고 다시 찍어줄래요?",
            tips=BLUR_TIPS, blur_lapvar=lapvar,
        )

    contrast = float(arr.std())
    if contrast < CONTRAST_STD_THRESHOLD:
        return ImageQualityResult(
            ok=False, code="low_contrast",
            reason="사진이 너무 어둡거나 밝아서 글씨가 잘 안 보여요. 밝은 곳에서 다시 찍어줄래요?",
            tips=CONTRAST_TIPS, blur_lapvar=lapvar, contrast_std=contrast,
        )

    return ImageQualityResult(ok=True, blur_lapvar=lapvar, contrast_std=contrast)


# --- 2. 글자 없음 (지금 배선됨, 게이트1 하드 규칙) ---------------------------

def no_text_result() -> RejectResult:
    """OCR은 됐는데 본문 줄이 하나도 안 남았을 때(clean_lines 이후 0줄). main.py에서 호출."""
    return RejectResult(
        ok=False, code="no_text",
        reason="사진에서 글씨를 찾지 못했어요. 종이 전체가 잘 보이게 다시 찍어줄래요?",
        tips=NO_TEXT_TIPS,
    )


# --- 3. unclear 밀도 (배선됨 — Vision 모드에서는 신호 없음) ------------------

_UNCLEAR_RE = re.compile(r"\[unclear\]", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\S+")

# 페이지 전체 반려 기준(2026-09-21, 볼트 [[Plan/09-반려 기준]]).
# 현행 사람 검수 98페이지에서 살려둔 최악값은 영향 줄 28.6%, unclear token 17.6%였다.
# 그 바깥인 30%/20%를 관대한 v1 선으로 두고, 짧은 페이지의 한 단어가 비율을 부풀리지 않도록
# 최소 3곳 조건을 함께 건다. Qwen 운영 승격 전에는 shadow 분포와 false reject를 계속 검증한다.
UNCLEAR_AFFECTED_LINE_RATIO_THRESHOLD = 0.30
UNCLEAR_TOKEN_RATIO_THRESHOLD = 0.20
UNCLEAR_MIN_OCCURRENCES = 3


def check_unclear_density(lines: list[str]) -> RejectResult:
    """main.py에서 설정이 켜졌을 때 호출된다. Apple Vision은 [unclear]를 자가발화하는 능력이
    없어(생성형 모델이 아님) 현재 Vision 모드에서는 신호 자체가 안 나온다. Qwen OCR 모드에서만
    실제 필체 반려 판정이 생긴다.

    영향받은 줄 비율과 **[unclear] 토큰이 전체 토큰에서 차지하는 비율**을 함께 본다. 한두 곳
    애매해도 문맥으로 충분히 읽히면 통과시키고, 페이지 전체가 뭉개져 문맥 자체를 알아볼 수 없을
    때만 반려한다(오탐 하나로 페이지 전체가 날아가는 걸 막기 위함).
    """
    all_tokens = [t for line in lines for t in _TOKEN_RE.findall(line)]
    if not all_tokens:
        return RejectResult(ok=True)
    unclear_by_line = [len(_UNCLEAR_RE.findall(line)) for line in lines]
    unclear_tokens = sum(unclear_by_line)
    affected_line_ratio = sum(count > 0 for count in unclear_by_line) / len(lines)
    token_ratio = unclear_tokens / len(all_tokens)
    over_page_threshold = (
        affected_line_ratio >= UNCLEAR_AFFECTED_LINE_RATIO_THRESHOLD
        or token_ratio >= UNCLEAR_TOKEN_RATIO_THRESHOLD
    )
    if unclear_tokens >= UNCLEAR_MIN_OCCURRENCES and over_page_threshold:
        return RejectResult(
            ok=False, code="unclear_density",
            reason="글씨가 너무 많이 안 읽혀서 무슨 내용인지 알기 어려워요. "
                   "또박또박 다시 써서 찍어줄래요?",
            tips=UNCLEAR_DENSITY_TIPS,
        )
    return RejectResult(ok=True)
