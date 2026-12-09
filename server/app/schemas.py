"""앱(안드로이드)과 공유하는 응답 스키마 — 필드 변경 금지 (CLAUDE.md 참고)."""
from pydantic import BaseModel


class Correction(BaseModel):
    original: str
    suggestion: str
    type: str  # spelling | grammar | punctuation | style
    explanation: str


class ProofreadResult(BaseModel):
    originalText: str
    correctedText: str
    corrections: list[Correction]
    detailedExplanation: str
