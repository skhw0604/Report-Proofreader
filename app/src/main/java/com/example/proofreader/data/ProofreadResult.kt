package com.example.proofreader.data

import kotlinx.serialization.Serializable

/**
 * LLM 이 반환하는 교정 결과. 모델에게 이 스키마 그대로 JSON 으로 응답하라고 지시한다.
 */
@Serializable
data class ProofreadResult(
    val originalText: String = "",
    val correctedText: String = "",
    val corrections: List<Correction> = emptyList(),
    /** 전체 교정 내용을 줄글로 풀어 설명한 한국어 텍스트 (상세 설명 버튼용) */
    val detailedExplanation: String = "",
)

@Serializable
data class Correction(
    /** 원문에서 잘못된 부분 */
    val original: String = "",
    /** 교정 제안 */
    val suggestion: String = "",
    /** spelling | grammar | punctuation | style */
    val type: String = "",
    /** 왜 고쳐야 하는지 짧은 설명 */
    val explanation: String = "",
)
