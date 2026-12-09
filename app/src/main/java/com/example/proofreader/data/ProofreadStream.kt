package com.example.proofreader.data

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** 퍼센트를 꾸며내지 않고 서버가 실제로 도달한 단계만 화면에 전달한다. */
data class ProofreadProgress(
    val stage: Stage = Stage.PREPARING,
    val generatedChunks: Int = 0,
) {
    enum class Stage { PREPARING, READING, CORRECTING }
}

internal sealed interface ProofreadStreamEvent {
    data class Stage(val name: String, val requestId: String?) : ProofreadStreamEvent
    data class Progress(val chunks: Int) : ProofreadStreamEvent
    data class Result(val value: ProofreadResult) : ProofreadStreamEvent
    data class Error(val detail: String) : ProofreadStreamEvent
    data object Ignore : ProofreadStreamEvent
}

@Serializable
private data class StagePayload(val stage: String = "", val request_id: String? = null)

@Serializable
private data class ProgressPayload(val tokens: Int = 0)

@Serializable
private data class ErrorPayload(val detail: String = "서버 처리 중 오류가 발생했습니다.")

/** SSE 한 이벤트의 event/data를 앱 도메인 값으로 바꾸는 순수 디코더. */
internal class ProofreadStreamDecoder(private val json: Json) {
    fun decode(event: String?, data: String): ProofreadStreamEvent = when (event) {
        "stage" -> json.decodeFromString<StagePayload>(data).let {
            ProofreadStreamEvent.Stage(it.stage, it.request_id)
        }
        "progress" -> json.decodeFromString<ProgressPayload>(data).let {
            ProofreadStreamEvent.Progress(it.tokens)
        }
        "result" -> ProofreadStreamEvent.Result(json.decodeFromString(data))
        "error" -> ProofreadStreamEvent.Error(
            runCatching { json.decodeFromString<ErrorPayload>(data).detail }
                .getOrElse { data.ifBlank { "서버 처리 중 오류가 발생했습니다." } },
        )
        else -> ProofreadStreamEvent.Ignore
    }
}
