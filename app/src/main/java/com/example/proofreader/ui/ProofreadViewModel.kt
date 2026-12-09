package com.example.proofreader.ui

import android.content.Context
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.proofreader.data.IllegibleException
import com.example.proofreader.data.ProofreadRepository
import com.example.proofreader.data.ProofreadProgress
import com.example.proofreader.data.ProofreadResult
import com.example.proofreader.data.ServerConfig
import com.example.proofreader.data.ResultHistory
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

sealed interface UiState {
    data object Idle : UiState
    // ⚠️ elapsedSeconds를 여기 넣지 않는다 — 예전 버그의 근원. 경과초는 별도 StateFlow로 분리해서,
    // 타이머가 절대로 결과 상태(Success/Error)를 건드릴 수 없게 만든다. (아래 elapsedSeconds 참고)
    data object Loading : UiState
    data class Success(val result: ProofreadResult) : UiState

    /**
     * 반려 — "서버는 잘 돌았는데 글씨를 못 읽었다". [Error]와 **반드시 구분**한다(볼트 Task 14 §7):
     * Error는 고장 안내지만 반려는 아이에게 주는 안내라, 같은 빨간 경고로 보여주면 위축된다.
     */
    data class Rejected(val reason: String, val tips: List<String>, val code: String) : UiState

    data class Error(val message: String) : UiState
}

class ProofreadViewModel(appContext: Context) : ViewModel() {
    val config = ServerConfig(appContext)
    private val repository = ProofreadRepository(config)
    val history = ResultHistory(appContext)

    init {
        // 서버가 이사했을 수 있으니 시작할 때 최신 주소를 한 번 확인한다. 실패해도 무시 —
        // 캐시나 빌드에 심긴 값으로 그대로 동작하므로 부팅을 막지 않는 게 중요(ServerDiscovery).
        viewModelScope.launch { config.discovery.refresh() }
    }

    private val _state = MutableStateFlow<UiState>(UiState.Idle)
    val state: StateFlow<UiState> = _state.asStateFlow()

    // 로딩 경과초 — _state와 완전히 분리. 타이머는 이 값만 만지고 _state는 절대 안 만진다.
    // 이게 핵심 수정: 예전엔 타이머가 _state=Loading을 다시 써서 완성된 결과를 덮어썼음(무한 로딩).
    private val _elapsedSeconds = MutableStateFlow(0)
    val elapsedSeconds: StateFlow<Int> = _elapsedSeconds.asStateFlow()

    private val _progress = MutableStateFlow(ProofreadProgress())
    val progress: StateFlow<ProofreadProgress> = _progress.asStateFlow()

    private var requestJob: Job? = null
    private var requestSerial = 0L

    fun onImagesScanned(context: Context, uris: List<Uri>) {
        requestJob?.cancel() // 혹시 이전 요청이 살아있으면 정리 (중복 스캔 방어)
        val serial = ++requestSerial
        _elapsedSeconds.value = 0
        _progress.value = ProofreadProgress()
        _state.value = UiState.Loading

        requestJob = viewModelScope.launch {
            // 경과초 타이머 — 이 요청 코루틴의 자식이라 요청이 끝나면(finally) 같이 취소됨.
            val ticker = launch {
                while (isActive) {
                    delay(1000)
                    _elapsedSeconds.value += 1
                }
            }
            try {
                repository.proofread(context, uris) {
                    if (serial == requestSerial) _progress.value = it
                }
                    .onSuccess {
                        if (serial == requestSerial) {
                            runCatching { history.add(it) }
                            _state.value = UiState.Success(it)
                        }
                    }
                    .onFailure { e ->
                        if (serial != requestSerial || e is kotlinx.coroutines.CancellationException) return@onFailure
                        _state.value = when (e) {
                            // 반려는 고장이 아니라 안내 — 화면 톤이 달라야 해서 여기서 갈라준다.
                            is IllegibleException -> UiState.Rejected(e.reason, e.tips, e.code)
                            else -> UiState.Error(e.message ?: "알 수 없는 오류")
                        }
                    }
            } finally {
                ticker.cancel()
            }
        }
    }

    /** 로딩 화면의 취소 버튼 — 진행 중인 네트워크 요청을 즉시 중단(Task 10). */
    fun cancelRequest() {
        requestSerial++ // 취소된 요청의 늦은 콜백이 새 화면을 덮지 못하게 먼저 무효화
        requestJob?.cancel() // 자식 타이머까지 함께 취소됨
        requestJob = null
        _state.value = UiState.Idle
    }

    fun reset() {
        _state.value = UiState.Idle
    }
}
