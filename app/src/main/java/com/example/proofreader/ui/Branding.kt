package com.example.proofreader.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.Image
import com.example.proofreader.R
import kotlinx.coroutines.delay

// Caret 브랜드 마크와 앱 기동 연출(스플래시).
// 이름은 이 마크에서 나왔다 — 교정자가 "여기 넣어라"라고 찍는 삽입 부호 ∧ 가 caret.
// (2026-08-29: Fixer로 정했다가 재검토 후 변경 — "고쳐야 할 것"이라는 프레임이 "아이를 위축시키지
//  않는다"는 이 앱의 원칙과 부딪히고, Play 스토어에 동명 수리 앱이 이미 있었음. 볼트 Task 21)
//
// ⚠️ 스플래시가 별도 화면이 **아닌** 이유(2026-08-29): 처음엔 SplashScreen을 따로 두고 아이콘을
// 화면 정중앙에 뒀는데, 메인(ScanScreen)은 헤더 아래 영역에서 "아이콘+헤드라인+팁" 컬럼을
// 중앙정렬하므로 아이콘이 그만큼 위로 밀린다 — 전환 순간 아이콘이 툭 튀는 게 실기기에서 보였다.
// 지금은 스플래시를 ScanScreen의 한 단계([BrandingPhase])로 만들어서, 아이콘을 **같은 레이아웃
// 코드가 같은 자리에** 배치한다. 주변 요소만 알파로 나타났다 사라지고 아이콘은 아예 움직이지 않는다.

private val GradTop = Color(0xFF0A84FF)
private val GradBottom = Color(0xFF0060DF)

/** 기동 연출 단계. 아이콘은 세 단계 내내 같은 자리에 있고, 주변 요소만 바뀐다. */
enum class BrandingPhase {
    /** 아이콘 + 워드마크 + 크레딧 — 브랜드를 보여주는 구간. */
    SPLASH,
    /** 워드마크·크레딧이 빠지고 아이콘만 남는 사이 구간. */
    HANDOFF,
    /** 평소 상태 — 헤더·안내문구·버튼이 모두 보임. */
    DONE,
}

/** Design Lab에서 비교하는 Reading Time 보조 로고 위치. */
enum class AcademyLogoPlacement {
    ABOVE_MARK,
    UNDER_WORDMARK,
    FOOTER,
}

/**
 * 가로 3:1 학원 로고를 원본의 투명 배경 그대로 표시한다.
 */
@Composable
fun ReadingTimeLogo(width: Dp, modifier: Modifier = Modifier) {
    Image(
        painter = painterResource(R.drawable.reading_time_logo),
        contentDescription = "Reading Time 영어도서관",
        contentScale = ContentScale.FillWidth,
        modifier = modifier.width(width),
    )
}

/**
 * 기동 연출 타이밍. [enabled]가 false면 즉시 [BrandingPhase.DONE](스캔을 끝내고 돌아왔을 때 등
 * 연출을 다시 재생하면 안 되는 경우).
 */
@Composable
fun rememberBrandingPhase(enabled: Boolean): BrandingPhase {
    var phase by remember {
        mutableStateOf(if (enabled) BrandingPhase.SPLASH else BrandingPhase.DONE)
    }
    LaunchedEffect(enabled) {
        if (!enabled) {
            phase = BrandingPhase.DONE
            return@LaunchedEffect
        }
        delay(1150)   // 아이콘·워드마크·크레딧이 다 뜨고 잠깐 머무는 시간
        phase = BrandingPhase.HANDOFF
        delay(420)    // 아이콘만 남기고 넘어가기 전 짧은 숨
        phase = BrandingPhase.DONE
    }
    return phase
}

/**
 * 앱 마크 — 스캔 프레임 + 교정 캐럿. 좌표는 `server/make_app_icons.py`가 런처 아이콘 PNG를
 * 그릴 때 쓰는 것과 **같은 100×100 설계 좌표**라, 마크를 고칠 땐 두 곳을 같이 고쳐야 한다.
 * 화면 안에서는 벡터로 그리므로 밀도별 래스터가 필요 없다.
 */
@Composable
fun CaretMark(size: Dp, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .size(size)
            .clip(RoundedCornerShape(size * 0.2237f))  // iOS 스퀘어클 근사
            .background(Brush.linearGradient(listOf(GradTop, GradBottom))),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) { drawCaretMark() }
    }
}

private fun DrawScope.drawCaretMark() {
    val k = this.size.minDimension / 100f          // 설계 1단위 → px
    fun stroke(width: Float) = Stroke(
        width = width * k, cap = StrokeCap.Round, join = StrokeJoin.Round,
    )

    // 네 모서리 스캔 프레임 — 앱 안 ScanIcon과 같은 모티프라 아이콘·버튼이 같은 언어를 쓴다.
    val r = 5f
    val frame = Path().apply {
        moveTo(22f * k, 36f * k); lineTo(22f * k, 27f * k)          // 좌상
        arcTo(cornerRect(22f, 22f, r, k), 180f, 90f, false)
        lineTo(36f * k, 22f * k)
        moveTo(78f * k, 36f * k); lineTo(78f * k, 27f * k)          // 우상
        arcTo(cornerRect(78f - 2 * r, 22f, r, k), 0f, -90f, false)
        lineTo(64f * k, 22f * k)
        moveTo(22f * k, 64f * k); lineTo(22f * k, 73f * k)          // 좌하
        arcTo(cornerRect(22f, 78f - 2 * r, r, k), 180f, -90f, false)
        lineTo(36f * k, 78f * k)
        moveTo(78f * k, 64f * k); lineTo(78f * k, 73f * k)          // 우하
        arcTo(cornerRect(78f - 2 * r, 78f - 2 * r, r, k), 0f, 90f, false)
        lineTo(64f * k, 78f * k)
    }
    drawPath(frame, Color.White.copy(alpha = 0.55f), style = stroke(7f))

    val caret = Path().apply {                                       // 교정 부호
        moveTo(39f * k, 57f * k)
        lineTo(50f * k, 44f * k)
        lineTo(61f * k, 57f * k)
    }
    drawPath(caret, Color.White, style = stroke(9.5f))
}

/** 설계 좌표 (x,y)를 좌상단으로 하는 한 변 2r 정사각 — arcTo의 타원 경계용. */
private fun cornerRect(x: Float, y: Float, r: Float, k: Float) =
    Rect(Offset(x * k, y * k), Size(2 * r * k, 2 * r * k))
