package com.example.proofreader.ui.theme

import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.min

/**
 * 화면 폭 등급 — 경계값(600/840dp)은 Material 윈도우 사이즈 클래스와 동일하게 맞춘다.
 * Compact = 폰 세로, Medium = 태블릿 세로/폴더블, Expanded = 태블릿 가로.
 */
enum class WidthClass { Compact, Medium, Expanded }

/**
 * 폰/태블릿 대응 레이아웃 규칙을 한 곳에 모은 토큰 (2026-08-22, 태블릿 비율 대응).
 *
 * 두 가지 축을 **일부러 분리**해서 쓴다:
 * - [widthClass] = *지금* 화면이 얼마나 넓은가 → 단(컬럼) 배치·본문 최대 폭을 정한다.
 * - [smallestWidthDp] = 회전해도 안 변하는 최소 폭(sw) → 이 기기가 태블릿인가를 정하고,
 *   글자·버튼 크기 확대는 여기에만 건다. 폰을 가로로 눕히면 폭은 840dp를 넘지만 태블릿은
 *   아니므로 글자까지 커지면 안 되기 때문.
 *
 * 태블릿에서 본문 폭을 화면 끝까지 늘리지 않는 이유: 교정 결과는 긴 영어 문장이라 한 줄이
 * 1200dp를 넘어가면 눈이 다음 줄을 못 찾는다(가독성 한계 대략 70~90자).
 */
@Immutable
data class LayoutSpec(val widthDp: Int, val heightDp: Int) {

    val widthClass: WidthClass = when {
        widthDp < 600 -> WidthClass.Compact
        widthDp < 840 -> WidthClass.Medium
        else -> WidthClass.Expanded
    }

    /** 세로/가로 중 짧은 쪽 — 안드로이드 `sw600dp` 리소스 한정자와 같은 기준. */
    val smallestWidthDp: Int = min(widthDp, heightDp)

    /** 태블릿(7인치 이상)인가. 글자/터치 타깃 확대 여부는 이 값으로만 판단한다. */
    val isTablet: Boolean = smallestWidthDp >= 600

    /** 세로 공간이 빠듯한가(가로로 누운 폰 등) — 히어로/여백을 줄인다. */
    val isShort: Boolean = heightDp < 520

    /** 타이포 배율 — 태블릿은 보는 거리가 멀어 조금 키운다. */
    val typeScale: Float = when {
        smallestWidthDp >= 720 -> 1.15f
        smallestWidthDp >= 600 -> 1.08f
        else -> 1f
    }

    /** 한 단짜리 화면의 최대 폭. Compact에서는 제한 없음(=화면 꽉 채움). */
    val pageMaxWidth: Dp = when (widthClass) {
        WidthClass.Compact -> Dp.Unspecified
        WidthClass.Medium -> 660.dp
        WidthClass.Expanded -> 720.dp
    }

    /** 인셋 그룹/헤더의 좌우 여백. */
    val gutter: Dp = if (isTablet) 20.dp else 16.dp

    /** 결과 화면을 좌(교정본)/우(수정 사항)로 나눌지 — 가로로 충분히 넓을 때만. */
    val twoPane: Boolean = widthClass == WidthClass.Expanded

    /** 스캔 화면 히어로 아이콘 크기. */
    val heroSize: Dp = when {
        isShort -> 76.dp
        isTablet -> 128.dp
        else -> 96.dp
    }

    /** 채움형 버튼 높이 — 태블릿은 터치 타깃을 키운다. */
    val buttonHeight: Dp = if (isTablet) 58.dp else 50.dp

    /** 채움형 버튼 최대 폭 — 태블릿에서 가로로 늘어져 우스워지지 않게. */
    val actionMaxWidth: Dp = if (isTablet) 380.dp else Dp.Unspecified
}

/** 기본값은 대표적인 폰 세로(1080×2400 @2.625). Preview 등 Provider 밖에서도 안전하게 동작. */
val LocalLayout = compositionLocalOf { LayoutSpec(widthDp = 411, heightDp = 914) }

/** 어디서든 `layout.twoPane` 처럼 레이아웃 규칙을 읽는다. */
val layout: LayoutSpec
    @Composable get() = LocalLayout.current
