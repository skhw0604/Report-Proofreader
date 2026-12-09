package com.example.proofreader.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.remember
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * 디자인 언어 = **iOS / Human Interface** (2026-08-20 사용자 선택, 볼트 [[Task 16]] 2안).
 * Compose지만 UIKit 룩을 재현한다: 시스템 그레이 배경 + 흰 그룹 카드 + 얇은 구분선 + 블루 틴트,
 * 그림자 최소·계층은 배경색으로. Material3 ColorScheme에 없는 iOS 전용 역할(그룹 배경/구분선/
 * secondaryLabel/green/fill 등)은 아래 [AppColors]로 따로 제공한다.
 */
@Immutable
data class AppColors(
    val groupedBg: Color,      // systemGroupedBackground — 화면 배경
    val card: Color,           // secondarySystemGroupedBackground — 그룹 셀 배경
    val label: Color,          // 기본 텍스트
    val secondaryLabel: Color, // 보조 텍스트
    val separator: Color,      // 셀 구분선
    val tint: Color,           // 시스템 블루 (버튼/링크/강조)
    val red: Color,            // systemRed — 원문(고쳐질 단어)/오류
    val green: Color,          // systemGreen — 교정 제안(고친 단어)
    val fill: Color,           // tertiarySystemFill — 태그 칩 배경
)

private val LightAppColors = AppColors(
    groupedBg = Color(0xFFF2F2F7),
    card = Color(0xFFFFFFFF),
    label = Color(0xFF1C1C1E),
    secondaryLabel = Color(0xFF8E8E93),
    separator = Color(0xFFE4E4E9),
    tint = Color(0xFF007AFF),
    red = Color(0xFFFF3B30),
    green = Color(0xFF34C759),
    fill = Color(0xFFE9E9EF),
)

private val DarkAppColors = AppColors(
    groupedBg = Color(0xFF000000),
    card = Color(0xFF1C1C1E),
    label = Color(0xFFFFFFFF),
    secondaryLabel = Color(0xFF98989F),
    separator = Color(0xFF38383A),
    tint = Color(0xFF0A84FF),
    red = Color(0xFFFF453A),
    green = Color(0xFF30D158),
    fill = Color(0xFF2C2C2E),
)

val LocalAppColors = staticCompositionLocalOf { LightAppColors }

/** 어디서든 `appColors.tint` 처럼 iOS 색을 읽는다. */
val appColors: AppColors
    @Composable get() = LocalAppColors.current

// iOS 텍스트 스케일(대략치) — SF 대신 시스템 폰트를 쓰되 크기·굵기로 iOS 위계를 낸다.
// scale은 태블릿에서만 1을 넘는다([LayoutSpec.typeScale]) — 보는 거리가 멀어서.
private fun iosTypography(scale: Float) = Typography(
    titleLarge = TextStyle(fontSize = 34.sp * scale, lineHeight = 41.sp * scale, fontWeight = FontWeight.Bold, letterSpacing = (-0.4).sp),
    titleMedium = TextStyle(fontSize = 20.sp * scale, lineHeight = 25.sp * scale, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.2).sp),
    titleSmall = TextStyle(fontSize = 17.sp * scale, lineHeight = 22.sp * scale, fontWeight = FontWeight.SemiBold),
    bodyLarge = TextStyle(fontSize = 17.sp * scale, lineHeight = 23.sp * scale),
    bodyMedium = TextStyle(fontSize = 15.sp * scale, lineHeight = 20.sp * scale),
    bodySmall = TextStyle(fontSize = 13.sp * scale, lineHeight = 18.sp * scale),
    labelSmall = TextStyle(fontSize = 12.sp * scale, lineHeight = 16.sp * scale, letterSpacing = 0.2.sp),
)

private fun lightScheme(c: AppColors) = lightColorScheme(
    primary = c.tint,
    onPrimary = Color.White,
    background = c.groupedBg,
    onBackground = c.label,
    surface = c.card,
    onSurface = c.label,
    surfaceVariant = c.fill,
    onSurfaceVariant = c.secondaryLabel,
    error = c.red,
    outlineVariant = c.separator,
)

private fun darkScheme(c: AppColors) = darkColorScheme(
    primary = c.tint,
    onPrimary = Color.White,
    background = c.groupedBg,
    onBackground = c.label,
    surface = c.card,
    onSurface = c.label,
    surfaceVariant = c.fill,
    onSurfaceVariant = c.secondaryLabel,
    error = c.red,
    outlineVariant = c.separator,
)

@Composable
fun ReportProofreaderTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    val appColors = if (darkTheme) DarkAppColors else LightAppColors

    // 화면 크기(회전 포함)가 바뀌면 Configuration이 갱신되고 레이아웃 규칙도 따라 바뀐다.
    val configuration = LocalConfiguration.current
    val layoutSpec = remember(configuration.screenWidthDp, configuration.screenHeightDp) {
        LayoutSpec(widthDp = configuration.screenWidthDp, heightDp = configuration.screenHeightDp)
    }
    val typography = remember(layoutSpec.typeScale) { iosTypography(layoutSpec.typeScale) }

    CompositionLocalProvider(
        LocalAppColors provides appColors,
        LocalLayout provides layoutSpec,
    ) {
        MaterialTheme(
            colorScheme = if (darkTheme) darkScheme(appColors) else lightScheme(appColors),
            typography = typography,
            content = content,
        )
    }
}
