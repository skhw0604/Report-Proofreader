package com.example.proofreader.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.VerticalDivider
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Print
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.proofreader.data.Correction
import com.example.proofreader.data.ProofreadResult
import com.example.proofreader.ui.theme.WidthClass
import com.example.proofreader.ui.theme.appColors
import com.example.proofreader.ui.theme.layout

// 교정 결과 화면과 그 하위 섹션들.
@Composable
fun ResultScreen(
    result: ProofreadResult,
    onRescan: () -> Unit,
    onHome: () -> Unit,
    onPrint: () -> Unit = {},
    onOpenDeveloperMode: () -> Unit = {},
) {
    val spec = layout
    // 회전(태블릿에서 잦다)해도 펼침 상태가 날아가지 않게 Saveable.
    var showDetail by rememberSaveable { mutableStateOf(false) }

    // 2단일 때는 화면 폭을 다 쓴다(각 단이 알아서 좁아지므로 가독성 문제 없음).
    PageScaffold(maxWidth = if (spec.twoPane) Dp.Unspecified else spec.pageMaxWidth) {
        IosHeader(
            "Correction Result",
            subtitle = "교정 결과",
            trailing = {
                IconButton(onClick = onPrint) {
                    Icon(Icons.Filled.Print, contentDescription = "현재 결과 인쇄", tint = appColors.tint)
                }
            },
            onTitleLongPress = onOpenDeveloperMode,
        )

        if (spec.twoPane) {
            // 가로로 넓은 화면: 왼쪽 교정본 / 오른쪽 수정 사항 — 원문과 지적을 나란히 두고 눈만 옮기게.
            Row(modifier = Modifier.weight(1f).fillMaxWidth()) {
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .verticalScroll(rememberScrollState()),
                ) {
                    CorrectedSection(result)
                    Spacer(Modifier.height(24.dp))
                }
                VerticalDivider(thickness = 0.5.dp, color = appColors.separator)
                LazyColumn(modifier = Modifier.weight(1f).fillMaxHeight()) {
                    item { CorrectionsSection(result) }
                    item { ExplanationSection(result, showDetail) { showDetail = !showDetail } }
                    item { Spacer(Modifier.height(24.dp)) }
                }
            }
        } else {
            LazyColumn(modifier = Modifier.weight(1f)) {
                item { CorrectedSection(result) }
                item { CorrectionsSection(result) }
                item { ExplanationSection(result, showDetail) { showDetail = !showDetail } }
                item { Spacer(Modifier.height(24.dp)) }
            }
        }

        ResultActionBar(onHome = onHome, onRescan = onRescan)
    }
}

/**
 * 결과 화면 하단 액션 바. 스캔이 끝난 뒤 갈 곳을 전부 여기 모은다 — 처음으로(스캔 대기 화면),
 * 다시 스캔. 결과를 보고 나면 반드시 이 둘 중 하나를 하게 되므로 항상 보이게 고정.
 * (복사 버튼은 2026-08-28 제거 — 실사용에서 안 쓰여 화면만 복잡하게 했음.)
 */
@Composable
private fun ResultActionBar(onHome: () -> Unit, onRescan: () -> Unit) {
    val spec = layout
    HorizontalDivider(thickness = 0.5.dp, color = appColors.separator)

    if (spec.widthClass == WidthClass.Compact) {
        // 폰: 주 버튼을 폭 전체로 두고 보조 버튼은 아래에.
        Column(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            ProminentButton(text = "Scan Again", onClick = onRescan, leadingIcon = { ScanIcon() })
            PlainButton("Home", onHome)
        }
    } else {
        // 태블릿: 한 줄로 — 왼쪽에 이탈(처음으로), 오른쪽에 주 동작(다시 스캔).
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = spec.gutter, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            PlainButton("Home", onHome)
            Spacer(Modifier.weight(1f))
            ProminentButton(
                text = "Scan Again",
                onClick = onRescan,
                modifier = Modifier.width(240.dp),
                leadingIcon = { ScanIcon() },
            )
        }
    }
}

@Composable
private fun CorrectedSection(result: ProofreadResult) {
    Column {
        SectionLabel("교정본", textEn = "Corrected Text")
        InsetGroup {
            val suggestions = remember(result) { result.corrections.map { it.suggestion } }
            Text(
                highlightedCorrected(result.correctedText, suggestions),
                style = MaterialTheme.typography.bodyLarge,
                color = appColors.label,
                modifier = Modifier.padding(16.dp),
            )
        }
    }
}

@Composable
private fun CorrectionsSection(result: ProofreadResult) {
    Column {
        SectionLabel("수정 사항 · ${result.corrections.size}건", textEn = "Corrections · ${result.corrections.size}")
        InsetGroup {
            if (result.corrections.isEmpty()) {
                BilingualText(
                    "No corrections needed — nice writing!", "고칠 곳을 찾지 못했어요. 잘 썼네요!",
                    enFontSize = 15.sp, enFontWeight = FontWeight.Normal, koFontSize = 13.sp,
                    modifier = Modifier.padding(16.dp),
                )
            } else {
                result.corrections.forEachIndexed { i, c ->
                    if (i > 0) CellDivider()
                    CorrectionCell(i + 1, c)
                }
            }
        }
    }
}

@Composable
private fun ExplanationSection(result: ProofreadResult, showDetail: Boolean, onToggle: () -> Unit) {
    if (result.detailedExplanation.isBlank()) return
    Column {
        SectionLabel("설명", textEn = "Explanation")
        InsetGroup {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(onClick = onToggle)
                    .padding(16.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                BilingualText("Detailed Explanation", "상세한 설명", enFontSize = 17.sp, enFontWeight = FontWeight.Normal, koFontSize = 12.sp)
                Text(if (showDetail) "Collapse" else "View", color = appColors.tint, fontSize = 15.sp)
            }
            if (showDetail) {
                CellDivider()
                Text(
                    result.detailedExplanation,
                    style = MaterialTheme.typography.bodyMedium,
                    color = appColors.secondaryLabel,
                    modifier = Modifier.padding(16.dp),
                )
            }
        }
    }
}

/**
 * 원문(`c.original`)은 LLM이 OCR 원문을 그대로 인용한 것이라, 그 구간이 물리적으로 여러 줄에
 * 걸쳐 있었으면 줄바꿈(`\n`)까지 그대로 들어있다(예: "wear\nmany pocket cloth"). 이 칸은 한 줄
 * 인라인 대조("원문 → 교정")용이라 줄바꿈이 그대로 들어오면 Text가 그걸 실제 개행으로 그려서
 * 칸 하나가 몇 배로 늘어나고 카드 전체 레이아웃이 밀린다(2026-08-28 실기기에서 발견) — 표시
 * 직전에 공백으로 합친다.
 */
// Regex 는 여기서 한 번만 컴파일한다 — 예전엔 oneLine() 안에서 만들어서, 교정 항목 하나당
// 두 번씩(원문·제안) × 재구성마다 새로 컴파일됐다. 항목이 10여 개면 스크롤 한 프레임에
// 정규식 20여 개를 컴파일하는 셈이라 스크롤이 걸렸다(2026-08-29 성능 점검).
private val NEWLINE_RUN = Regex("\\s*\\n\\s*")

private fun oneLine(s: String): String = s.replace(NEWLINE_RUN, " ").trim()

/**
 * 원문 → 교정 대조 한 줄. **하나의 `Text`에 `AnnotatedString`으로** 만든다 — 예전엔 Text 3개를
 * 나란히 놓은 `Row`였는데, 실기기에서 교정 단어가 길면 마지막 Text(교정본)가 한 글자씩
 * 세로로 쪼개져 늘어나는 버그가 실제로 발생함(2026-08-28, 폭 제약이 없는 Row 안에서 뒤쪽
 * 자식의 사용 가능 폭이 이상하게 좁게 잡히는 것으로 보임). 한 Text로 합치면 일반 문단처럼
 * 단어 단위로 줄바꿈되어 이 문제 자체가 성립하지 않는다.
 */
@Composable
private fun CorrectionCell(number: Int, c: Correction) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Text("$number.", fontSize = 12.sp, color = appColors.secondaryLabel, modifier = Modifier.padding(top = 3.dp))
        Spacer(Modifier.width(8.dp))
        if (c.type.isNotBlank()) {
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .background(appColors.fill)
                    .padding(horizontal = 8.dp, vertical = 3.dp),
            ) {
                Text(c.type.uppercase(), fontSize = 12.sp, color = appColors.secondaryLabel, fontWeight = FontWeight.Medium)
            }
            Spacer(Modifier.width(12.dp))
        }
        Column(modifier = Modifier.weight(1f)) {
            // 항목·색이 그대로면 다시 만들지 않는다 — 스크롤 중 재구성마다 문자열을 새로
            // 조립하던 것을 캐시(2026-08-29 성능 점검).
            val colors = appColors
            val diff = remember(c, colors) {
                buildAnnotatedString {
                    withStyle(SpanStyle(color = colors.red, fontSize = 15.sp, textDecoration = TextDecoration.LineThrough)) {
                        append(oneLine(c.original))
                    }
                    withStyle(SpanStyle(color = colors.secondaryLabel, fontSize = 13.sp)) {
                        append("  →  ")
                    }
                    withStyle(SpanStyle(color = colors.green, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)) {
                        append(oneLine(c.suggestion))
                    }
                }
            }
            Text(diff)
        }
    }
}

/**
 * 교정본 안의 "고친 단어"(=제안 단어)에 얇은 밑줄만 긋는다 — 색으로 강조하면 아이가 자기 글을
 * 자연스럽게 읽는 흐름이 깨져서, 처음 구현했을 때처럼 검정 한 톤으로 되돌리고 표시만 밑줄로
 * 남긴다(2026-08-28 결정). 항목별 대조가 필요하면 아래 [CorrectionCell] 목록에 빨강·초록으로
 * 그대로 있음 — 여긴 "읽기", 거긴 "대조"라 역할이 다르다.
 */
@Composable
private fun highlightedCorrected(text: String, suggestions: List<String>): AnnotatedString {
    // 교정 항목 하나당 정규식을 컴파일해 본문 전체를 훑는다 — 항목이 10여 개면 한 번에
    // 정규식 10여 개 컴파일 + 본문 10여 회 스캔이다. remember 가 없을 땐 이게 스크롤 중
    // 재구성마다 돌아서 눈에 띄게 걸렸다(2026-08-29 성능 점검). 본문·제안이 그대로면 재사용.
    return remember(text, suggestions) {
        buildAnnotatedString {
            append(text)
            suggestions.asSequence()
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .distinct()
                .forEach { s ->
                    Regex("\\b" + Regex.escape(s) + "\\b").findAll(text).forEach { m ->
                        addStyle(
                            SpanStyle(textDecoration = TextDecoration.Underline),
                            m.range.first,
                            m.range.last + 1,
                        )
                    }
                }
        }
    }
}
