"""라인 병합 — Vision 이 한 줄을 여러 조각으로 쪼개 내놓는 것을 실제 줄로 되묶는다.

**`app/` 에 두는 이유**: 프로덕션 OCR(`app/ocr.py`)과 학습 데이터 생성(`training/ocr_boxes.py`)이
**같은 줄 검출을 써야** 한다. 2026-08-30 감사에서 이게 갈라져 있는 걸 발견했다 — 학습 라벨은
병합해서 문장으로 만들면서 정작 프로덕션은 조각난 채로 교정 LLM 에 넘기고 있었다. 학습·평가·서빙이
같은 전처리를 공유하도록 여기 두고 양쪽에서 import 한다(training 은 개발 도구라 반대 방향은 안 됨).

bbox 는 Vision 정규화 좌표 (x, y, w, h) — 원점 좌하단, 0~1.
"""

# 줄 병합 (2026-08-30)
#
# 문제: Vision 은 한 줄을 여러 observation 으로 쪼개 내놓는 일이 잦다. 그대로 "한 줄"로 쓰면
# 학습 라벨의 39.8%(605/1519)가 2단어 이하 조각이 된다 — 손글씨 OCR에서 가장 큰 무기인 문맥을
# 버리는 셈이고, 프로덕션 교정 LLM 에도 조각난 텍스트가 간다. 실측 예: C24 의 라벨
# met / and / she / went / exploring 은 이어 붙이면 한 문장이다.
#
# 왜 y 클러스터링이 아니라 x 순서 체이닝인가: 손글씨는 한 줄 안에서도 baseline 이 기울어서
# 같은 줄의 y 편차가 이웃 줄과의 간격보다 클 수 있다(C21 실측: 한 줄 안에서 yc 0.296→0.323,
# 그 아래 줄은 0.262 — 단순 y 임계값이면 두 줄이 뒤섞인다). 그래서 줄 전체 평균이 아니라
# **그 줄의 마지막 조각**과 비교해 기울기를 따라간다. 가장 강한 신호는 x 다 — 같은 줄의
# 조각들은 x 구간이 겹치지 않는다.
#
# 임계값은 샘플 16페이지(488조각) 스윕으로 정함: y겹침은 0.2~0.6 구간에서 결과가 거의 안
# 변했고(x 겹침 조건이 이미 걸러줌), 지배적인 건 x간격이었다. 6.0 → 488조각이 348줄이 되고
# 2단어 이하가 55.5%→30.5%. 10.0 이면 23%까지 내려가지만 본문에 오른쪽 체크리스트가 달라붙는
# 오염이 실제로 생겼다('Gingerbread BO%. •Spaces • Spelling') — 그래서 6.0.
# 0.3 이었다가 0.5 로 올림(2026-08-30, 검수 1차 피드백). 줄 간격이 좁고 글씨가 기운 곳에서
# **아랫줄 왼쪽과 윗줄 오른쪽이 한 줄로 묶이는** 실패가 나왔다(C24: "didn't"+"come"(아랫줄) +
# "but her parents"(윗줄)). 실패 두 건의 y겹침이 0.33 으로 최하위였고 정상 병합은 0.58 부터라
# 0.5 에서 깨끗이 갈린다. 총 줄 수는 348→349, 병합 98→97 건으로 잃는 게 거의 없다.
Y_OVERLAP_MIN = 0.5   # 두 박스의 y구간 겹침 / 둘 중 작은 높이
X_GAP_MAX_H = 6.0     # 가로 간격이 글자 높이의 이 배수를 넘으면 다른 칼럼으로 본다


def _y_overlap(a: tuple, b: tuple) -> float:
    _, ay, _, ah = a
    _, by, _, bh = b
    ov = min(ay + ah, by + bh) - max(ay, by)
    return ov / min(ah, bh) if min(ah, bh) > 0 else 0.0


def merge_line_groups(boxes: list[dict], y_min: float = Y_OVERLAP_MIN,
                      x_gap_max_h: float = X_GAP_MAX_H) -> list[list[int]]:
    """observation 들을 실제 줄로 묶는다. 반환: 줄마다 원본 인덱스 리스트(왼→오 순서),
    줄 순서는 위→아래."""
    order = sorted(range(len(boxes)), key=lambda i: boxes[i]["bbox"][0])
    lines: list[dict] = []
    for i in order:
        x, _, _, h = boxes[i]["bbox"]
        best, best_ov = None, 0.0
        for ln in lines:
            lx, _, lw, lh = ln["last"]
            if x < lx + lw:                              # x 겹침 → 같은 줄일 수 없다
                continue
            if x - (lx + lw) > x_gap_max_h * min(h, lh):  # 너무 멀다 → 다른 칼럼
                continue
            ov = _y_overlap(boxes[i]["bbox"], ln["last"])
            if ov >= y_min and ov > best_ov:
                best, best_ov = ln, ov
        if best is None:
            lines.append({"idx": [i], "last": boxes[i]["bbox"]})
        else:
            best["idx"].append(i)
            best["last"] = boxes[i]["bbox"]
    lines.sort(key=lambda ln: -(boxes[ln["idx"][0]]["bbox"][1] + boxes[ln["idx"][0]]["bbox"][3] / 2))
    return [ln["idx"] for ln in lines]


def merge_boxes(boxes: list[dict]) -> list[dict]:
    """merge_line_groups 를 적용해 합쳐진 줄 목록을 만든다.
    반환: [{"text", "bbox", "source_indices"}] — bbox 는 구성 조각들을 감싸는 사각형,
    source_indices 는 합치기 전 observation 인덱스(검수 결과 마이그레이션에 쓴다)."""
    out = []
    for idxs in merge_line_groups(boxes):
        members = [boxes[i] for i in idxs]
        xs0 = min(b["bbox"][0] for b in members)
        ys0 = min(b["bbox"][1] for b in members)
        xs1 = max(b["bbox"][0] + b["bbox"][2] for b in members)
        ys1 = max(b["bbox"][1] + b["bbox"][3] for b in members)
        merged = {
            "text": " ".join(b["text"] for b in members),
            "bbox": (xs0, ys0, xs1 - xs0, ys1 - ys0),
            "source_indices": list(idxs),
            # 크롭 패딩 기준. 합친 bbox 높이로 패딩을 주면(기울어진 줄은 세로로 길어진다)
            # 위아래 줄이 크롭에 끌려 들어온다 — 조각 높이를 기준으로 삼아야 한 줄만 잘린다.
            "member_h": max(b["bbox"][3] for b in members),
        }
        # OCR 런타임이 confidence/top candidates를 제공하면 병합 뒤에도 원본 observation 단위로
        # 보존한다. 서로 다른 조각의 2순위 후보를 문자열 하나로 억지 결합하면 실제 Vision 후보가
        # 아닌 조합을 만들게 되므로, line-level 가짜 top-2 대신 원본 조각 목록을 그대로 남긴다.
        observations = []
        confidences = []
        for index, member in zip(idxs, members):
            confidence = member.get("confidence")
            if confidence is not None:
                confidences.append(float(confidence))
            observations.append({
                "source_index": index,
                "text": member["text"],
                "bbox": member["bbox"],
                "confidence": confidence,
                "candidates": member.get("candidates", []),
                "words": member.get("words", []),
            })
        if any(item["confidence"] is not None or item["candidates"] for item in observations):
            merged["observations"] = observations
        if confidences:
            merged["confidence_mean"] = sum(confidences) / len(confidences)
            merged["confidence_min"] = min(confidences)
        out.append(merged)
    return out
