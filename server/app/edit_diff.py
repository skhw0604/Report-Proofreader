"""Build exact, item-sized correction cards from a before/after text pair."""

import difflib
import re

from .schemas import Correction

_ATOM = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|\s+|[^\w\s]+|\w+")
_WORD = re.compile(r"[A-Za-z]+")
_LEXICAL_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _type_of(old: str, new: str) -> str:
    old_words, new_words = _WORD.findall(old), _WORD.findall(new)
    if old_words == new_words:
        return "punctuation"
    edits = [
        (tag, old_words[a:b], new_words[c:d])
        for tag, a, b, c, d in difflib.SequenceMatcher(
            None, [w.lower() for w in old_words], [w.lower() for w in new_words],
            autojunk=False,
        ).get_opcodes()
        if tag != "equal"
    ]
    if len(edits) == 1:
        tag, removed, added = edits[0]
        if tag == "replace" and len(removed) == len(added) == 1:
            before, after = removed[0].lower(), added[0].lower()
            if (min(len(before), len(after)) >= 3
                    and not before.startswith(after) and not after.startswith(before)
                    and difflib.SequenceMatcher(None, before, after).ratio() >= 0.72):
                return "spelling"
    return "grammar"


def correction_cards(original: str, corrected: str) -> list[Correction]:
    """Separate nearby edits while keeping every card an exact replacement."""
    before = list(_ATOM.finditer(original))
    after = list(_ATOM.finditer(corrected))
    if not before or not after:
        raise ValueError("empty proofreading text")
    opcodes = [
        (i1, i2, j1, j2)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, [m.group() for m in before], [m.group() for m in after],
            autojunk=False,
        ).get_opcodes()
        if tag != "equal"
    ]
    spans: list[tuple[int, int, int, int]] = []
    for index, (i1, i2, j1, j2) in enumerate(opcodes):
        previous_end = opcodes[index - 1][1] if index else 0
        next_start = opcodes[index + 1][0] if index + 1 < len(opcodes) else len(before)
        # An insertion/deletion needs an unchanged neighbor so its original
        # and suggestion remain nonempty, displayable replacements.
        if i1 == i2 or j1 == j2:
            if i1 > previous_end and j1 > 0:
                i1 -= 1
                j1 -= 1
            elif i2 < next_start and j2 < len(after):
                i2 += 1
                j2 += 1
            else:
                raise ValueError("cannot anchor edit")
        spans.append((i1, i2, j1, j2))

    cards = _build_cards(original, corrected, before, after, spans)
    cards = _group_adjacent_suspicious_replacements(original, corrected, cards)
    cards = _group_crossed_replacements(original, corrected, cards)
    return _group_related_grammar(original, corrected, cards)


def _group_adjacent_suspicious_replacements(
    original: str, corrected: str, cards: list[Correction],
) -> list[Correction]:
    """Keep a local word reorder together without coarsening the entire report."""
    positions = []
    cursor = 0
    for card in cards:
        start = original.find(card.original, cursor)
        if start < 0:
            return cards
        end = start + len(card.original)
        positions.append((start, end))
        # Anchoring can intentionally reuse a word from the previous card.
        cursor = start + 1

    grouped = []
    grouped_positions = []
    index = 0
    while index < len(cards):
        if index + 1 < len(cards):
            first, second = cards[index:index + 2]
            start, middle = positions[index]
            next_start, end = positions[index + 1]
            gap = original[middle:next_start]
            if (_suspicious_replacement(first) and _suspicious_replacement(second)
                    and gap.isspace() and "\n" not in gap):
                grouped.append(Correction(
                    original=original[start:end],
                    suggestion=first.suggestion + gap + second.suggestion,
                    type="grammar", explanation="",
                ))
                grouped_positions.append((start, end))
                index += 2
                continue
        grouped.append(cards[index])
        grouped_positions.append(positions[index])
        index += 1

    rebuilt = original
    shift = 0
    for (start, _), card in zip(grouped_positions, grouped):
        expected = start + shift
        if rebuilt[expected:expected + len(card.original)] != card.original:
            return cards
        rebuilt = rebuilt[:expected] + card.suggestion + rebuilt[expected + len(card.original):]
        shift += len(card.suggestion) - len(card.original)
    return grouped if rebuilt == corrected else cards


def _group_related_grammar(original: str, corrected: str, cards: list[Correction]) -> list[Correction]:
    """Keep adjacent edits to one grammatical phrase in a single card."""
    positions = []
    cursor = 0
    for card in cards:
        start = original.find(card.original, cursor)
        if start < 0:
            return cards
        end = start + len(card.original)
        positions.append((start, end))
        cursor = start + 1

    grouped = []
    grouped_positions = []
    index = 0
    while index < len(cards):
        if index + 1 < len(cards):
            first, second = cards[index:index + 2]
            start, middle = positions[index]
            next_start, end = positions[index + 1]
            gap = original[middle:next_start]
            first_keeps_word_count = len(_LEXICAL_WORD.findall(first.original)) == len(_LEXICAL_WORD.findall(first.suggestion))
            second_keeps_word_count = len(_LEXICAL_WORD.findall(second.original)) == len(_LEXICAL_WORD.findall(second.suggestion))
            if (first.type == second.type == "grammar" and next_start >= middle
                    and len(gap) <= 2
                    and (not gap or gap.isspace())
                    and not (first_keeps_word_count and second_keeps_word_count)):
                old = original[start:end]
                new = first.suggestion + gap + second.suggestion
                grouped.append(Correction(original=old, suggestion=new, type="grammar", explanation=""))
                grouped_positions.append((start, end))
                index += 2
                continue
        grouped.append(cards[index])
        grouped_positions.append(positions[index])
        index += 1

    rebuilt = original
    shift = 0
    for (start, _), card in zip(grouped_positions, grouped):
        expected = start + shift
        if rebuilt[expected:expected + len(card.original)] != card.original:
            return cards
        rebuilt = rebuilt[:expected] + card.suggestion + rebuilt[expected + len(card.original):]
        shift += len(card.suggestion) - len(card.original)
    return grouped if rebuilt == corrected else cards


def _suspicious_replacement(card: Correction) -> bool:
    old, new = _WORD.findall(card.original), _WORD.findall(card.suggestion)
    return (len(old) == len(new) == 1 and min(len(old[0]), len(new[0])) >= 4
            and difflib.SequenceMatcher(None, old[0].lower(), new[0].lower()).ratio() < 0.4)


def _group_crossed_replacements(
    original: str, corrected: str, cards: list[Correction],
) -> list[Correction]:
    """Repair a locally misaligned word pair without coarsening unrelated edits."""
    positions = []
    cursor = 0
    for card in cards:
        start = original.find(card.original, cursor)
        if start < 0:
            return cards
        positions.append((start, start + len(card.original)))
        cursor = start + 1

    def similar_to_any(word: str, text: str) -> bool:
        return any(difflib.SequenceMatcher(None, word.lower(), candidate.lower()).ratio() >= 0.7
                   for candidate in _WORD.findall(text))

    ranges = []
    for index, card in enumerate(cards):
        if not _suspicious_replacement(card):
            continue
        old_word = _WORD.findall(card.original)[0]
        new_word = _WORD.findall(card.suggestion)[0]
        left = (index > 0
                and 0 <= positions[index][0] - positions[index - 1][1] <= 2
                and similar_to_any(old_word, cards[index - 1].suggestion))
        right = (index + 1 < len(cards)
                 and 0 <= positions[index + 1][0] - positions[index][1] <= 2
                 and similar_to_any(new_word, cards[index + 1].original))
        if left or right:
            ranges.append((index - int(left), index + int(right) + 1))
    if not ranges:
        return cards

    merged_ranges = []
    for start, end in ranges:
        if merged_ranges and start <= merged_ranges[-1][1]:
            previous_start, previous_end = merged_ranges[-1]
            merged_ranges[-1] = (previous_start, max(previous_end, end))
        else:
            merged_ranges.append((start, end))

    grouped = []
    next_index = 0
    for first, last in merged_ranges:
        grouped.extend(cards[next_index:first])
        start = positions[first][0]
        end = max(position[1] for position in positions[first:last])
        replacement = original[start:end]
        shift = 0
        for index in range(first, last):
            card = cards[index]
            expected = positions[index][0] - start + shift
            if replacement[expected:expected + len(card.original)] != card.original:
                return cards
            replacement = (replacement[:expected] + card.suggestion
                           + replacement[expected + len(card.original):])
            shift += len(card.suggestion) - len(card.original)
        grouped.append(Correction(original=original[start:end], suggestion=replacement,
                                  type=_type_of(original[start:end], replacement), explanation=""))
        next_index = last
    grouped.extend(cards[next_index:])

    rebuilt = original
    for card in grouped:
        if card.original not in rebuilt:
            return cards
        rebuilt = rebuilt.replace(card.original, card.suggestion, 1)
    return grouped if rebuilt == corrected else cards


def _build_cards(original: str, corrected: str, before: list, after: list,
                 spans: list[tuple[int, int, int, int]]) -> list[Correction]:
    cards: list[Correction] = []
    working = original
    shift = 0
    for index, (i1, i2, j1, j2) in enumerate(spans):
        left_limit = spans[index - 1][1] if index else 0
        right_limit = spans[index + 1][0] if index + 1 < len(spans) else len(before)
        while True:
            start, end = before[i1].start(), before[i2 - 1].end()
            new_start, new_end = after[j1].start(), after[j2 - 1].end()
            old, new = original[start:end], corrected[new_start:new_end]
            expected = start + shift
            if old and working.find(old) == expected:
                break
            if i1 > left_limit and j1 > 0 and before[i1 - 1].group() == after[j1 - 1].group():
                i1 -= 1
                j1 -= 1
            elif i2 < right_limit and j2 < len(after) and before[i2].group() == after[j2].group():
                i2 += 1
                j2 += 1
            else:
                # Identical phrases sometimes need the previous edit as context.
                # Merge only that pair; all other edits remain separate cards.
                if index:
                    left = spans[index - 1]
                    merged = (left[0], spans[index][1], left[2], spans[index][3])
                    return _build_cards(original, corrected, before, after,
                                        [*spans[:index - 1], merged, *spans[index + 1:]])
                if len(spans) > 1:
                    right = spans[1]
                    merged = (spans[0][0], right[1], spans[0][2], right[3])
                    return _build_cards(original, corrected, before, after,
                                        [merged, *spans[2:]])
                raise ValueError("cannot identify correction span")
        if old == new:
            continue
        cards.append(Correction(original=old, suggestion=new, type=_type_of(old, new), explanation=""))
        working = working[:expected] + new + working[expected + len(old):]
        shift += len(new) - len(old)
    if working != corrected:
        raise ValueError("correction cards do not reproduce corrected text")
    return cards
