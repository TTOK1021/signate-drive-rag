"""原本位置と文字装飾の指定から強調文字列を決定的に抽出する。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.query_planner import QueryOutputContract
from signate_drive_rag.retrieval.source_catalog import (
    SourceCatalog,
    SourceResolution,
    synthetic_chunk_id,
)
from signate_drive_rag.retrieval.source_hints import compact_text

STYLE_EXTRACTION_CHANNEL = "style_extraction"

_PAGE_PATTERN = re.compile(r"ページ\s*(?P<number>\d+)", flags=re.IGNORECASE)
_SLIDE_PATTERN = re.compile(r"スライド\s*(?P<number>\d+)", flags=re.IGNORECASE)
_GENERIC_POSITION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])P\s*\.?\s*(?P<number>\d+)(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_COLOR_PATTERNS = {
    "red": (r"赤(?:色|文字|で|の|く|い|を|が)", r"レッド", r"\bred\b"),
    "blue": (r"青(?:色|文字|で|の|く|い|を|が)", r"ブルー", r"\bblue\b"),
    "green": (r"緑(?:色|文字|で|の|を|が)", r"グリーン", r"\bgreen\b"),
    "yellow": (r"黄(?:色|文字|で|の|を|が)", r"イエロー", r"\byellow\b"),
    "orange": (r"橙(?:色|文字|で|の|を|が)", r"オレンジ", r"\borange\b"),
    "purple": (r"紫(?:色|文字|で|の|を|が)", r"パープル", r"\bpurple\b"),
    "black": (r"黒(?:色|文字|で|の|く|い|を|が)", r"ブラック", r"\bblack\b"),
    "white": (r"白(?:色|文字|で|の|く|い|を|が)", r"ホワイト", r"\bwhite\b"),
    "gray": (r"灰(?:色|文字|で|の|を|が)", r"グレー", r"\bgr(?:a|e)y\b"),
}

_LocationKind = Literal["page", "slide", "any"]
_StyleKind = Literal["font", "highlight", "any"]


@dataclass(frozen=True, slots=True)
class _LocationHint:
    number: int
    kind: _LocationKind


@dataclass(frozen=True, slots=True)
class _StyledMatch:
    record: LexicalRecord
    texts: tuple[str, ...]


class StyleExtractionQueryEngine:
    """質問で指定された原本位置と色から文字列を抽出する。"""

    def __init__(self, source_catalog: SourceCatalog) -> None:
        self._source_catalog = source_catalog

    def search(
        self,
        query: str,
        *,
        resolution: SourceResolution,
    ) -> tuple[SearchResult, ...]:
        """位置と色を一意に解釈できる場合だけ決定的な抽出結果を返す。"""
        if not resolution.primary_paths:
            return ()
        location = _extract_location_hint(query)
        color = _extract_color(query)
        requires_complete_list = any(marker in query for marker in ("すべて", "全て"))
        if color is None or (location is None and not requires_complete_list):
            return ()

        style_kind = _extract_style_kind(query)
        target_paths = resolution.primary_paths if location is not None else resolution.all_paths
        matches = tuple(
            match
            for record in self._source_catalog.records_for_paths(target_paths)
            if location is None or _record_matches_location(record, location)
            if (match := _styled_match(record, color=color, style_kind=style_kind)) is not None
        )
        matched_paths = {match.record.relative_path for match in matches}
        # 文書全体を対象にする場合も、複数原本の装飾を混ぜた回答は作らない。
        if len(matched_paths) != 1:
            return ()
        return (_to_search_result(query, location, color, matches),)


def _extract_location_hint(query: str) -> _LocationHint | None:
    patterns: tuple[tuple[re.Pattern[str], _LocationKind], ...] = (
        (_SLIDE_PATTERN, "slide"),
        (_PAGE_PATTERN, "page"),
        (_GENERIC_POSITION_PATTERN, "any"),
    )
    for pattern, kind in patterns:
        match = pattern.search(query)
        if match is not None:
            return _LocationHint(number=int(match.group("number")), kind=kind)
    return None


def _extract_color(query: str) -> str | None:
    matches = tuple(
        color
        for color, patterns in _COLOR_PATTERNS.items()
        if any(re.search(pattern, query, flags=re.IGNORECASE) for pattern in patterns)
    )
    return matches[0] if len(matches) == 1 else None


def _extract_style_kind(query: str) -> _StyleKind:
    if any(marker in query for marker in ("ハイライト", "マーカー")):
        return "highlight"
    if any(marker in query for marker in ("文字色", "フォント色", "赤文字", "青文字")):
        return "font"
    return "any"


def _record_matches_location(record: LexicalRecord, location: _LocationHint) -> bool:
    if location.kind in ("slide", "any") and record.metadata.get("slide_number") == location.number:
        return True
    return (
        location.kind in ("page", "any") and record.metadata.get("page_number") == location.number
    )


def _styled_match(
    record: LexicalRecord,
    *,
    color: str,
    style_kind: _StyleKind,
) -> _StyledMatch | None:
    styled_text = record.metadata.get("styled_text")
    if not isinstance(styled_text, list):
        return None
    texts: list[str] = []
    for item in styled_text:
        if not isinstance(item, dict) or not _style_item_matches(item, color, style_kind):
            continue
        text = item.get("text")
        if isinstance(text, str) and compact_text(text) and text.strip() not in texts:
            texts.append(text.strip())
    if texts and compact_text("".join(texts)) == compact_text(record.text):
        # 装飾runの境界で句読点が分割されても、本文全体が対象なら原文を復元する。
        texts = [record.text.strip()]
    return _StyledMatch(record=record, texts=tuple(texts)) if texts else None


def _style_item_matches(item: dict[str, JsonValue], color: str, style_kind: _StyleKind) -> bool:
    font_color = item.get("font_color_name")
    highlight_color = item.get("highlight_color_name")
    if style_kind == "font":
        return font_color == color
    if style_kind == "highlight":
        return highlight_color == color
    return font_color == color or highlight_color == color


def _to_search_result(
    query: str,
    location: _LocationHint | None,
    color: str,
    matches: tuple[_StyledMatch, ...],
) -> SearchResult:
    texts = tuple(dict.fromkeys(text for match in matches for text in match.texts))
    answer = "、".join(texts)
    records: list[LexicalRecord] = []
    seen_chunk_ids: set[str] = set()
    for match in matches:
        if match.record.chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(match.record.chunk_id)
        records.append(match.record)
    relative_path = records[0].relative_path
    locators = tuple(record.locator or "(不明)" for record in records)
    location_label = "文書全体" if location is None else f"{location.kind}:{location.number}"
    lines = [
        "原本位置と文字装飾に基づく決定的な抽出結果",
        f"対象原本: {relative_path}",
        f"指定位置: {location_label}",
        f"指定色: {color}",
        f"該当文字列: {answer}",
        f"最終回答: {answer}",
        f"根拠位置: {', '.join(locators)}",
    ]
    text = "\n".join(lines)
    locator = locators[0]
    metadata: dict[str, JsonValue] = {
        "deterministic_operation": (
            "styled_text_in_document" if location is None else "styled_text_at_location"
        ),
        "deterministic_answer": answer,
        "requested_color": color,
        "requested_location_kind": "document" if location is None else location.kind,
        "requested_location_number": None if location is None else location.number,
        "source_locators": cast(JsonValue, list(locators)),
        "output_contract": QueryOutputContract(
            requested_fields=("styled_text",),
            response_shape="list" if len(texts) > 1 else "scalar",
            requires_complete_list=any(marker in query for marker in ("すべて", "全て")),
        ).to_metadata(),
    }
    return SearchResult(
        rank=1,
        chunk_id=synthetic_chunk_id(STYLE_EXTRACTION_CHANNEL, relative_path, locator, text),
        relative_path=relative_path,
        locator=locator,
        parser_name="deterministic_style",
        unit_type="styled_text_query_result",
        score=1.0,
        channel_ranks={STYLE_EXTRACTION_CHANNEL: 1},
        text=text,
        metadata=metadata,
    )
