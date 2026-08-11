"""文書構造と明示対象文字列から位置情報を決定的に抽出する。"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.query_planner import QueryOutputContract
from signate_drive_rag.retrieval.source_catalog import (
    SourceCatalog,
    SourceResolution,
    synthetic_chunk_id,
)
from signate_drive_rag.retrieval.source_hints import (
    compact_text,
    extract_query_source_hints,
    match_source_path,
)

STRUCTURAL_QUERY_CHANNEL = "structural_query"

_QUOTED_TEXT_PATTERN = re.compile(r"[「『](?P<text>[^」』]+)[」』]")
_CHAPTER_NUMBER_PATTERN = re.compile(r"^\s*(?:第\s*)?(?P<number>\d+)(?:\s*章|[.\uFF0E、:\s]|$)")


class StructuralQueryEngine:
    """見出し階層から安全に確定できる原本位置を抽出する。"""

    def __init__(self, source_catalog: SourceCatalog) -> None:
        self._source_catalog = source_catalog

    def search(
        self,
        query: str,
        *,
        resolution: SourceResolution,
    ) -> tuple[SearchResult, ...]:
        """明示対象が一意の章へ属するときだけ章番号を返す。"""
        if not any(marker in query for marker in ("章番号", "何章", "どの章")):
            return ()
        target_match = _QUOTED_TEXT_PATTERN.search(query)
        if target_match is None:
            return ()
        target = target_match.group("text").strip()
        if len(compact_text(target)) < 4:
            return ()

        records = _source_records(query, resolution, self._source_catalog)
        grouped: dict[tuple[str, int], list[LexicalRecord]] = defaultdict(list)
        for record in records:
            heading_path = _heading_path(record)
            if not _record_contains_target(record, heading_path, target):
                continue
            chapter_number = _chapter_number(heading_path)
            if chapter_number is not None:
                grouped[(record.relative_path, chapter_number)].append(record)
        # 同じ記述が複数の原本・章にある場合は、通常検索へ判断を委ねる。
        if len(grouped) != 1:
            return ()

        (relative_path, chapter_number), evidence_records = next(iter(grouped.items()))
        ordered_records = tuple(
            sorted(evidence_records, key=lambda record: (record.record_index, record.chunk_id))
        )
        locators = tuple(dict.fromkeys(record.locator or "(不明)" for record in ordered_records))
        answer = str(chapter_number)
        lines = [
            "見出し階層に基づく決定的な章番号抽出結果",
            f"対象原本: {relative_path}",
            f"対象記述: {target}",
            f"最終回答: {answer}",
            f"根拠位置: {', '.join(locators)}",
        ]
        text = "\n".join(lines)
        locator = locators[0]
        metadata: dict[str, JsonValue] = {
            "deterministic_operation": "heading_chapter_number",
            "deterministic_answer": answer,
            "matched_text": target,
            "source_locators": cast(JsonValue, list(locators)),
            "output_contract": QueryOutputContract(
                requested_fields=("chapter_number",),
                response_shape="scalar",
                requires_complete_list=False,
            ).to_metadata(),
        }
        return (
            SearchResult(
                rank=1,
                chunk_id=synthetic_chunk_id(
                    STRUCTURAL_QUERY_CHANNEL,
                    relative_path,
                    locator,
                    text,
                ),
                relative_path=relative_path,
                locator=locator,
                parser_name="deterministic_structure",
                unit_type="structural_query_result",
                score=1.0,
                channel_ranks={STRUCTURAL_QUERY_CHANNEL: 1},
                text=text,
                metadata=metadata,
            ),
        )


def _source_records(
    query: str,
    resolution: SourceResolution,
    source_catalog: SourceCatalog,
) -> tuple[LexicalRecord, ...]:
    if resolution.all_paths:
        return source_catalog.records_for_paths(resolution.all_paths)
    hints = extract_query_source_hints(query)
    if hints.source_label is None:
        return ()
    return tuple(
        record
        for record in source_catalog.all_records()
        if match_source_path(hints, record.relative_path).source_label_matches
    )


def _record_contains_target(
    record: LexicalRecord,
    heading_path: tuple[str, ...],
    target: str,
) -> bool:
    compact_target = compact_text(target)
    return compact_target in compact_text(record.text) or any(
        compact_target in compact_text(heading) for heading in heading_path
    )


def _heading_path(record: LexicalRecord) -> tuple[str, ...]:
    value = record.metadata.get("heading_path")
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return ()
    return tuple(cast(list[str], value))


def _chapter_number(heading_path: tuple[str, ...]) -> int | None:
    for heading in reversed(heading_path):
        match = _CHAPTER_NUMBER_PATTERN.match(heading)
        if match is not None:
            return int(match.group("number"))
    return None
