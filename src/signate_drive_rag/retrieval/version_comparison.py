"""旧版と最新版の構造化表を比較し、確定できる変更だけを抽出する。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.query_planner import QueryOutputContract
from signate_drive_rag.retrieval.source_catalog import (
    VERSION_VARIANT_RELATION,
    SourceCatalog,
    SourceResolution,
    synthetic_chunk_id,
)
from signate_drive_rag.retrieval.source_hints import compact_text

VERSION_COMPARISON_CHANNEL = "version_comparison"

_OLD_DIRECTORY_NAMES = frozenset({"old", "archive", "archives", "backup"})
_COMPARISON_MARKERS = ("比較", "変更", "差分", "変更前", "変更後")
_OLD_MARKERS = ("旧版", "変更前", "old", "archive", "backup")
_NEW_MARKERS = ("最新版", "変更後", "新しい", "最新")
_ROW_PATTERN = re.compile(r"^行(?P<number>\d+):\s*(?P<values>.*)$")
_VERSION_SUFFIX_PATTERN = re.compile(
    r"(?:[._ -](?:final|latest)|[._ -](?:v|ver|version)?\d+|"
    r"[._ -]\d{4}[._-]\d{1,2}[._-]\d{1,2})$",
    flags=re.IGNORECASE,
)
_MAX_SAFE_DIFFERENCES = 20


@dataclass(frozen=True, slots=True)
class _TableRow:
    """版をまたいで照合できる表の1行。"""

    table_key: str
    row_key: str
    values: tuple[str, ...]
    headers: tuple[str, ...]
    locator: str


@dataclass(frozen=True, slots=True)
class _CellDifference:
    """同じ表行で変更された1セル。"""

    label: str
    old_value: str
    new_value: str
    old_locator: str
    new_locator: str


class VersionComparisonQueryEngine:
    """関連付け済みの旧版・最新版から表セル差分を決定的に求める。"""

    def __init__(self, source_catalog: SourceCatalog) -> None:
        self._source_catalog = source_catalog

    def search(
        self,
        query: str,
        *,
        resolution: SourceResolution,
    ) -> tuple[SearchResult, ...]:
        """比較対象とセル差分が一意に確定した場合だけ合成根拠を返す。"""
        if not _is_version_comparison_query(query):
            return ()
        version_pair = _select_version_pair(resolution)
        if version_pair is None:
            return ()
        old_path, new_path = version_pair
        old_rows = _table_rows(self._source_catalog.records_for_paths((old_path,)))
        new_rows = _table_rows(self._source_catalog.records_for_paths((new_path,)))
        differences = _compare_rows(old_rows, new_rows)
        if not differences or len(differences) > _MAX_SAFE_DIFFERENCES:
            return ()
        return (_to_search_result(old_path, new_path, differences),)


def _is_version_comparison_query(query: str) -> bool:
    normalized = query.casefold()
    return (
        any(marker.casefold() in normalized for marker in _COMPARISON_MARKERS)
        and any(marker.casefold() in normalized for marker in _OLD_MARKERS)
        and any(marker.casefold() in normalized for marker in _NEW_MARKERS)
    )


def _select_version_pair(resolution: SourceResolution) -> tuple[str, str] | None:
    current_paths = tuple(path for path in resolution.primary_paths if not _is_old_path(path))
    old_paths = tuple(
        path
        for path in resolution.related_paths
        if resolution.relation_by_path.get(path) == VERSION_VARIANT_RELATION and _is_old_path(path)
    )
    pairs = tuple(
        (old_path, new_path)
        for old_path in old_paths
        for new_path in current_paths
        if _version_family_key(old_path) == _version_family_key(new_path)
    )
    if len(pairs) != 1:
        return None
    return pairs[0]


def _is_old_path(path: str) -> bool:
    return any(part.casefold() in _OLD_DIRECTORY_NAMES for part in PurePosixPath(path).parts)


def _version_family_key(path: str) -> tuple[tuple[str, ...], str, str]:
    parsed = PurePosixPath(path)
    parent = tuple(
        compact_text(part)
        for part in parsed.parts[:-1]
        if part.casefold() not in _OLD_DIRECTORY_NAMES
    )
    stem = compact_text(_VERSION_SUFFIX_PATTERN.sub("", parsed.stem))
    return parent, stem, parsed.suffix.casefold()


def _table_rows(records: tuple[LexicalRecord, ...]) -> dict[tuple[str, str], _TableRow]:
    rows: dict[tuple[str, str], _TableRow] = {}
    conflicting_keys: set[tuple[str, str]] = set()
    for record in records:
        if "table_rows" not in record.unit_type:
            continue
        lines = record.text.splitlines()
        headers = _headers(lines)
        table_key = _table_key(record)
        for line in lines:
            match = _ROW_PATTERN.match(line)
            if match is None:
                continue
            values = tuple(value.strip() for value in match.group("values").split("|"))
            row_key = next((value for value in values if value != ""), "")
            if row_key == "" or len(values) < 2:
                continue
            key = (table_key, row_key)
            row = _TableRow(
                table_key=table_key,
                row_key=row_key,
                values=values,
                headers=headers,
                locator=f"{table_key}/row:{match.group('number')}",
            )
            existing = rows.get(key)
            if existing is not None and existing.values != row.values:
                conflicting_keys.add(key)
                continue
            rows[key] = row
    for key in conflicting_keys:
        rows.pop(key, None)
    return rows


def _headers(lines: list[str]) -> tuple[str, ...]:
    for line in lines:
        if line.startswith("列:"):
            return tuple(value.strip() for value in line.removeprefix("列:").split("|"))
    return ()


def _table_key(record: LexicalRecord) -> str:
    source_locator = record.metadata.get("source_locator")
    if isinstance(source_locator, str) and source_locator.strip() != "":
        return source_locator
    return (record.locator or "table").split("/row:", maxsplit=1)[0]


def _compare_rows(
    old_rows: dict[tuple[str, str], _TableRow],
    new_rows: dict[tuple[str, str], _TableRow],
) -> tuple[_CellDifference, ...]:
    differences: list[_CellDifference] = []
    for key in sorted(old_rows):
        old_row = old_rows[key]
        new_row = new_rows.get(key)
        if new_row is None or len(old_row.values) != len(new_row.values):
            continue
        changed_columns = tuple(
            index
            for index, (old_value, new_value) in enumerate(
                zip(old_row.values, new_row.values, strict=True)
            )
            if old_value != new_value
        )
        for column_index in changed_columns:
            label = _difference_label(old_row, column_index, len(changed_columns))
            differences.append(
                _CellDifference(
                    label=label,
                    old_value=old_row.values[column_index],
                    new_value=new_row.values[column_index],
                    old_locator=old_row.locator,
                    new_locator=new_row.locator,
                )
            )
    return tuple(differences)


def _difference_label(row: _TableRow, column_index: int, changed_column_count: int) -> str:
    header = row.headers[column_index] if column_index < len(row.headers) else ""
    if column_index > 0 and row.values[0] != "":
        if changed_column_count == 1:
            return row.values[0]
        return f"{row.values[0]} ({header or f'列{column_index + 1}'})"
    return header or row.row_key


def _to_search_result(
    old_path: str,
    new_path: str,
    differences: tuple[_CellDifference, ...],
) -> SearchResult:
    answer = "、".join(
        f"{difference.label}\uff1a{difference.old_value} → {difference.new_value}"
        for difference in differences
    )
    locators = tuple(
        dict.fromkeys(
            locator
            for difference in differences
            for locator in (difference.old_locator, difference.new_locator)
        )
    )
    text = "\n".join(
        (
            "決定的な版比較結果",
            f"変更前原本: {old_path}",
            f"変更後原本: {new_path}",
            *(f"変更: {line}" for line in answer.split("、")),
            f"最終回答: {answer}",
        )
    )
    metadata: dict[str, JsonValue] = {
        "deterministic_operation": "version_table_diff",
        "deterministic_answer": answer,
        "old_relative_path": old_path,
        "new_relative_path": new_path,
        "source_locators": cast(JsonValue, list(locators)),
        "output_contract": QueryOutputContract(
            requested_fields=("変更前", "変更後"),
            response_shape="list" if len(differences) > 1 else "scalar",
            requires_complete_list=True,
        ).to_metadata(),
    }
    locator = locators[0]
    return SearchResult(
        rank=1,
        chunk_id=synthetic_chunk_id(
            VERSION_COMPARISON_CHANNEL,
            old_path,
            new_path,
            answer,
        ),
        relative_path=new_path,
        locator=locator,
        parser_name="version_table_diff",
        unit_type="version_comparison_result",
        score=1.0,
        channel_ranks={VERSION_COMPARISON_CHANNEL: 1},
        text=text,
        metadata=metadata,
    )
