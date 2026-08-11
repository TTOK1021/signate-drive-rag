"""CSV・XLSXのフィルターと集計を決定的に実行する。"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import PurePosixPath
from typing import cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.query_planner import (
    QueryCondition,
    QueryOutputContract,
    QueryPlanner,
    TableLookupPlan,
    TableQueryPlan,
    column_query_names,
)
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

STRUCTURED_DATA_CHANNEL = "structured_data"

_ROW_PATTERN = re.compile(r"^行(\d+):\s*(.*)$")
_PERSON_PATTERN = re.compile(r"([ぁ-んァ-ン一-龯々〆ヶ]+(?:\s+|・)[ぁ-んァ-ン一-龯々〆ヶ]+)さん")
_ASSIGNMENT_COLUMN_MARKERS = ("担当者", "担当", "アサイン", "メンバー", "氏名", "名前")
_ROLE_COLUMN_MARKERS = ("役割", "ロール", "担当", "タスク名", "フェーズ")


@dataclass(frozen=True, slots=True)
class StructuredTableRow:
    """原本位置を保持した表の1行。"""

    relative_path: str
    sheet_name: str | None
    row_number: int
    values: dict[str, str]
    locator: str

    @property
    def identity(self) -> str:
        """原本内で一意な論理行IDを返す。"""
        if self.sheet_name is None:
            return f"{self.relative_path}#row:{self.row_number}"
        return f"{self.relative_path}#sheet:{self.sheet_name}/row:{self.row_number}"


class StructuredDataIntegrityError(ValueError):
    """同じ原本位置から矛盾する表データが復元された場合の例外。"""


class StructuredDataQueryEngine:
    """自然言語から安全に解釈できる表操作だけを実行する。"""

    def __init__(self, source_catalog: SourceCatalog) -> None:
        self._source_catalog = source_catalog
        self._query_planner = QueryPlanner()

    def search(
        self,
        query: str,
        *,
        resolution: SourceResolution,
    ) -> tuple[SearchResult, ...]:
        """対象原本が解決でき、演算を確定できた場合だけ合成根拠を返す。"""
        if not resolution.primary_paths:
            return ()
        # 旧版などの関連原本は比較用であり、単一表の集計へ混ぜると二重計上になる。
        records = self._source_catalog.records_for_paths(resolution.primary_paths)
        alias_expansions = self._source_catalog.query_alias_expansions(query)
        timeline_records = _timeline_source_records(records, alias_expansions)
        timeline_result = _timeline_duration_result(
            query,
            load_structured_rows(timeline_records),
            alias_expansions=alias_expansions,
        )
        if timeline_result is not None:
            return (_result_to_search_result(timeline_result),)

        rows = load_structured_rows(records)
        assignment_result = _assignment_membership_result(query, rows)
        if assignment_result is not None:
            return (_result_to_search_result(assignment_result),)

        pivot_result = _pivot_grouped_argmax_result(query, records, rows)
        if pivot_result is not None:
            return (_result_to_search_result(pivot_result),)

        metadata_result = _metadata_query_result(query, records)
        if metadata_result is not None:
            return (_result_to_search_result(metadata_result),)

        headers = tuple(dict.fromkeys(header for row in rows for header in row.values))
        lookup_operation = self._query_planner.plan_table_lookup(query, headers)
        if lookup_operation is not None:
            lookup_result = _table_lookup_result(query, lookup_operation, rows)
            if lookup_result is not None:
                return (_result_to_search_result(lookup_result),)
        operation = self._query_planner.plan_table(query, headers)
        if operation is None:
            return ()
        operation_rows = _select_operation_rows(query, operation, rows)
        if not operation_rows:
            return ()
        result = _execute_operation(operation, operation_rows)
        if result is None:
            return ()
        return (_result_to_search_result(result),)


@dataclass(frozen=True, slots=True)
class _StructuredResult:
    relative_path: str
    locator: str
    text: str
    metadata: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _PivotOperation:
    """Pivot定義から復元した元表への集計操作。"""

    relative_path: str
    source_sheet: str
    row_fields: tuple[str, ...]
    data_field: str
    data_field_label: str


@dataclass(frozen=True, slots=True)
class _DatedRow:
    """質問中のイベント表現と対応した日付付き表行。"""

    alias: str
    formal_name: str
    row: StructuredTableRow
    occurred_at: datetime
    match_score: int


@dataclass(frozen=True, slots=True)
class _TableCandidate:
    """1つの原本とシートに属する、集計可能な表。"""

    relative_path: str
    sheet_name: str | None
    rows: tuple[StructuredTableRow, ...]


def _timeline_source_records(
    records: tuple[LexicalRecord, ...],
    alias_expansions: tuple[tuple[str, str], ...],
) -> tuple[LexicalRecord, ...]:
    formal_terms = tuple(compact_text(formal_name) for _alias, formal_name in alias_expansions)
    matched_paths = frozenset(
        record.relative_path
        for record in records
        if record.parser_name == "openpyxl_xlsx"
        and any(
            term in compact_text(record.relative_path.rsplit("/", maxsplit=1)[-1])
            for term in formal_terms
        )
    )
    return tuple(record for record in records if record.relative_path in matched_paths)


def _assignment_membership_result(
    query: str,
    rows: tuple[StructuredTableRow, ...],
) -> _StructuredResult | None:
    if not any(marker in query for marker in ("アサイン", "役割")):
        return None
    person_match = _PERSON_PATTERN.search(query)
    if person_match is None:
        return None
    person_name = person_match.group(1).replace("・", " ").strip()
    assignment_rows = tuple(
        row for row in rows if any(_is_assignment_column(column) for column in row.values)
    )
    if not assignment_rows:
        return None

    matched_rows = tuple(
        row
        for row in assignment_rows
        if any(
            compact_text(person_name) in compact_text(value)
            for column, value in row.values.items()
            if _is_assignment_column(column)
        )
    )
    lines = [
        "決定的な担当者表の所属判定結果",
        f"対象者: {person_name}",
    ]
    evidence_rows: tuple[StructuredTableRow, ...]
    deterministic_answer: str | None
    if not matched_rows:
        lines.extend(
            [
                "判定: アサインされていない",
                f"確認した担当行数: {len(assignment_rows)}",
            ]
        )
        evidence_rows = assignment_rows[:20]
        deterministic_answer = "アサインされていない"
    else:
        role_values = sorted(
            {
                value
                for row in matched_rows
                for column, value in row.values.items()
                if _is_role_column(column) and value.strip() != ""
            }
        )
        lines.extend(
            [
                "判定: アサインあり",
                f"役割・担当: {', '.join(role_values) if role_values else '(表に明示なし)'}",
            ]
        )
        evidence_rows = matched_rows
        deterministic_answer = "、".join(role_values) if role_values else None
    return _structured_result(
        evidence_rows[0].relative_path,
        tuple((row, Decimal(0)) for row in evidence_rows),
        lines,
        operation="assignment_membership",
        deterministic_answer=deterministic_answer,
        output_contract=QueryOutputContract(
            requested_fields=("役割",),
            response_shape="list" if len(matched_rows) > 1 else "scalar",
            requires_complete_list=False,
        ),
    )


def _is_assignment_column(column: str) -> bool:
    return any(marker in column for marker in _ASSIGNMENT_COLUMN_MARKERS)


def _is_role_column(column: str) -> bool:
    return any(marker in column for marker in _ROLE_COLUMN_MARKERS)


def load_structured_rows(records: tuple[LexicalRecord, ...]) -> tuple[StructuredTableRow, ...]:
    """検索recordからCSV・XLSXの論理行を重複なく復元する。"""
    delimited_rows: dict[tuple[str, int], StructuredTableRow] = {}
    xlsx_cells: dict[tuple[str, str, int], dict[str, str]] = defaultdict(dict)
    xlsx_header_rows: dict[tuple[str, str], int] = {}
    for record in records:
        if record.parser_name == "delimited_text" and record.unit_type == "table_rows":
            for row in _delimited_rows(record):
                key = (row.relative_path, row.row_number)
                existing_row = delimited_rows.get(key)
                if existing_row is not None and existing_row.values != row.values:
                    raise StructuredDataIntegrityError(
                        f"同じ原本行から異なる値が復元されました: {row.identity}"
                    )
                delimited_rows[key] = row
            continue
        if record.parser_name != "openpyxl_xlsx" or record.unit_type != "xlsx_table_rows":
            continue
        sheet_name = _metadata_string(record.metadata.get("sheet_name"))
        if sheet_name is None:
            continue
        columns, parsed_rows = _parse_table_lines(record.text)
        for row_number, row_values in parsed_rows:
            for column, value in zip(columns, row_values, strict=False):
                row_key = (record.relative_path, sheet_name, row_number)
                existing_cell = xlsx_cells[row_key].get(column)
                if existing_cell is not None and existing_cell != value:
                    identity = f"{record.relative_path}#sheet:{sheet_name}/row:{row_number}"
                    raise StructuredDataIntegrityError(
                        f"同じ原本セルから異なる値が復元されました: {identity}/{column}"
                    )
                xlsx_cells[row_key][column] = value
        header_row = _metadata_int(record.metadata.get("header_row_number"))
        if header_row is not None:
            sheet_key = (record.relative_path, sheet_name)
            existing_header = xlsx_header_rows.get(sheet_key)
            if existing_header is not None and existing_header != header_row:
                raise StructuredDataIntegrityError(
                    "同じシートから異なるヘッダー行が復元されました: "
                    f"{record.relative_path}#sheet:{sheet_name}"
                )
            xlsx_header_rows[sheet_key] = header_row

    xlsx_rows = _xlsx_rows(xlsx_cells, xlsx_header_rows)
    return tuple(
        sorted(
            [*delimited_rows.values(), *xlsx_rows],
            key=lambda row: (
                row.relative_path.casefold(),
                row.sheet_name or "",
                row.row_number,
            ),
        )
    )


def _delimited_rows(record: LexicalRecord) -> list[StructuredTableRow]:
    headers = _metadata_string_list(record.metadata.get("headers"))
    if headers is None:
        return []
    _columns, parsed_rows = _parse_table_lines(record.text)
    return [
        StructuredTableRow(
            relative_path=record.relative_path,
            sheet_name=None,
            row_number=row_number,
            values=dict(zip(headers, values, strict=False)),
            locator=f"row:{row_number}",
        )
        for row_number, values in parsed_rows
    ]


def _xlsx_rows(
    cells: dict[tuple[str, str, int], dict[str, str]],
    header_rows: dict[tuple[str, str], int],
) -> list[StructuredTableRow]:
    rows: list[StructuredTableRow] = []
    grouped_row_numbers: dict[tuple[str, str], set[int]] = defaultdict(set)
    for relative_path, sheet_name, row_number in cells:
        grouped_row_numbers[(relative_path, sheet_name)].add(row_number)
    for (relative_path, sheet_name), row_numbers in grouped_row_numbers.items():
        header_row_number = header_rows.get((relative_path, sheet_name), min(row_numbers))
        header_row_number = _promoted_header_row_number(
            cells,
            relative_path=relative_path,
            sheet_name=sheet_name,
            row_numbers=row_numbers,
            header_row_number=header_row_number,
        )
        header_cells = cells.get((relative_path, sheet_name, header_row_number), {})
        for row_number in sorted(row_numbers):
            if row_number == header_row_number:
                continue
            row_cells = cells[(relative_path, sheet_name, row_number)]
            values = {
                (header_cells.get(column) or column): value
                for column, value in sorted(row_cells.items())
            }
            rows.append(
                StructuredTableRow(
                    relative_path=relative_path,
                    sheet_name=sheet_name,
                    row_number=row_number,
                    values=values,
                    locator=f"sheet:{sheet_name}/row:{row_number}",
                )
            )
    return rows


def _promoted_header_row_number(
    cells: dict[tuple[str, str, int], dict[str, str]],
    *,
    relative_path: str,
    sheet_name: str,
    row_numbers: set[int],
    header_row_number: int,
) -> int:
    header_cells = cells.get((relative_path, sheet_name, header_row_number), {})
    non_empty_headers = tuple(value for value in header_cells.values() if value.strip())
    if len(non_empty_headers) > 1:
        return header_row_number
    following_rows = sorted(number for number in row_numbers if number > header_row_number)
    if not following_rows:
        return header_row_number
    candidate_number = following_rows[0]
    candidate_cells = cells.get((relative_path, sheet_name, candidate_number), {})
    # 結合セルの表題をヘッダーと誤認した場合だけ、直後の複数列行へ昇格する。
    if sum(bool(value.strip()) for value in candidate_cells.values()) >= 2:
        return candidate_number
    return header_row_number


def _parse_table_lines(text: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    columns: list[str] = []
    rows: list[tuple[int, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("列:"):
            columns = _split_table_values(line.split(":", maxsplit=1)[1])
            continue
        match = _ROW_PATTERN.match(line)
        if match is not None:
            rows.append((int(match.group(1)), _split_table_values(match.group(2))))
    return columns, rows


def _split_table_values(text: str) -> list[str]:
    return [value.strip().replace("\\|", "|") for value in text.split(" | ")]


def _select_operation_rows(
    query: str,
    operation: TableQueryPlan,
    rows: tuple[StructuredTableRow, ...],
) -> tuple[StructuredTableRow, ...]:
    grouped_rows: dict[tuple[str, str | None], list[StructuredTableRow]] = defaultdict(list)
    for row in rows:
        grouped_rows[(row.relative_path, row.sheet_name)].append(row)

    required_columns = {
        operation.average_column,
        *(condition.column for condition in operation.conditions),
    }
    if operation.group_column is not None:
        required_columns.add(operation.group_column)
    if operation.nearest_id_column is not None:
        required_columns.add(operation.nearest_id_column)

    candidates: list[_TableCandidate] = []
    for (relative_path, sheet_name), table_rows in sorted(
        grouped_rows.items(),
        key=lambda item: (item[0][0].casefold(), item[0][1] or ""),
    ):
        ordered_rows = tuple(sorted(table_rows, key=lambda row: row.row_number))
        available_columns = {column for row in ordered_rows for column in row.values}
        if not required_columns.issubset(available_columns):
            continue
        if not any(
            _matches_conditions(row, operation.conditions)
            and _decimal_value(row.values.get(operation.average_column)) is not None
            for row in ordered_rows
        ):
            continue
        candidates.append(
            _TableCandidate(
                relative_path=relative_path,
                sheet_name=sheet_name,
                rows=ordered_rows,
            )
        )

    if not candidates:
        return ()
    equivalent_groups = _equivalent_table_groups(tuple(candidates))
    selected_group = _select_table_group(query, equivalent_groups)
    if selected_group is None:
        return ()
    representative = sorted(
        selected_group,
        key=lambda candidate: (
            -len(candidate.rows),
            -_table_query_score(query, candidate),
            candidate.relative_path.casefold(),
            candidate.sheet_name or "",
        ),
    )[0]
    return representative.rows


def _table_lookup_result(
    query: str,
    operation: TableLookupPlan,
    rows: tuple[StructuredTableRow, ...],
) -> _StructuredResult | None:
    grouped_rows: dict[tuple[str, str | None], list[StructuredTableRow]] = defaultdict(list)
    for row in rows:
        grouped_rows[(row.relative_path, row.sheet_name)].append(row)

    required_columns = {
        operation.output_column,
        *(condition.column for condition in operation.conditions),
    }
    candidates: list[_TableCandidate] = []
    for (relative_path, sheet_name), table_rows in sorted(
        grouped_rows.items(),
        key=lambda item: (item[0][0].casefold(), item[0][1] or ""),
    ):
        ordered_rows = tuple(sorted(table_rows, key=lambda row: row.row_number))
        available_columns = {column for row in ordered_rows for column in row.values}
        if not required_columns.issubset(available_columns):
            continue
        if not any(_matches_lookup_conditions(row, operation.conditions) for row in ordered_rows):
            continue
        candidates.append(
            _TableCandidate(
                relative_path=relative_path,
                sheet_name=sheet_name,
                rows=ordered_rows,
            )
        )
    if not candidates:
        return None

    selected_group = _select_table_group(query, _equivalent_table_groups(tuple(candidates)))
    if selected_group is None:
        return None
    representative = sorted(
        selected_group,
        key=lambda candidate: (
            -len(candidate.rows),
            -_table_query_score(query, candidate),
            candidate.relative_path.casefold(),
            candidate.sheet_name or "",
        ),
    )[0]
    matched_rows = tuple(
        row for row in representative.rows if _matches_lookup_conditions(row, operation.conditions)
    )
    output_values = tuple(
        dict.fromkeys(
            value
            for row in matched_rows
            if (value := row.values.get(operation.output_column, "")).strip()
        )
    )
    if not output_values:
        return None

    deterministic_answer = "、".join(output_values)
    lines = [
        "列条件に基づく決定的な表抽出結果",
        f"条件: {_format_conditions(operation.conditions)}",
        f"出力列: {operation.output_column}",
        f"一致件数: {len(matched_rows)}",
        f"最終回答: {deterministic_answer}",
    ]
    return _structured_result(
        representative.relative_path,
        tuple((row, Decimal(0)) for row in matched_rows),
        lines,
        operation="categorical_table_lookup",
        deterministic_answer=deterministic_answer,
        output_contract=operation.output_contract,
    )


def _matches_lookup_conditions(
    row: StructuredTableRow,
    conditions: tuple[QueryCondition, ...],
) -> bool:
    for condition in conditions:
        actual = row.values.get(condition.column)
        if actual is None or condition.operator != "eq":
            return False
        if _categorical_value(actual) != _categorical_value(condition.value):
            return False
    return True


def _categorical_value(value: str) -> str:
    without_numbering = re.sub(
        r"^\s*(?:第\s*)?\d+(?:[.-]\d+)*\s*[.\uFF0E、:]?\s*",
        "",
        value,
    )
    return compact_text(without_numbering)


def _equivalent_table_groups(
    candidates: tuple[_TableCandidate, ...],
) -> tuple[tuple[_TableCandidate, ...], ...]:
    remaining = set(range(len(candidates)))
    groups: list[tuple[_TableCandidate, ...]] = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        indexes = {start}
        pending = [start]
        while pending:
            current = pending.pop()
            for candidate_index in sorted(remaining):
                if not _tables_are_equivalent(candidates[current], candidates[candidate_index]):
                    continue
                remaining.remove(candidate_index)
                indexes.add(candidate_index)
                pending.append(candidate_index)
        groups.append(tuple(candidates[index] for index in sorted(indexes)))
    return tuple(groups)


def _tables_are_equivalent(first: _TableCandidate, second: _TableCandidate) -> bool:
    if not _table_names_are_related(first, second):
        return False
    if _table_schema(first) != _table_schema(second):
        return False
    first_rows = _table_row_fingerprints(first)
    second_rows = _table_row_fingerprints(second)
    smaller_count = min(first_rows.total(), second_rows.total())
    if smaller_count == 0:
        return False
    overlapping_count = (first_rows & second_rows).total()
    # 断片的なプレビューも同じ論理表へまとめつつ、似ただけの別表は混ぜない。
    return overlapping_count * 100 >= smaller_count * 95


def _table_names_are_related(first: _TableCandidate, second: _TableCandidate) -> bool:
    first_names = _table_names(first)
    second_names = _table_names(second)
    return any(
        first_name == second_name
        or (
            min(len(first_name), len(second_name)) >= 4
            and (first_name in second_name or second_name in first_name)
        )
        for first_name in first_names
        for second_name in second_names
    )


def _table_names(candidate: _TableCandidate) -> frozenset[str]:
    names = {compact_text(PurePosixPath(candidate.relative_path).stem)}
    if candidate.sheet_name is not None:
        names.add(compact_text(candidate.sheet_name))
    return frozenset(name for name in names if name != "")


def _table_schema(candidate: _TableCandidate) -> frozenset[str]:
    return frozenset(compact_text(column) for row in candidate.rows for column in row.values)


def _table_row_fingerprints(
    candidate: _TableCandidate,
) -> Counter[tuple[tuple[str, str], ...]]:
    return Counter(
        tuple(
            sorted(
                (compact_text(column), _canonical_cell_value(value))
                for column, value in row.values.items()
            )
        )
        for row in candidate.rows
        if any(value.strip() != "" for value in row.values.values())
    )


def _canonical_cell_value(value: str) -> str:
    numeric_value = _decimal_value(value)
    if numeric_value is not None:
        return f"number:{_format_decimal(numeric_value)}"
    return f"text:{compact_text(value)}"


def _select_table_group(
    query: str,
    groups: tuple[tuple[_TableCandidate, ...], ...],
) -> tuple[_TableCandidate, ...] | None:
    if len(groups) == 1:
        return groups[0]
    scored_groups = tuple(
        (max(_table_query_score(query, candidate) for candidate in group), group)
        for group in groups
    )
    maximum_score = max(score for score, _group in scored_groups)
    winners = tuple(group for score, group in scored_groups if score == maximum_score)
    # 複数の独立表を暗黙に連結すると正しい計算を保証できないため、曖昧時は回答しない。
    return winners[0] if maximum_score > 0 and len(winners) == 1 else None


def _table_query_score(query: str, candidate: _TableCandidate) -> int:
    hints = extract_query_source_hints(query)
    path_match = match_source_path(hints, candidate.relative_path)
    score = path_match.score
    compact_query = compact_text(query)
    path_stem = compact_text(PurePosixPath(candidate.relative_path).stem)
    if len(path_stem) >= 4 and path_stem in compact_query:
        score += 40
    if candidate.sheet_name is not None:
        sheet_name = compact_text(candidate.sheet_name)
        if len(sheet_name) >= 2 and sheet_name in compact_query:
            score += 40
    return score


def _execute_operation(
    operation: TableQueryPlan,
    rows: tuple[StructuredTableRow, ...],
) -> _StructuredResult | None:
    filtered_rows = tuple(row for row in rows if _matches_conditions(row, operation.conditions))
    if not filtered_rows:
        return None
    if operation.group_column is not None:
        return _grouped_average_result(operation, filtered_rows)

    numeric_rows = tuple(
        (row, value)
        for row in filtered_rows
        if (value := _decimal_value(row.values.get(operation.average_column))) is not None
    )
    if not numeric_rows:
        return None
    average = sum((value for _row, value in numeric_rows), Decimal(0)) / len(numeric_rows)
    lines = [
        "決定的な表フィルター・集計結果",
        f"対象原本: {numeric_rows[0][0].relative_path}",
        f"条件: {_format_conditions(operation.conditions)}",
        f"対象行数: {len(numeric_rows)}",
        f"{operation.average_column}の平均: {_format_decimal(average)}",
    ]
    deterministic_answer = _format_decimal(average)
    if operation.round_to_integer:
        rounded = average.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        deterministic_answer = str(rounded)
        lines.append(f"四捨五入した整数: {rounded}")
    if operation.nearest_id_column is not None:
        minimum_distance = min(abs(value - average) for _row, value in numeric_rows)
        nearest_rows = tuple(
            row for row, value in numeric_rows if abs(value - average) == minimum_distance
        )
        nearest_values = sorted(
            {
                row.values.get(operation.nearest_id_column, "")
                for row in nearest_rows
                if row.values.get(operation.nearest_id_column, "") != ""
            }
        )
        nearest_average_value = (
            _decimal_value(nearest_rows[0].values[operation.average_column]) or average
        )
        lines.append(
            f"平均に最も近い{operation.average_column}: {_format_decimal(nearest_average_value)}"
        )
        deterministic_answer = "、".join(nearest_values)
        lines.append(f"{operation.nearest_id_column}: {deterministic_answer}")
    lines.append(f"最終回答: {deterministic_answer}")
    return _structured_result(
        numeric_rows[0][0].relative_path,
        numeric_rows,
        lines,
        operation="filtered_average",
        deterministic_answer=deterministic_answer,
        output_contract=operation.output_contract,
    )


def _grouped_average_result(
    operation: TableQueryPlan,
    rows: tuple[StructuredTableRow, ...],
) -> _StructuredResult | None:
    if operation.group_column is None:
        return None
    grouped: dict[str, list[tuple[StructuredTableRow, Decimal]]] = defaultdict(list)
    for row in rows:
        group_value = row.values.get(operation.group_column, "")
        numeric_value = _decimal_value(row.values.get(operation.average_column))
        if group_value != "" and numeric_value is not None:
            grouped[group_value].append((row, numeric_value))
    if not grouped:
        return None
    averages = {
        group: sum((value for _row, value in values), Decimal(0)) / len(values)
        for group, values in grouped.items()
    }
    maximum = max(averages.values())
    winning_groups = sorted(group for group, average in averages.items() if average == maximum)
    evidence_rows = tuple(row for group in winning_groups for row, _value in grouped[group])
    lines = [
        "決定的な表フィルター・集計結果",
        f"対象原本: {evidence_rows[0].relative_path}",
        f"条件: {_format_conditions(operation.conditions)}",
        f"集計: {operation.group_column}ごとの{operation.average_column}平均",
        f"平均が最も高い{operation.group_column}: {', '.join(winning_groups)}",
        f"最大平均: {_format_decimal(maximum)}",
    ]
    deterministic_answer = "、".join(winning_groups)
    lines.append(f"最終回答: {deterministic_answer}")
    return _structured_result(
        evidence_rows[0].relative_path,
        tuple(
            (row, _decimal_value(row.values.get(operation.average_column)) or Decimal(0))
            for row in evidence_rows
        ),
        lines,
        operation="grouped_average_argmax",
        deterministic_answer=deterministic_answer,
        output_contract=operation.output_contract,
    )


def _timeline_duration_result(
    query: str,
    rows: tuple[StructuredTableRow, ...],
    *,
    alias_expansions: tuple[tuple[str, str], ...],
) -> _StructuredResult | None:
    if not any(marker in query for marker in ("日数", "何日")):
        return None
    dated_rows = tuple(
        dated_row
        for alias, formal_name in alias_expansions
        if (dated_row := _best_dated_row(query, alias, formal_name, rows)) is not None
    )
    unique_events: list[_DatedRow] = []
    seen_dates: set[tuple[str, datetime]] = set()
    for dated_row in dated_rows:
        key = (dated_row.formal_name, dated_row.occurred_at)
        if key not in seen_dates:
            seen_dates.add(key)
            unique_events.append(dated_row)
    if len(unique_events) != 2:
        return None

    first, second = unique_events
    if second.occurred_at < first.occurred_at:
        first, second = second, first
    elapsed_days = (second.occurred_at.date() - first.occurred_at.date()).days
    inclusive = any(marker in query for marker in ("1日目", "当日を1日"))
    day_count = elapsed_days + int(inclusive)
    first_date = first.occurred_at.date().isoformat()
    second_date = second.occurred_at.date().isoformat()
    lines = [
        "決定的な日程表の日数計算結果",
        f"開始イベント: {first.alias} ({first.formal_name}) = {first_date}",
        f"終了イベント: {second.alias} ({second.formal_name}) = {second_date}",
        f"数え方: {'開始当日を1日目に含める' if inclusive else '日付差'}",
        f"日数: {day_count}日",
        f"最終回答: {day_count}日",
    ]
    evidence_rows = ((first.row, Decimal(0)), (second.row, Decimal(0)))
    return _structured_result(
        first.row.relative_path,
        evidence_rows,
        lines,
        operation="timeline_day_difference",
        deterministic_answer=f"{day_count}日",
        output_contract=QueryOutputContract(
            requested_fields=("日数",),
            response_shape="scalar",
            requires_complete_list=False,
        ),
    )


def _best_dated_row(
    query: str,
    alias: str,
    formal_name: str,
    rows: tuple[StructuredTableRow, ...],
) -> _DatedRow | None:
    candidates: list[_DatedRow] = []
    term_variants = _event_term_variants(formal_name)
    event_intent = "実施" in query
    for row in rows:
        date_value = _row_date(row)
        if date_value is None:
            continue
        score = _event_row_score(row, term_variants, event_intent=event_intent)
        if score <= 0:
            continue
        candidates.append(
            _DatedRow(
                alias=alias,
                formal_name=formal_name,
                row=row,
                occurred_at=date_value,
                match_score=score,
            )
        )
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda item: (
            -item.match_score,
            item.occurred_at,
            item.row.relative_path.casefold(),
            item.row.row_number,
        ),
    )[0]


def _event_term_variants(formal_name: str) -> tuple[str, ...]:
    variants = {compact_text(formal_name)}
    for suffix in ("報告書", "資料", "書", "会"):
        if formal_name.endswith(suffix):
            stripped = formal_name[: -len(suffix)]
            if len(compact_text(stripped)) >= 2:
                variants.add(compact_text(stripped))
    return tuple(sorted(variants, key=lambda item: (-len(item), item)))


def _event_row_score(
    row: StructuredTableRow,
    term_variants: tuple[str, ...],
    *,
    event_intent: bool,
) -> int:
    score = 0
    column_weights = {
        "関連会議": 8,
        "タスク名": 6,
        "タスク詳細": 4,
        "成果物": 2,
    }
    for column, value in row.values.items():
        compact_value = compact_text(value)
        if not any(term in compact_value for term in term_variants):
            continue
        score = max(score, column_weights.get(column, 1))
        if event_intent and any(marker in value for marker in ("会", "実施")):
            score += 3
    return score


def _row_date(row: StructuredTableRow) -> datetime | None:
    for column_name in ("開始日", "実施日", "開催日", "日付", "終了日"):
        value = row.values.get(column_name)
        if value is None:
            continue
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            continue
    return None


def _pivot_grouped_argmax_result(
    query: str,
    records: tuple[LexicalRecord, ...],
    rows: tuple[StructuredTableRow, ...],
) -> _StructuredResult | None:
    operation = _parse_pivot_operation(query, records)
    if operation is None:
        return None
    source_rows = tuple(
        row
        for row in rows
        if row.relative_path == operation.relative_path and row.sheet_name == operation.source_sheet
    )
    grouped: dict[tuple[str, ...], list[tuple[StructuredTableRow, Decimal]]] = defaultdict(list)
    for row in source_rows:
        group_key = tuple(row.values.get(field, "") for field in operation.row_fields)
        value = _decimal_value(row.values.get(operation.data_field))
        if any(item == "" for item in group_key) or value is None:
            continue
        grouped[group_key].append((row, value))
    if not grouped:
        return None

    averages = {
        group_key: sum((value for _row, value in values), Decimal(0)) / len(values)
        for group_key, values in grouped.items()
    }
    maximum = max(averages.values())
    winning_keys = sorted(
        group_key for group_key, average in averages.items() if average == maximum
    )
    evidence_rows = tuple(row for group_key in winning_keys for row, _value in grouped[group_key])
    conditions = tuple(
        "、".join(
            f"{field}={value}" for field, value in zip(operation.row_fields, group_key, strict=True)
        )
        for group_key in winning_keys
    )
    lines = [
        "Pivot定義に基づく決定的な元表集計結果",
        f"対象原本: {operation.relative_path}",
        f"元シート: {operation.source_sheet}",
        f"行フィールド: {', '.join(operation.row_fields)}",
        f"値フィールド: {operation.data_field_label}",
        f"抽出条件: {' / '.join(conditions)}",
        f"最大平均: {_format_decimal(maximum)}",
    ]
    # 条件だけでは、どの集計値を最大化した結果かを最終回答から追跡できない。
    deterministic_answer = " / ".join(
        f"{condition}で抽出されたデータに対する{operation.data_field_label}"
        for condition in conditions
    )
    lines.append(f"最終回答: {deterministic_answer}")
    return _structured_result(
        operation.relative_path,
        tuple(
            (row, _decimal_value(row.values.get(operation.data_field)) or Decimal(0))
            for row in evidence_rows
        ),
        lines,
        operation="xlsx_pivot_grouped_average_argmax",
        deterministic_answer=deterministic_answer,
        output_contract=QueryOutputContract(
            requested_fields=(*operation.row_fields, operation.data_field),
            response_shape="list" if len(winning_keys) > 1 else "scalar",
            requires_complete_list=True,
        ),
    )


def _parse_pivot_operation(
    query: str,
    records: tuple[LexicalRecord, ...],
) -> _PivotOperation | None:
    if not any(marker in query for marker in ("Pivot", "ピボット")):
        return None
    if not any(marker in query for marker in ("最も高", "最大")):
        return None
    for record in records:
        pivot_tables = record.metadata.get("pivot_tables")
        if not isinstance(pivot_tables, list):
            continue
        for pivot_value in pivot_tables:
            if not isinstance(pivot_value, dict):
                continue
            source_sheet = _metadata_string(pivot_value.get("source_sheet"))
            row_fields = _pivot_field_names(pivot_value.get("row_fields"))
            data_field = _matching_pivot_data_field(query, pivot_value.get("data_fields"))
            if source_sheet is None or not row_fields or data_field is None:
                continue
            field_name, field_label = data_field
            return _PivotOperation(
                relative_path=record.relative_path,
                source_sheet=source_sheet,
                row_fields=row_fields,
                data_field=field_name,
                data_field_label=field_label,
            )
    return None


def _pivot_field_names(value: JsonValue | None) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    names: list[str] = []
    for field in value:
        if not isinstance(field, dict):
            return ()
        name = _metadata_string(field.get("field_name"))
        if name is None:
            return ()
        names.append(name)
    return tuple(names)


def _matching_pivot_data_field(
    query: str,
    value: JsonValue | None,
) -> tuple[str, str] | None:
    if not isinstance(value, list):
        return None
    compact_query = compact_text(query)
    matches: list[tuple[str, str]] = []
    for field in value:
        if not isinstance(field, dict):
            continue
        field_name = _metadata_string(field.get("field_name"))
        label = _metadata_string(field.get("name"))
        subtotal = _metadata_string(field.get("subtotal"))
        if field_name is None or label is None or subtotal != "average":
            continue
        query_names = column_query_names(field_name)
        if any(compact_text(name) in compact_query for name in query_names):
            matches.append((field_name, label))
    return matches[0] if len(matches) == 1 else None


def _metadata_query_result(
    query: str,
    records: tuple[LexicalRecord, ...],
) -> _StructuredResult | None:
    if "フィルター" in query:
        for record in records:
            auto_filter = record.metadata.get("auto_filter")
            if isinstance(auto_filter, dict) and auto_filter:
                text = "決定的に抽出したXLSXフィルター情報\n" + _format_metadata(auto_filter)
                return _StructuredResult(
                    relative_path=record.relative_path,
                    locator=record.locator or "workbook",
                    text=text,
                    metadata={"deterministic_operation": "xlsx_auto_filter"},
                )
    if "Pivot" in query or "ピボット" in query:
        for record in records:
            pivot_tables = record.metadata.get("pivot_tables")
            if isinstance(pivot_tables, list) and pivot_tables:
                text = "決定的に抽出したXLSX Pivot情報\n" + _format_metadata(pivot_tables)
                return _StructuredResult(
                    relative_path=record.relative_path,
                    locator=record.locator or "workbook",
                    text=text,
                    metadata={"deterministic_operation": "xlsx_pivot_metadata"},
                )
    return None


def _matches_conditions(
    row: StructuredTableRow,
    conditions: tuple[QueryCondition, ...],
) -> bool:
    for condition in conditions:
        actual = row.values.get(condition.column)
        if actual is None:
            return False
        if condition.operator == "eq" and compact_text(actual) != compact_text(condition.value):
            return False
        if condition.operator == "gt":
            actual_number = _decimal_value(actual)
            expected_number = _decimal_value(condition.value)
            if actual_number is None or expected_number is None or actual_number <= expected_number:
                return False
    return True


def _decimal_value(value: str | None) -> Decimal | None:
    if value is None:
        return None
    normalized = value.strip().replace(",", "")
    try:
        return Decimal(normalized)
    except InvalidOperation:
        return None


def _format_decimal(value: Decimal) -> str:
    normalized = value.normalize()
    return format(normalized, "f")


def _format_conditions(conditions: tuple[QueryCondition, ...]) -> str:
    if not conditions:
        return "なし"
    symbols = {"eq": "=", "gt": ">"}
    return "、".join(
        f"{condition.column}{symbols[condition.operator]}{condition.value}"
        for condition in conditions
    )


def _structured_result(
    relative_path: str,
    numeric_rows: tuple[tuple[StructuredTableRow, Decimal], ...],
    lines: list[str],
    *,
    operation: str,
    deterministic_answer: str | None = None,
    output_contract: QueryOutputContract | None = None,
) -> _StructuredResult:
    locators = tuple(dict.fromkeys(row.locator for row, _value in numeric_rows))
    source_row_ids = tuple(dict.fromkeys(row.identity for row, _value in numeric_rows))
    lines.append(f"根拠位置: {', '.join(locators[:20])}")
    metadata: dict[str, JsonValue] = {
        "deterministic_operation": operation,
        "source_locators": cast(JsonValue, list(locators)),
        "source_row_ids": cast(JsonValue, list(source_row_ids)),
    }
    if deterministic_answer is not None:
        metadata["deterministic_answer"] = deterministic_answer
    if output_contract is not None:
        metadata["output_contract"] = output_contract.to_metadata()
    return _StructuredResult(
        relative_path=relative_path,
        locator=locators[0],
        text="\n".join(lines),
        metadata=metadata,
    )


def _result_to_search_result(result: _StructuredResult) -> SearchResult:
    chunk_id = synthetic_chunk_id(
        STRUCTURED_DATA_CHANNEL,
        result.relative_path,
        result.locator,
        result.text,
    )
    return SearchResult(
        rank=1,
        chunk_id=chunk_id,
        relative_path=result.relative_path,
        locator=result.locator,
        parser_name="deterministic_table",
        unit_type="structured_query_result",
        score=1.0,
        channel_ranks={STRUCTURED_DATA_CHANNEL: 1},
        text=result.text,
        metadata=result.metadata,
    )


def _metadata_string(value: JsonValue | None) -> str | None:
    return value if isinstance(value, str) else None


def _metadata_int(value: JsonValue | None) -> int | None:
    return value if type(value) is int else None


def _metadata_string_list(value: JsonValue | None) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(cast(list[str], value))
    return None


def _format_metadata(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True)
