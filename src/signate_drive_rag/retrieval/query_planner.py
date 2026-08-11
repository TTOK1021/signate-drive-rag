"""質問から決定的に実行できる操作と回答形式を計画する。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.source_hints import compact_text

_EXACT_VALUE_END = r"(?=、|,|かつ|で抽出|に該当|の中で|の女性|の男性|$)"
_JAPANESE_VALUE_END = r"(?=かつ|、|,|で|のデータ|$)"
_COLUMN_QUERY_ALIASES = {
    "age": ("年齢",),
    "gender": ("性別",),
    "monthlyincome": ("月収", "平均月収"),
}
_IDENTIFIER_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_BOOLEAN_CONDITION_PATTERN = re.compile(
    rf"(?P<target>{_IDENTIFIER_PATTERN})\s*が\s*(?P<value>true|false)\s*(?:に)?なる",
    flags=re.IGNORECASE,
)
_REQUESTED_IDENTIFIER_PATTERN = re.compile(
    rf"(?P<identifier>{_IDENTIFIER_PATTERN})\s*は\s*(?:何|どれ)",
    flags=re.IGNORECASE,
)

TableOperation = Literal["average", "grouped_average_argmax", "nearest_to_average"]
ResponseShape = Literal["scalar", "list"]


@dataclass(frozen=True, slots=True)
class QueryCondition:
    """表の1列へ適用する安全な比較条件。"""

    column: str
    operator: Literal["eq", "gt"]
    value: str


@dataclass(frozen=True, slots=True)
class QueryOutputContract:
    """質問が最終回答へ要求する項目と形。"""

    requested_fields: tuple[str, ...]
    response_shape: ResponseShape
    requires_complete_list: bool
    include_intermediate_values: bool = False

    def to_metadata(self) -> dict[str, JsonValue]:
        """検索結果へ保存できるJSON互換表現を返す。"""
        return {
            "requested_fields": list(self.requested_fields),
            "response_shape": self.response_shape,
            "requires_complete_list": self.requires_complete_list,
            "include_intermediate_values": self.include_intermediate_values,
        }


@dataclass(frozen=True, slots=True)
class TableQueryPlan:
    """表に対して決定的に実行するフィルター・集計計画。"""

    operation: TableOperation
    conditions: tuple[QueryCondition, ...]
    average_column: str
    group_column: str | None
    nearest_id_column: str | None
    round_to_integer: bool
    output_contract: QueryOutputContract


@dataclass(frozen=True, slots=True)
class TableLookupPlan:
    """表に対して決定的に実行するカテゴリ条件と出力列の計画。"""

    conditions: tuple[QueryCondition, ...]
    output_column: str
    output_contract: QueryOutputContract


@dataclass(frozen=True, slots=True)
class CodeConditionQueryPlan:
    """Pythonの真偽条件から値を求める質問計画。"""

    target_identifier: str
    expected_value: bool
    requested_identifier: str | None
    output_contract: QueryOutputContract


class QueryPlanner:
    """質問表現を、対応範囲が明確な決定的操作へ変換する。"""

    def plan_table(
        self,
        query: str,
        headers: tuple[str, ...],
    ) -> TableQueryPlan | None:
        """列名を根拠に安全に解釈できる表集計だけを計画する。"""
        average_column = _column_before_average(query, headers)
        if average_column is None:
            return None

        conditions = list(_parse_conditions(query, headers))
        gender_column = _resolve_column("Gender", headers)
        if "女性" in query and gender_column is not None:
            conditions.append(QueryCondition(gender_column, "eq", "Female"))
        if "男性" in query and gender_column is not None:
            conditions.append(QueryCondition(gender_column, "eq", "Male"))

        group_column = _column_after_marker(query, headers, r"平均(?:値)?が最も高い")
        nearest_id_column = _column_after_marker(query, headers, r"最も近い(?:年齢|値)の")
        if group_column is not None:
            operation: TableOperation = "grouped_average_argmax"
            output_field = group_column
            response_shape: ResponseShape = "scalar"
        elif nearest_id_column is not None:
            operation = "nearest_to_average"
            output_field = nearest_id_column
            response_shape = "list"
        else:
            operation = "average"
            output_field = average_column
            response_shape = "scalar"

        return TableQueryPlan(
            operation=operation,
            conditions=tuple(_unique_conditions(conditions)),
            average_column=average_column,
            group_column=group_column,
            nearest_id_column=nearest_id_column,
            round_to_integer="四捨五入" in query,
            output_contract=QueryOutputContract(
                requested_fields=(output_field,),
                response_shape=response_shape,
                requires_complete_list=(
                    response_shape == "list"
                    and any(marker in query for marker in ("すべて", "全て"))
                ),
            ),
        )

    def plan_code_condition(self, query: str) -> CodeConditionQueryPlan | None:
        """識別子の真偽条件を尋ねる質問だけをコード解析対象にする。"""
        match = _BOOLEAN_CONDITION_PATTERN.search(query)
        if match is None:
            return None
        requested_match = _REQUESTED_IDENTIFIER_PATTERN.search(query)
        requested_identifier = (
            None if requested_match is None else requested_match.group("identifier")
        )
        return CodeConditionQueryPlan(
            target_identifier=match.group("target"),
            expected_value=match.group("value").casefold() == "true",
            requested_identifier=requested_identifier,
            output_contract=QueryOutputContract(
                requested_fields=(requested_identifier or match.group("target"),),
                response_shape="scalar",
                requires_complete_list=False,
            ),
        )

    def plan_table_lookup(
        self,
        query: str,
        headers: tuple[str, ...],
    ) -> TableLookupPlan | None:
        """列名と一致条件が明示されたカテゴリ行検索だけを計画する。"""
        output_column = _output_column_for_lookup(query, headers)
        if output_column is None:
            return None
        conditions = tuple(
            condition
            for header in headers
            if header != output_column
            if (condition := _categorical_lookup_condition(query, header)) is not None
        )
        if not conditions:
            return None
        requires_complete_list = any(marker in query for marker in ("すべて", "全て"))
        return TableLookupPlan(
            conditions=conditions,
            output_column=output_column,
            output_contract=QueryOutputContract(
                requested_fields=(output_column,),
                response_shape="list" if requires_complete_list else "scalar",
                requires_complete_list=requires_complete_list,
            ),
        )


def _parse_conditions(
    query: str,
    headers: tuple[str, ...],
) -> tuple[QueryCondition, ...]:
    conditions: list[QueryCondition] = []
    column_patterns = tuple(
        _column_query_pattern(query_name)
        for header in headers
        for query_name in _column_query_names(header)
    )
    column_transition_end = rf"(?=の(?:{'|'.join(column_patterns)})の平均)"
    for header in headers:
        for query_name in _column_query_names(header):
            column_pattern = _column_query_pattern(query_name)
            greater_match = re.search(
                rf"{column_pattern}が(?P<value>-?[\d,.]+)より大きい",
                query,
                flags=re.IGNORECASE,
            )
            if greater_match is not None:
                conditions.append(QueryCondition(header, "gt", greater_match.group("value")))
                break

            exact_match = re.search(
                rf"{column_pattern}\s*=\s*(?P<value>.+?)"
                rf"(?:{_EXACT_VALUE_END}|{column_transition_end})",
                query,
                flags=re.IGNORECASE,
            )
            japanese_match = re.search(
                rf"{column_pattern}が(?P<value>.+?)"
                rf"(?:{_JAPANESE_VALUE_END}|{column_transition_end})",
                query,
                flags=re.IGNORECASE,
            )
            match = exact_match or japanese_match
            if match is not None:
                conditions.append(QueryCondition(header, "eq", match.group("value").strip()))
                break
    return tuple(_unique_conditions(conditions))


def _column_before_average(query: str, headers: tuple[str, ...]) -> str | None:
    for header in headers:
        if any(
            re.search(
                rf"{_column_query_pattern(name)}の平均(?:値)?",
                query,
                flags=re.IGNORECASE,
            )
            is not None
            for name in _column_query_names(header)
        ):
            return header
    return None


def _output_column_for_lookup(query: str, headers: tuple[str, ...]) -> str | None:
    request_markers = ("をすべて挙げ", "を全て挙げ", "を挙げ", "を答え", "を教え")
    matches: list[tuple[int, int, str]] = []
    for header in headers:
        for name in _column_query_names(header):
            for marker in request_markers:
                match = re.search(
                    rf"{_column_query_pattern(name)}\s*{marker}",
                    query,
                    flags=re.IGNORECASE,
                )
                if match is not None:
                    matches.append((match.start(), len(compact_text(name)), header))
    if not matches:
        return None
    longest_match = max(length for _position, length, _header in matches)
    unique = tuple(
        dict.fromkeys(
            header for _position, length, header in sorted(matches) if length == longest_match
        )
    )
    return unique[0] if len(unique) == 1 else None


def _categorical_lookup_condition(query: str, header: str) -> QueryCondition | None:
    for name in _column_query_names(header):
        column_pattern = _column_query_pattern(name)
        suffix_match = re.search(
            rf"(?P<value>.+?){column_pattern}\s*に一致する",
            query,
            flags=re.IGNORECASE,
        )
        if suffix_match is not None:
            value = _last_query_clause(suffix_match.group("value"))
            if value:
                return QueryCondition(header, "eq", value)
        prefix_match = re.search(
            rf"{column_pattern}\s*(?:が|=)\s*(?P<value>.+?)\s*に一致する",
            query,
            flags=re.IGNORECASE,
        )
        if prefix_match is not None:
            value = _last_query_clause(prefix_match.group("value"))
            if value:
                return QueryCondition(header, "eq", value)
    return None


def _last_query_clause(value: str) -> str:
    clause = re.split(r"[、,]|において", value)[-1].strip()
    clause = clause.removeprefix("おいて").strip()
    return re.sub(
        r"^.*\.[A-Za-z0-9]{1,8}(?:内)?(?:で|の)",
        "",
        clause,
        flags=re.IGNORECASE,
    ).strip()


def _column_after_marker(
    query: str,
    headers: tuple[str, ...],
    marker_pattern: str,
) -> str | None:
    marker = re.search(marker_pattern, query, flags=re.IGNORECASE)
    if marker is None:
        return None
    suffix = query[marker.end() :]
    for header in headers:
        if any(
            re.match(
                rf"\s*{_column_query_pattern(name)}",
                suffix,
                flags=re.IGNORECASE,
            )
            is not None
            for name in _column_query_names(header)
        ):
            return header
    return None


def _column_query_names(header: str) -> tuple[str, ...]:
    aliases = _COLUMN_QUERY_ALIASES.get(compact_text(header), ())
    return (header, *aliases)


def _column_query_pattern(value: str) -> str:
    escaped = re.escape(value)
    if value.isascii():
        return rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
    return escaped


def _unique_conditions(conditions: list[QueryCondition]) -> list[QueryCondition]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[QueryCondition] = []
    for condition in conditions:
        key = (condition.column, condition.operator, compact_text(condition.value))
        if key not in seen:
            seen.add(key)
            unique.append(condition)
    return unique


def _resolve_column(value: str, headers: tuple[str, ...]) -> str | None:
    compact_value = compact_text(value)
    aliases = {"年齢": "age"}
    compact_value = aliases.get(value, compact_value)
    exact = [header for header in headers if compact_text(header) == compact_value]
    if exact:
        return exact[0]
    suffix = [header for header in headers if compact_text(header).endswith(compact_value)]
    return suffix[0] if len(suffix) == 1 else None


def column_query_names(header: str) -> tuple[str, ...]:
    """列名と質問で利用できる一般的な別名を返す。"""
    return _column_query_names(header)
