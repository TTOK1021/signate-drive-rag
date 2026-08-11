"""Python ASTから安全に確定できる条件回答を生成する。"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.query_planner import CodeConditionQueryPlan, QueryPlanner
from signate_drive_rag.retrieval.source_catalog import (
    SourceCatalog,
    SourceResolution,
    synthetic_chunk_id,
)

CODE_ANALYSIS_CHANNEL = "code_analysis"


@dataclass(frozen=True, slots=True)
class _ConditionSolution:
    """単一値へ解けるPython真偽条件。"""

    value: str
    expression: str
    compared_identifier: str
    related_identifiers: frozenset[str]
    line_number: int


class PythonCodeQueryEngine:
    """質問で指定されたPython条件をASTで決定的に解析する。"""

    def __init__(self, source_catalog: SourceCatalog) -> None:
        self._source_catalog = source_catalog
        self._query_planner = QueryPlanner()

    def search(
        self,
        query: str,
        *,
        resolution: SourceResolution,
    ) -> tuple[SearchResult, ...]:
        """一意に解ける真偽条件がある場合だけ合成根拠を返す。"""
        plan = self._query_planner.plan_code_condition(query)
        if plan is None or not resolution.primary_paths:
            return ()

        findings: list[tuple[str, _ConditionSolution]] = []
        for path in resolution.primary_paths:
            if PurePosixPath(path).suffix.casefold() != ".py":
                continue
            records = self._source_catalog.records_for_paths((path,))
            source = _reconstruct_source(records)
            solution = _solve_source_condition(source, plan)
            if solution is not None and (
                plan.requested_identifier is None
                or plan.requested_identifier in solution.related_identifiers
            ):
                findings.append((path, solution))

        # 複数原本の同名識別子は意味が異なり得るため、推測で先頭を選ばない。
        if len(findings) != 1:
            return ()
        relative_path, solution = findings[0]
        return (_to_search_result(relative_path, solution, plan),)


def _reconstruct_source(records: tuple[LexicalRecord, ...]) -> str:
    segments: list[tuple[int, int, str, int]] = []
    for record in records:
        start = _metadata_int(record.metadata.get("start_character"))
        end = _metadata_int(record.metadata.get("end_character"))
        if start is None or end is None or end < start:
            continue
        segments.append((start, end, record.text, record.record_index))
    if not segments:
        return "\n".join(record.text for record in records)

    assembled = ""
    assembled_end = 0
    for start, end, text, _record_index in sorted(segments):
        if start >= assembled_end:
            assembled += text
        else:
            overlap = assembled_end - start
            if overlap < len(text):
                assembled += text[overlap:]
        assembled_end = max(assembled_end, end)
    return assembled


def _solve_source_condition(
    source: str,
    plan: CodeConditionQueryPlan,
) -> _ConditionSolution | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # 分割途中の不完全なコードは誤って補完せず、決定的解析の対象外とする。
        return None

    identifier_dependencies = _identifier_dependencies(tree)
    solutions: list[_ConditionSolution] = []
    for node in ast.walk(tree):
        expression: ast.expr | None = None
        if isinstance(node, ast.keyword) and node.arg == plan.target_identifier:
            expression = node.value
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id == plan.target_identifier
                for target in targets
            ):
                expression = node.value
        if expression is None:
            continue
        solution = _solve_boolean_expression(expression, plan.expected_value)
        if solution is not None:
            solutions.append(
                _ConditionSolution(
                    value=solution.value,
                    expression=solution.expression,
                    compared_identifier=solution.compared_identifier,
                    related_identifiers=_related_identifiers(
                        solution.compared_identifier,
                        identifier_dependencies,
                    ),
                    line_number=solution.line_number,
                )
            )

    unique = {
        (solution.value, solution.expression, solution.compared_identifier): solution
        for solution in solutions
    }
    return next(iter(unique.values())) if len(unique) == 1 else None


def _solve_boolean_expression(
    expression: ast.expr,
    expected_value: bool,
) -> _ConditionSolution | None:
    if not isinstance(expression, ast.Compare) or len(expression.ops) != 1:
        return None
    if len(expression.comparators) != 1:
        return None

    left = expression.left
    right = expression.comparators[0]
    if isinstance(left, ast.Name) and isinstance(right, ast.Constant):
        identifier = left.id
        constant = right.value
    elif isinstance(left, ast.Constant) and isinstance(right, ast.Name):
        identifier = right.id
        constant = left.value
    else:
        return None
    if not isinstance(constant, (str, int, float, bool)):
        return None

    operator = expression.ops[0]
    if isinstance(operator, (ast.Is, ast.IsNot)) and not isinstance(constant, bool):
        return None
    is_single_value_condition = (isinstance(operator, (ast.Eq, ast.Is)) and expected_value) or (
        isinstance(operator, (ast.NotEq, ast.IsNot)) and not expected_value
    )
    if not is_single_value_condition:
        return None
    return _ConditionSolution(
        value=str(constant),
        expression=ast.unparse(expression),
        compared_identifier=identifier,
        related_identifiers=frozenset({identifier}),
        line_number=expression.lineno,
    )


def _identifier_dependencies(tree: ast.AST) -> dict[str, frozenset[str]]:
    dependencies: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        target_names = tuple(target.id for target in targets if isinstance(target, ast.Name))
        if not target_names or node.value is None:
            continue
        referenced_names = {
            child.id for child in ast.walk(node.value) if isinstance(child, ast.Name)
        }
        for target_name in target_names:
            dependencies.setdefault(target_name, set()).update(referenced_names)
    return {identifier: frozenset(references) for identifier, references in dependencies.items()}


def _related_identifiers(
    identifier: str,
    dependencies: dict[str, frozenset[str]],
) -> frozenset[str]:
    related = {identifier}
    pending = [identifier]
    while pending:
        current = pending.pop()
        for candidate in dependencies.get(current, frozenset()):
            if candidate in related:
                continue
            related.add(candidate)
            pending.append(candidate)
    return frozenset(related)


def _to_search_result(
    relative_path: str,
    solution: _ConditionSolution,
    plan: CodeConditionQueryPlan,
) -> SearchResult:
    expected_label = "True" if plan.expected_value else "False"
    locator = f"line:{solution.line_number}"
    text = "\n".join(
        (
            "決定的なPython条件解析結果",
            f"対象原本: {relative_path}",
            f"対象引数・変数: {plan.target_identifier}",
            f"条件式: {solution.expression}",
            f"{expected_label}になる値: {solution.value}",
            f"最終回答: {solution.value}",
        )
    )
    metadata: dict[str, JsonValue] = {
        "deterministic_operation": "python_ast_boolean_condition",
        "deterministic_answer": solution.value,
        "output_contract": plan.output_contract.to_metadata(),
        "condition_expression": solution.expression,
        "compared_identifier": solution.compared_identifier,
        "related_identifiers": cast(JsonValue, sorted(solution.related_identifiers)),
        "source_locators": cast(JsonValue, [locator]),
    }
    return SearchResult(
        rank=1,
        chunk_id=synthetic_chunk_id(CODE_ANALYSIS_CHANNEL, relative_path, locator, text),
        relative_path=relative_path,
        locator=locator,
        parser_name="python_ast",
        unit_type="code_condition_result",
        score=1.0,
        channel_ranks={CODE_ANALYSIS_CHANNEL: 1},
        text=text,
        metadata=metadata,
    )


def _metadata_int(value: JsonValue | None) -> int | None:
    return value if type(value) is int else None
