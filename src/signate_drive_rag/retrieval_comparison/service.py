"""BM25とDenseの評価結果JSONLを比較する処理。"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval_comparison.models import (
    QueryRetrieverDiff,
    RetrieverComparisonResult,
    RetrieverComparisonSummary,
)

QUERY_RESULTS_FILE_NAME = "query_results.jsonl"


class RetrieverComparisonInputError(ValueError):
    """検索評価比較の入力が不正な場合の例外。"""


def compare_retriever_evaluations(
    *,
    baseline_dir: Path,
    candidate_dir: Path,
) -> RetrieverComparisonResult:
    """2つの評価結果をquery_idで対応付けて差分を作る。"""
    baseline_records = _load_query_results(baseline_dir / QUERY_RESULTS_FILE_NAME)
    candidate_records = _load_query_results(candidate_dir / QUERY_RESULTS_FILE_NAME)
    if set(baseline_records) != set(candidate_records):
        raise RetrieverComparisonInputError("比較対象のquery_id集合が一致しません。")

    diffs = tuple(
        _compare_query(baseline_records[query_id], candidate_records[query_id])
        for query_id in sorted(baseline_records)
    )
    summary = _build_summary(diffs)
    return RetrieverComparisonResult(summary=summary, query_diffs=diffs)


def _load_query_results(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise RetrieverComparisonInputError(f"query_results.jsonlが存在しません: {path}")
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if line.strip() == "":
                raise RetrieverComparisonInputError(f"{path}:{line_number}: 空行は使用できません。")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RetrieverComparisonInputError(
                    f"{path}:{line_number}: JSONオブジェクトが必要です。"
                )
            query_id = _require_str(value, "query_id", path, line_number)
            if query_id in records:
                raise RetrieverComparisonInputError(f"query_idが重複しています: {query_id}")
            records[query_id] = value
    return records


def _compare_query(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> QueryRetrieverDiff:
    query_id = _record_text(baseline, "query_id")
    query = _record_text(baseline, "query")
    query_type = _record_text(baseline, "query_type")
    bm25_results = _result_records(baseline)
    dense_results = _result_records(candidate)
    bm25_top_paths = tuple(_record_text(result, "relative_path") for result in bm25_results[:5])
    dense_top_paths = tuple(_record_text(result, "relative_path") for result in dense_results[:5])
    bm25_set = set(bm25_top_paths)
    dense_set = set(dense_top_paths)
    intersection = bm25_set & dense_set
    union = bm25_set | dense_set
    return QueryRetrieverDiff(
        query_id=query_id,
        query=query,
        query_type=query_type,
        bm25_top_paths=bm25_top_paths,
        dense_top_paths=dense_top_paths,
        top1_same=_first_or_none(bm25_top_paths) == _first_or_none(dense_top_paths),
        top5_overlap_count=len(intersection),
        top5_jaccard=0.0 if not union else len(intersection) / len(union),
        bm25_only_paths=tuple(sorted(bm25_set - dense_set)),
        dense_only_paths=tuple(sorted(dense_set - bm25_set)),
        bm25_top1=_top1_record(bm25_results),
        dense_top1=_top1_record(dense_results),
    )


def _build_summary(diffs: tuple[QueryRetrieverDiff, ...]) -> RetrieverComparisonSummary:
    top1_same_count = sum(1 for diff in diffs if diff.top1_same)
    overlap_counts = [diff.top5_overlap_count for diff in diffs]
    jaccards = [diff.top5_jaccard for diff in diffs]
    return RetrieverComparisonSummary(
        query_count=len(diffs),
        compared_queries=len(diffs),
        top1_same_count=top1_same_count,
        top1_same_rate=0.0 if not diffs else top1_same_count / len(diffs),
        mean_top5_overlap_count=0.0 if not overlap_counts else statistics.fmean(overlap_counts),
        mean_top5_jaccard=0.0 if not jaccards else statistics.fmean(jaccards),
    )


def _result_records(record: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    value = record.get("results")
    if not isinstance(value, list):
        raise RetrieverComparisonInputError("resultsは配列である必要があります。")
    results: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise RetrieverComparisonInputError("resultsの要素はJSONオブジェクトが必要です。")
        results.append(item)
    return tuple(results)


def _top1_record(results: tuple[dict[str, Any], ...]) -> dict[str, JsonValue] | None:
    if not results:
        return None
    top1 = results[0]
    return {
        "relative_path": _record_text(top1, "relative_path"),
        "locator": cast(JsonValue, top1.get("locator")),
        "suffix": _suffix_from_result(top1),
        "unit_type": _record_text(top1, "unit_type"),
        "score": float(top1.get("score", 0.0)),
    }


def _suffix_from_result(record: dict[str, Any]) -> str:
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        suffix = metadata.get("suffix")
        if isinstance(suffix, str):
            return suffix
    relative_path = _record_text(record, "relative_path")
    if "." not in relative_path:
        return ""
    return "." + relative_path.rsplit(".", 1)[1].lower()


def _require_str(record: dict[str, Any], field_name: str, path: Path, line_number: int) -> str:
    value = record.get(field_name)
    if not isinstance(value, str):
        raise RetrieverComparisonInputError(
            f"{path}:{line_number}: {field_name}は文字列が必要です。"
        )
    return value


def _record_text(record: dict[str, Any], field_name: str) -> str:
    value = record.get(field_name)
    return value if isinstance(value, str) else ""


def _first_or_none(values: tuple[str, ...]) -> str | None:
    return values[0] if values else None
