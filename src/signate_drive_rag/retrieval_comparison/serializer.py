"""検索評価比較結果をJSON/JSONL/Markdownへ保存する。"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from signate_drive_rag.retrieval_comparison.models import (
    QueryRetrieverDiff,
    RetrieverComparisonResult,
)

SUMMARY_FILE_NAME = "summary.json"
QUERY_DIFF_FILE_NAME = "query_diff.jsonl"
REPORT_FILE_NAME = "report.md"


def save_retriever_comparison(result: RetrieverComparisonResult, output_dir: Path) -> None:
    """比較結果を一時ファイル経由で保存する。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_dir / SUMMARY_FILE_NAME, asdict(result.summary))
    _write_jsonl_atomic(
        output_dir / QUERY_DIFF_FILE_NAME,
        (_query_diff_to_record(diff) for diff in result.query_diffs),
    )
    _write_text_atomic(output_dir / REPORT_FILE_NAME, _build_report(result))


def _query_diff_to_record(diff: QueryRetrieverDiff) -> dict[str, Any]:
    return {
        "query_id": diff.query_id,
        "query": diff.query,
        "query_type": diff.query_type,
        "bm25_top_paths": list(diff.bm25_top_paths),
        "dense_top_paths": list(diff.dense_top_paths),
        "top1_same": diff.top1_same,
        "top5_overlap_count": diff.top5_overlap_count,
        "top5_jaccard": diff.top5_jaccard,
        "bm25_only_paths": list(diff.bm25_only_paths),
        "dense_only_paths": list(diff.dense_only_paths),
        "bm25_top1": diff.bm25_top1,
        "dense_top1": diff.dense_top1,
    }


def _write_json_atomic(path: Path, record: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_jsonl_atomic(path: Path, records: Any) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output_file:
            for record in records:
                output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        temporary_path.write_text(text, encoding="utf-8", newline="\n")
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _build_report(result: RetrieverComparisonResult) -> str:
    summary = result.summary
    lines = [
        "# Retriever Comparison Report",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| queries | {summary.query_count} |",
        f"| top1 same | {summary.top1_same_count} |",
        f"| top1 same rate | {summary.top1_same_rate:.2%} |",
        f"| mean top5 overlap | {summary.mean_top5_overlap_count:.2f} |",
        f"| mean top5 jaccard | {summary.mean_top5_jaccard:.4f} |",
        "",
    ]
    return "\n".join(lines)
