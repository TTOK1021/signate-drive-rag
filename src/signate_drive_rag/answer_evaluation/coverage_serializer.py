"""コーパス正解根拠監査をJSON・JSONL・Markdownへ保存する。"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from signate_drive_rag.answer_evaluation.coverage_models import (
    CorpusCoverageItem,
    CorpusCoverageResult,
)

SUMMARY_FILE_NAME = "summary.json"
QUESTION_COVERAGE_FILE_NAME = "question_coverage.jsonl"
REPORT_FILE_NAME = "report.md"


def save_corpus_coverage_result(
    result: CorpusCoverageResult,
    output_dir: Path,
    *,
    overwrite: bool,
) -> None:
    """監査成果物を一時ディレクトリ経由で保存する。"""
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"出力先が既に存在します: {output_dir}")
    temporary_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        _write_json(
            temporary_dir / SUMMARY_FILE_NAME,
            {"summary": asdict(result.summary), "settings": result.settings},
        )
        _write_jsonl(
            temporary_dir / QUESTION_COVERAGE_FILE_NAME,
            (asdict(item) for item in result.items),
        )
        (temporary_dir / REPORT_FILE_NAME).write_text(
            _build_report(result),
            encoding="utf-8",
            newline="\n",
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temporary_dir.replace(output_dir)
    except Exception:
        # 一部だけ更新された監査結果を比較対象にしないため、作成途中の成果物を破棄する。
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _build_report(result: CorpusCoverageResult) -> str:
    summary = result.summary
    lines = [
        "# コーパス正解根拠監査",
        "",
        "## 集計",
        "",
        f"- 質問数: {summary.question_count}",
        f"- 単一チャンクに直接保存: {summary.direct_chunk_count}",
        f"- 同一原本内に分散保存: {summary.same_document_count}",
        f"- 複数原本に分散保存: {summary.distributed_documents_count}",
        f"- 一部だけ保存: {summary.partial_evidence_count}",
        f"- 決定的な導出が必要: {summary.derivation_required_count}",
        f"- 視覚関係の抽出が必要: {summary.visual_relation_required_count}",
        f"- 正解表現を未検出: {summary.not_found_count}",
        f"- 質問と原本パスが一致する直接根拠: {summary.source_aligned_direct_count}",
        "",
        "## 質問別",
        "",
        "| index | status | doc | chunk | path一致 | 推奨処理 |",
        "|---:|---|---:|---:|:---:|---|",
    ]
    for item in result.items:
        lines.append(_item_row(item))
    lines.extend(
        [
            "",
            "## 判定上の注意",
            "",
            "正解文字列の存在は回答可能性の必要条件であり、十分条件ではありません。数値が別資料に偶然存在する場合を見分けるため、question_coverage.jsonlにはパス一致スコアと原本位置を保存しています。",
            "",
        ]
    )
    return "\n".join(lines)


def _item_row(item: CorpusCoverageItem) -> str:
    capability = item.recommended_capability or "-"
    aligned = "yes" if item.source_aligned_direct_hit else "no"
    return (
        f"| {item.index} | {item.status} | {item.maximum_document_coverage:.2f} | "
        f"{item.maximum_chunk_coverage:.2f} | {aligned} | {capability} |"
    )
