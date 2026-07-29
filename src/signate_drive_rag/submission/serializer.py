"""コンペ提出CSV・zipと監査成果物を保存する。"""

from __future__ import annotations

import csv
import json
import re
import shutil
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.submission.models import SubmissionItem, SubmissionResult

PREDICTIONS_FILE_NAME = "predictions.csv"
_ZIP_FILE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+\.zip$")


class SubmissionOutputError(ValueError):
    """コンペ提出成果物を安全に保存できない場合の例外。"""


def save_submission_result(
    result: SubmissionResult,
    *,
    output_csv: Path,
    zip_output: Path,
    run_dir: Path,
    manifest: dict[str, JsonValue],
    overwrite: bool,
) -> None:
    """提出CSV・zipと監査用3成果物を決定的な順序で保存する。"""
    _validate_output_paths(output_csv, zip_output, run_dir)
    _ensure_outputs_available(output_csv, zip_output, run_dir, overwrite=overwrite)
    _write_predictions_atomic(output_csv, result)
    _write_zip_atomic(zip_output, output_csv)
    _write_run_artifacts_atomic(run_dir, result, manifest=manifest, overwrite=overwrite)


def _validate_output_paths(output_csv: Path, zip_output: Path, run_dir: Path) -> None:
    if output_csv.name != PREDICTIONS_FILE_NAME:
        raise SubmissionOutputError("提出CSVのファイル名はpredictions.csvにしてください。")
    if _ZIP_FILE_NAME_PATTERN.fullmatch(zip_output.name) is None:
        raise SubmissionOutputError(
            "提出zip名には英数字、アンダースコア、ハイフンだけを使用してください。"
        )
    if run_dir.name in {"", ".", ".."}:
        raise SubmissionOutputError("run_dirには専用ディレクトリを指定してください。")


def _ensure_outputs_available(
    output_csv: Path,
    zip_output: Path,
    run_dir: Path,
    *,
    overwrite: bool,
) -> None:
    if overwrite:
        return
    for path in (output_csv, zip_output, run_dir):
        if path.exists():
            raise SubmissionOutputError(f"出力先が既に存在します: {path}")


def _write_predictions_atomic(path: Path, result: SubmissionResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file, lineterminator="\n")
            for item in result.items:
                writer.writerow([item.index, item.answer])
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_zip_atomic(zip_path: Path, predictions_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = zip_path.with_name(f"{zip_path.name}.tmp")
    try:
        with zipfile.ZipFile(
            temporary_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            archive.write(predictions_path, arcname=PREDICTIONS_FILE_NAME)
        temporary_path.replace(zip_path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_run_artifacts_atomic(
    run_dir: Path,
    result: SubmissionResult,
    *,
    manifest: dict[str, JsonValue],
    overwrite: bool,
) -> None:
    temporary_dir = run_dir.with_name(f"{run_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        _write_json(temporary_dir / "manifest.json", manifest)
        _write_json(temporary_dir / "summary.json", asdict(result.summary))
        with (temporary_dir / "answers.jsonl").open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as output_file:
            for item in result.items:
                output_file.write(
                    json.dumps(
                        _submission_item_record(item),
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
        if run_dir.exists():
            if not overwrite:
                raise SubmissionOutputError(f"出力先が既に存在します: {run_dir}")
            shutil.rmtree(run_dir)
        temporary_dir.replace(run_dir)
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def _submission_item_record(item: SubmissionItem) -> dict[str, Any]:
    rag_answer = item.rag_answer
    return {
        "index": item.index,
        "question": item.question,
        "answer": item.answer,
        "answer_token_upper_bound": item.answer_token_upper_bound,
        "was_truncated": item.was_truncated,
        "used_fallback": item.used_fallback,
        "error_type": item.error_type,
        "error_message": item.error_message,
        "evidence_assessment": (
            None if rag_answer is None else asdict(rag_answer.evidence_assessment)
        ),
        "answer_verification": (
            None
            if rag_answer is None or rag_answer.answer_verification is None
            else asdict(rag_answer.answer_verification)
        ),
        "generation": (
            None
            if rag_answer is None
            else {
                "succeeded": rag_answer.generation_succeeded,
                "model": rag_answer.generation_model,
                "finish_reason": rag_answer.finish_reason,
                "issues": [asdict(issue) for issue in rag_answer.issues],
                "token_usage": asdict(rag_answer.usage),
                "timing": asdict(rag_answer.timing),
            }
        ),
        "citations": (
            [] if rag_answer is None else [asdict(citation) for citation in rag_answer.citations]
        ),
        "selected_contexts": (
            []
            if rag_answer is None
            else [
                {
                    "source_id": context.source_id,
                    "rank": context.rank,
                    "chunk_id": context.chunk_id,
                    "relative_path": context.relative_path,
                    "locator": context.locator,
                    "unit_type": context.unit_type,
                    "parser_name": context.parser_name,
                    "retrieval_score": context.retrieval_score,
                    "channel_ranks": dict(sorted(context.channel_ranks.items())),
                    "text": context.text,
                    "metadata": context.metadata,
                    "token_count": context.token_count,
                }
                for context in rag_answer.selected_contexts
            ]
        ),
    }


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
