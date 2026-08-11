"""コンペ提出成果物保存のテスト。"""

import csv
import json
import zipfile
from pathlib import Path

from signate_drive_rag.submission import (
    SubmissionItem,
    SubmissionResult,
    SubmissionSummary,
    save_submission_result,
)


def test_save_submission_result_writes_headerless_csv_zip_and_audit_files(
    tmp_path: Path,
) -> None:
    """任意名の提出CSV・zipと監査成果物を決定的な形式で保存する。"""
    result = _submission_result()
    output_csv = tmp_path / "predictions-rerank-v4.csv"
    zip_output = tmp_path / "baseline_submission.zip"
    run_dir = tmp_path / "run"

    save_submission_result(
        result,
        output_csv=output_csv,
        zip_output=zip_output,
        run_dir=run_dir,
        manifest={"schema_version": 1, "retriever": "dense"},
        overwrite=False,
    )

    with output_csv.open("r", encoding="utf-8", newline="") as input_file:
        assert list(csv.reader(input_file)) == [["0", "回答0"], ["1", "回答1"]]
    with zipfile.ZipFile(zip_output) as archive:
        assert archive.namelist() == ["predictions.csv"]
        assert archive.read("predictions.csv").decode("utf-8") == output_csv.read_text(
            encoding="utf-8"
        )
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["question_count"] == 2
    records = [
        json.loads(line)
        for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["index"] for record in records] == [0, 1]
    assert not list(tmp_path.rglob("*.tmp"))


def _submission_result() -> SubmissionResult:
    items = tuple(
        SubmissionItem(
            index=index,
            question=f"質問{index}",
            answer=f"回答{index}",
            answer_token_upper_bound=2,
            was_truncated=False,
            used_fallback=False,
            rag_answer=None,
            error_type=None,
            error_message=None,
        )
        for index in range(2)
    )
    return SubmissionResult(
        items=items,
        summary=SubmissionSummary(
            question_count=2,
            generation_succeeded_count=2,
            generation_failed_count=0,
            fallback_answer_count=0,
            low_confidence_abstention_count=0,
            answer_verification_attempt_count=0,
            answer_verification_revised_count=0,
            truncated_answer_count=0,
            answers_with_citations=0,
            maximum_answer_token_upper_bound=2,
            elapsed_seconds=1.0,
        ),
    )
