"""提出回答評価Serializerのテスト。"""

import csv
import json
from pathlib import Path

from signate_drive_rag.answer_evaluation import (
    AnswerEvaluationService,
    PredictionAnswer,
    ReferenceAnswer,
    save_answer_evaluation,
)


def test_save_answer_evaluation_writes_stable_artifacts(tmp_path: Path) -> None:
    """評価6成果物を生成し、正常終了後に一時ファイルを残さない。"""
    result = AnswerEvaluationService().evaluate(
        (
            ReferenceAnswer(0, "質問0", "回答0"),
            ReferenceAnswer(1, "質問1", "回答1"),
        ),
        (
            PredictionAnswer(0, "回答0"),
            PredictionAnswer(1, "わかりません。"),
        ),
        audits=None,
        reference_file_sha256="reference",
        predictions_file_sha256="predictions",
        answers_jsonl_sha256=None,
    )
    output_dir = tmp_path / "evaluation"

    save_answer_evaluation(result, output_dir, overwrite=False)

    assert {path.name for path in output_dir.iterdir()} == {
        "summary.json",
        "question_results.jsonl",
        "review.csv",
        "context_conversion_review.csv",
        "risk_coverage.csv",
        "report.md",
    }
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["exact_count"] == 1
    assert summary["missing_count"] == 1
    records = [
        json.loads(line)
        for line in (output_dir / "question_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["index"] for record in records] == [0, 1]
    with (output_dir / "risk_coverage.csv").open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as input_file:
        risk_rows = list(csv.DictReader(input_file))
    assert [row["policy"] for row in risk_rows] == ["all_concrete"]
    with (output_dir / "context_conversion_review.csv").open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as input_file:
        assert list(csv.DictReader(input_file)) == []
    assert not list(tmp_path.rglob("*.tmp"))

    save_answer_evaluation(result, output_dir, overwrite=True)

    assert (
        json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))["question_count"] == 2
    )
