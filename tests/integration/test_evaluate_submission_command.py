"""evaluate-submissionコマンドの統合テスト。"""

import json
from pathlib import Path

from typer.testing import CliRunner

from signate_drive_rag.cli import app

runner = CliRunner()


def test_evaluate_submission_command_scores_existing_predictions(tmp_path: Path) -> None:
    """RAGを再実行せず、正解・提出回答・監査情報から評価成果物を生成する。"""
    references = tmp_path / "questions_valid.csv"
    references.write_text(
        "index,question,answer\n0,担当者は誰ですか,渡辺 遥\n1,値は何ですか,5\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("0,渡辺遥。\n1,わかりません。\n", encoding="utf-8")
    audits = tmp_path / "answers.jsonl"
    audits.write_text(
        "\n".join(
            [
                json.dumps(
                    _audit_record(0, "担当者は誰ですか", "渡辺遥。", "high"),
                    ensure_ascii=False,
                ),
                json.dumps(
                    _audit_record(1, "値は何ですか", "わかりません。", "low"),
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        "\n".join(json.dumps(_chunk_record(index), ensure_ascii=False) for index in range(2))
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "evaluation"

    result = runner.invoke(
        app,
        [
            "evaluate-submission",
            "--references",
            str(references),
            "--predictions",
            str(predictions),
            "--answers-jsonl",
            str(audits),
            "--chunks",
            str(chunks),
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "完全一致: 1" in result.stdout
    assert "Missing: 1" in result.stdout
    assert "根拠取得済みで未正解: 0" in result.stdout
    assert "チャンク診断: 2/2件照合" in result.stdout
    assert "厳格代理スコア: 0.500000" in result.stdout
    assert "推奨根拠完全性閾値:" in result.stdout
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "question_results.jsonl").exists()
    assert (output_dir / "review.csv").exists()
    assert (output_dir / "context_conversion_review.csv").exists()
    assert (output_dir / "chunk_diagnostics.jsonl").exists()
    assert (output_dir / "chunk_diagnostics.csv").exists()
    assert (output_dir / "risk_coverage.csv").exists()
    assert (output_dir / "generalization_summary.json").exists()
    assert (output_dir / "generalization_items.jsonl").exists()
    assert (output_dir / "by_organization.csv").exists()
    assert (output_dir / "by_question_type.csv").exists()
    assert (output_dir / "completeness_thresholds.csv").exists()
    assert (output_dir / "organization_holdout.csv").exists()
    assert (output_dir / "calibrated_predictions.csv").exists()
    assert (output_dir / "report.md").exists()


def test_evaluate_submission_command_rejects_mismatched_indexes(tmp_path: Path) -> None:
    """正解と提出CSVのindex集合が異なる場合は非ゼロ終了する。"""
    references = tmp_path / "questions_valid.csv"
    references.write_text("index,question,answer\n0,質問,回答\n", encoding="utf-8")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("1,回答\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "evaluate-submission",
            "--references",
            str(references),
            "--predictions",
            str(predictions),
            "--output-dir",
            str(tmp_path / "evaluation"),
        ],
    )

    assert result.exit_code == 2
    assert "indexが正解CSVと一致しません" in result.stderr


def _audit_record(
    index: int,
    question: str,
    answer: str,
    confidence: str,
) -> dict[str, object]:
    return {
        "index": index,
        "question": question,
        "answer": answer,
        "used_fallback": answer == "わかりません。",
        "evidence_assessment": {
            "confidence_level": confidence,
            "stage": "answer_verification",
            "candidate_answer": None,
        },
        "answer_verification": None,
        "selected_contexts": [
            {
                "source_id": f"S{index + 1}",
                "rank": index + 1,
                "chunk_id": f"chunk-{index}",
                "relative_path": "資料/原本.md",
                "locator": "line:1",
                "parser_name": "markdown",
                "unit_type": "markdown_section",
                "retrieval_score": 1.0 / (index + 1),
                "channel_ranks": {"dense": index + 1},
                "metadata": {"heading_path": ["見出し"]},
                "text": answer,
            }
        ],
        "generation": {"issues": []},
    }


def _chunk_record(index: int) -> dict[str, object]:
    return {
        "chunk_id": f"chunk-{index}",
        "relative_path": "資料/原本.md",
        "parser_name": "markdown",
        "unit_type": "markdown_section",
        "text": f"回答{index}",
        "locator": "line:1",
        "source_unit_indices": [index],
        "chunk_index": index,
        "metadata": {"heading_path": ["見出し"]},
    }
