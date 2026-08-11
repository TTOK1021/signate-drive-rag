"""提出回答評価入力のLoaderテスト。"""

import json
from pathlib import Path

import pytest

from signate_drive_rag.answer_evaluation import (
    AnswerEvaluationInputError,
    load_prediction_answers,
    load_reference_answers,
    load_submission_audits,
)


def test_answer_evaluation_loaders_read_reference_prediction_and_audit(
    tmp_path: Path,
) -> None:
    """日本語を含む3入力をindex順へ揃えて読み込む。"""
    references_path = tmp_path / "references.csv"
    references_path.write_text(
        "index,question,answer\n1,質問B,回答B\n0,質問A,回答A\n",
        encoding="utf-8",
    )
    predictions_path = tmp_path / "predictions.csv"
    predictions_path.write_text("1,回答B\n0,回答A\n", encoding="utf-8")
    audits_path = tmp_path / "answers.jsonl"
    audits_path.write_text(
        json.dumps(_audit_record(1, "質問B", "回答B"), ensure_ascii=False)
        + "\n"
        + json.dumps(_audit_record(0, "質問A", "回答A"), ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    references = load_reference_answers(references_path)
    predictions = load_prediction_answers(predictions_path)
    audits = load_submission_audits(audits_path)

    assert [item.index for item in references] == [0, 1]
    assert [item.answer for item in predictions] == ["回答A", "回答B"]
    assert audits[0].confidence_level == "high"
    assert audits[0].verification_succeeded is True
    assert audits[0].verification_reason == "候補回答を修正"
    assert audits[0].selected_contexts[0].relative_path == "資料/原本.md"
    assert audits[0].selected_contexts[0].metadata == {"heading_path": ["見出し"]}
    assert audits[0].evidence_completeness_score == 0.85
    assert audits[0].evidence_completeness_signals == ("answer_support",)
    assert audits[0].issue_types == ("answer_revised_by_verifier",)


def test_load_prediction_answers_rejects_duplicate_index(tmp_path: Path) -> None:
    """提出CSVの重複indexを曖昧なまま評価しない。"""
    path = tmp_path / "predictions.csv"
    path.write_text("0,回答A\n0,回答B\n", encoding="utf-8")

    with pytest.raises(AnswerEvaluationInputError, match="indexが重複"):
        load_prediction_answers(path)


def test_load_reference_answers_requires_answer_column(tmp_path: Path) -> None:
    """提出用質問CSVを正解CSVと誤認しないようanswer列を必須にする。"""
    path = tmp_path / "questions.csv"
    path.write_text("index,question\n0,質問\n", encoding="utf-8")

    with pytest.raises(AnswerEvaluationInputError, match="answer列"):
        load_reference_answers(path)


def _audit_record(index: int, question: str, answer: str) -> dict[str, object]:
    return {
        "index": index,
        "question": question,
        "answer": answer,
        "used_fallback": False,
        "evidence_assessment": {
            "confidence_level": "high",
            "stage": "answer_verification",
            "candidate_answer": answer,
            "completeness_score": 0.85,
            "completeness_signals": ["answer_support"],
        },
        "answer_verification": {
            "verdict": "revise",
            "succeeded": True,
            "reason": "候補回答を修正",
        },
        "selected_contexts": [
            {
                "relative_path": "資料/原本.md",
                "locator": "line:1",
                "text": answer,
                "metadata": {"heading_path": ["見出し"]},
            }
        ],
        "generation": {"issues": [{"issue_type": "answer_revised_by_verifier"}]},
    }
