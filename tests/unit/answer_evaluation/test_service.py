"""提出回答評価サービスのテスト。"""

import pytest

from signate_drive_rag.answer_evaluation import (
    AnswerEvaluationInputError,
    AnswerEvaluationService,
    AuditContext,
    PredictionAnswer,
    ReferenceAnswer,
    SubmissionAudit,
)


def test_answer_evaluation_service_summarizes_quality_and_failure_stages() -> None:
    """回答一致、信頼度、根拠、候補回答を分離して集計する。"""
    references = (
        ReferenceAnswer(0, "担当者を答えてください。", "渡辺 遥"),
        ReferenceAnswer(1, "重視する指標を答えてください。", "Recall"),
        ReferenceAnswer(2, "pdays=-1の意味を答えてください。", "未連絡"),
        ReferenceAnswer(3, "章番号を答えてください。", "3"),
    )
    predictions = (
        PredictionAnswer(0, "渡辺遥。"),
        PredictionAnswer(1, "ROC-AUC、Accuracy、Recall (Recallを重視)"),
        PredictionAnswer(2, "わかりません。"),
        PredictionAnswer(3, "14"),
    )
    audits = (
        _audit(0, references[0], "渡辺 遥", "渡辺 遥", "high"),
        _audit(1, references[1], predictions[1].answer, "Recall", "high"),
        _audit(2, references[2], predictions[2].answer, "未連絡", "low"),
        _audit(3, references[3], predictions[3].answer, "14", "high", context="14"),
    )

    result = AnswerEvaluationService().evaluate(
        references,
        predictions,
        audits=audits,
        reference_file_sha256="reference",
        predictions_file_sha256="predictions",
        answers_jsonl_sha256="audits",
    )

    assert [item.match_status for item in result.items] == [
        "exact",
        "partial",
        "missing",
        "mismatch",
    ]
    assert [item.failure_stage for item in result.items] == [
        "correct",
        "high_non_exact",
        "answer_rejected",
        "high_non_exact",
    ]
    summary = result.summary
    assert summary.exact_count == 1
    assert summary.partial_count == 1
    assert summary.missing_count == 1
    assert summary.mismatch_count == 1
    assert summary.coverage == 0.75
    assert summary.exact_precision == pytest.approx(1 / 3)
    assert summary.strict_proxy_score == -0.25
    assert summary.optimistic_proxy_score == 0.125
    assert summary.high_confidence_count == 3
    assert summary.high_confidence_exact_precision == pytest.approx(1 / 3)
    assert summary.candidate_exact_count == 3
    assert summary.reference_fully_in_context_count == 3
    assert summary.reference_fully_in_context_non_exact_count == 2
    assert summary.by_conversion_outcome == {
        "correct": 1,
        "over_answered": 1,
        "verification_failed": 1,
    }
    assert [item.conversion_outcome for item in result.items] == [
        "correct",
        "over_answered",
        "verification_failed",
        None,
    ]
    assert result.risk_coverage[0].policy == "all_concrete"
    assert result.risk_coverage[1].policy == "high_only"


def test_answer_evaluation_service_rejects_index_mismatch() -> None:
    """欠けた提出回答をMissingとして暗黙補完せず入力エラーにする。"""
    with pytest.raises(AnswerEvaluationInputError, match="missing=\\[1\\]"):
        AnswerEvaluationService().evaluate(
            (
                ReferenceAnswer(0, "質問0", "回答0"),
                ReferenceAnswer(1, "質問1", "回答1"),
            ),
            (PredictionAnswer(0, "回答0"),),
            audits=None,
            reference_file_sha256="reference",
            predictions_file_sha256="predictions",
            answers_jsonl_sha256=None,
        )


def test_answer_evaluation_service_classifies_context_conversion_outcomes() -> None:
    """根拠取得済みの失敗を列挙不足・能力ゲート・誤選択・抽出不能へ分ける。"""
    references = (
        ReferenceAnswer(0, "項目をすべて挙げてください。", "A、B"),
        ReferenceAnswer(1, "合計を計算してください。", "5"),
        ReferenceAnswer(2, "特徴量名を答えてください。", "Attr7"),
        ReferenceAnswer(3, "状態を答えてください。", "未連絡"),
    )
    predictions = (
        PredictionAnswer(0, "A"),
        PredictionAnswer(1, "わかりません。"),
        PredictionAnswer(2, "Attr33"),
        PredictionAnswer(3, "わかりません。"),
    )
    audits = (
        _audit(0, references[0], "A", "A", "high"),
        _audit(1, references[1], "わかりません。", "", "low"),
        _audit(2, references[2], "Attr33", "Attr33", "high"),
        _audit(3, references[3], "わかりません。", "別状態", "low"),
    )

    result = AnswerEvaluationService().evaluate(
        references,
        predictions,
        audits=audits,
        reference_file_sha256="reference",
        predictions_file_sha256="predictions",
        answers_jsonl_sha256="audits",
    )

    assert [item.conversion_outcome for item in result.items] == [
        "incomplete_enumeration",
        "capability_gate",
        "wrong_answer_selected",
        "answer_not_extracted",
    ]
    assert result.summary.reference_fully_in_context_non_exact_count == 4


def _audit(
    index: int,
    reference: ReferenceAnswer,
    answer: str,
    candidate: str,
    confidence: str,
    *,
    context: str | None = None,
) -> SubmissionAudit:
    context_text = reference.answer if context is None else context
    return SubmissionAudit(
        index=index,
        question=reference.question,
        answer=answer,
        used_fallback=answer == "わかりません。",
        confidence_level=confidence,
        evidence_stage="answer_verification",
        candidate_answer=candidate,
        verification_verdict="accept",
        verification_succeeded=True,
        verification_reason="検証済み",
        selected_contexts=(
            AuditContext(
                source_id=f"S{index + 1}",
                rank=index + 1,
                chunk_id=f"chunk-{index}",
                relative_path="資料/原本.md",
                locator=f"line:{index + 1}",
                parser_name="markdown",
                unit_type="markdown_section",
                retrieval_score=1.0 / (index + 1),
                channel_ranks=(("dense", index + 1),),
                heading_path=("見出し",),
                text=context_text,
            ),
        ),
        issue_types=(),
    )
