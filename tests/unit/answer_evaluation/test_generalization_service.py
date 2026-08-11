"""未知組織向け汎化評価のテスト。"""

from dataclasses import replace

import pytest

from signate_drive_rag.answer_evaluation import (
    AnswerEvaluationService,
    AuditContext,
    GeneralizationEvaluationService,
    PredictionAnswer,
    ReferenceAnswer,
    SubmissionAudit,
)


def test_generalization_evaluation_selects_threshold_without_held_out_organization() -> None:
    """各組織を除いた回答だけで閾値を選び、未知組織へ適用する。"""
    references = (
        ReferenceAnswer(0, "契約開始日を答えてください", "4月1日"),
        ReferenceAnswer(1, "平均を計算してください", "10"),
        ReferenceAnswer(2, "黄色のハイライトを答えてください", "重要"),
    )
    predictions = (
        PredictionAnswer(0, "4月1日"),
        PredictionAnswer(1, "10"),
        PredictionAnswer(2, "誤答"),
    )
    base_audits = (
        _audit(0, references[0], predictions[0], "組織A", 0.9),
        _audit(1, references[1], predictions[1], "組織B", 0.8),
        _audit(2, references[2], predictions[2], "組織C", 0.7),
    )
    audits = (replace(base_audits[0], answer="監査ログ側の回答"), *base_audits[1:])
    answer_evaluation = AnswerEvaluationService().evaluate(
        references,
        predictions,
        audits=audits,
        reference_file_sha256="references",
        predictions_file_sha256="predictions",
        answers_jsonl_sha256="audits",
    )

    result = GeneralizationEvaluationService(threshold_step=0.1).evaluate(
        answer_evaluation,
        audits,
    )

    assert result.summary.organization_count == 3
    assert result.summary.question_type_count == 3
    assert result.summary.recommended_threshold == pytest.approx(0.8)
    assert result.summary.calibrated_selected_answers == 2
    assert result.summary.calibrated_strict_proxy_score == pytest.approx(2 / 3)
    assert [prediction.answer for prediction in result.calibrated_predictions] == [
        "4月1日",
        "10",
        "わかりません。",
    ]
    assert {fold.held_out_organization for fold in result.holdout_folds} == {
        "プロジェクト/組織A",
        "プロジェクト/組織B",
        "プロジェクト/組織C",
    }


def test_generalization_evaluation_validates_threshold_step() -> None:
    """閾値探索間隔の不正値を拒否する。"""
    with pytest.raises(ValueError, match="threshold_step"):
        GeneralizationEvaluationService(threshold_step=0.0)


def test_generalization_evaluation_does_not_assign_wrong_retrieved_organization() -> None:
    """明示組織と取得パスが不一致なら質問側の組織へ分類する。"""
    reference = ReferenceAnswer(0, "対象組織株式会社の契約日は何ですか", "4月1日")
    prediction = PredictionAnswer(0, "4月1日")
    audit = _audit(0, reference, prediction, "別組織", 0.9)
    answer_evaluation = AnswerEvaluationService().evaluate(
        (reference,),
        (prediction,),
        audits=(audit,),
        reference_file_sha256="references",
        predictions_file_sha256="predictions",
        answers_jsonl_sha256="audits",
    )

    result = GeneralizationEvaluationService().evaluate(answer_evaluation, (audit,))

    assert result.items[0].organization == "query:対象組織株式会社"


def _audit(
    index: int,
    reference: ReferenceAnswer,
    prediction: PredictionAnswer,
    organization: str,
    completeness_score: float,
) -> SubmissionAudit:
    return SubmissionAudit(
        index=index,
        question=reference.question,
        answer=prediction.answer,
        used_fallback=False,
        confidence_level="high",
        evidence_stage="answer_verification",
        candidate_answer=prediction.answer,
        verification_verdict="accept",
        verification_succeeded=True,
        verification_reason="検証済み",
        selected_contexts=(
            AuditContext(
                source_id="S1",
                rank=1,
                chunk_id=f"chunk-{index}",
                relative_path=f"プロジェクト/{organization}/資料.md",
                locator="line:1",
                parser_name="markdown",
                unit_type="markdown_section",
                retrieval_score=1.0,
                channel_ranks=(("dense", 1),),
                heading_path=("見出し",),
                text=prediction.answer,
            ),
        ),
        issue_types=(),
        evidence_completeness_score=completeness_score,
        evidence_completeness_signals=("answer_support",),
    )
