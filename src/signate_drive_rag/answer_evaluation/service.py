"""提出回答を正解・RAG監査情報と照合して評価する。"""

from collections import Counter, defaultdict

from signate_drive_rag.answer_evaluation.loader import AnswerEvaluationInputError
from signate_drive_rag.answer_evaluation.matcher import (
    compare_answers,
    normalize_answer,
    proxy_scores,
    question_tags,
    reference_coverage,
)
from signate_drive_rag.answer_evaluation.models import (
    AnswerEvaluationItem,
    AnswerEvaluationResult,
    AnswerEvaluationSummary,
    AnswerMatch,
    ConversionOutcome,
    FailureStage,
    PredictionAnswer,
    ReferenceAnswer,
    RiskCoveragePoint,
    SubmissionAudit,
)
from signate_drive_rag.domain.extracted_document import JsonValue

_UNSUPPORTED_TAGS = frozenset({"calculation", "multi_source", "visual"})


class AnswerEvaluationService:
    """生成済み提出回答を再生成せずに評価する。"""

    def evaluate(
        self,
        references: tuple[ReferenceAnswer, ...],
        predictions: tuple[PredictionAnswer, ...],
        *,
        audits: tuple[SubmissionAudit, ...] | None,
        reference_file_sha256: str,
        predictions_file_sha256: str,
        answers_jsonl_sha256: str | None,
    ) -> AnswerEvaluationResult:
        """indexを照合し、質問別評価・集計・risk-coverageを返す。"""
        prediction_by_index = {prediction.index: prediction for prediction in predictions}
        audit_by_index = {} if audits is None else {audit.index: audit for audit in audits}
        reference_indexes = {reference.index for reference in references}
        _validate_indexes(
            reference_indexes,
            set(prediction_by_index),
            input_name="提出CSV",
        )
        if audits is not None:
            _validate_indexes(
                reference_indexes,
                set(audit_by_index),
                input_name="監査JSONL",
            )

        items = tuple(
            _evaluate_item(
                reference,
                prediction_by_index[reference.index],
                audit_by_index.get(reference.index),
            )
            for reference in references
        )
        return AnswerEvaluationResult(
            items=items,
            risk_coverage=_build_risk_coverage(items, has_audits=audits is not None),
            summary=_build_summary(
                items,
                reference_file_sha256=reference_file_sha256,
                predictions_file_sha256=predictions_file_sha256,
                answers_jsonl_sha256=answers_jsonl_sha256,
            ),
        )


def _evaluate_item(
    reference: ReferenceAnswer,
    prediction: PredictionAnswer,
    audit: SubmissionAudit | None,
) -> AnswerEvaluationItem:
    if audit is not None and audit.question.strip() != reference.question.strip():
        raise AnswerEvaluationInputError(
            f"index={reference.index}: 正解CSVと監査JSONLの質問が一致しません。"
        )

    answer_match = compare_answers(reference.answer, prediction.answer)
    strict_score, optimistic_score = proxy_scores(answer_match.status)
    tags = question_tags(reference.question, reference.answer)
    candidate_answer = None if audit is None else audit.candidate_answer
    candidate_match = (
        None
        if candidate_answer is None or candidate_answer.strip() == ""
        else compare_answers(reference.answer, candidate_answer)
    )
    if audit is None:
        context_coverage = None
        selected_sources: tuple[str, ...] = ()
        selected_context_count = None
        prediction_matches_audit = None
    else:
        combined_context = "\n".join(context.text for context in audit.selected_contexts)
        context_coverage = reference_coverage(reference.answer, combined_context)
        selected_sources = tuple(
            _source_label(context.relative_path, context.locator)
            for context in audit.selected_contexts
        )
        selected_context_count = len(audit.selected_contexts)
        prediction_matches_audit = normalize_answer(prediction.answer) == normalize_answer(
            audit.answer
        )

    is_concrete_answer = answer_match.status != "missing"
    return AnswerEvaluationItem(
        index=reference.index,
        question=reference.question,
        reference_answer=reference.answer,
        predicted_answer=prediction.answer,
        match_status=answer_match.status,
        strict_proxy_score=strict_score,
        optimistic_proxy_score=optimistic_score,
        is_concrete_answer=is_concrete_answer,
        question_tags=tags,
        confidence_level=None if audit is None else audit.confidence_level,
        evidence_stage=None if audit is None else audit.evidence_stage,
        verification_verdict=None if audit is None else audit.verification_verdict,
        verification_succeeded=None if audit is None else audit.verification_succeeded,
        verification_reason=None if audit is None else audit.verification_reason,
        candidate_answer=candidate_answer,
        candidate_match_status=None if candidate_match is None else candidate_match.status,
        reference_context_coverage=context_coverage,
        reference_fully_in_context=(None if context_coverage is None else context_coverage == 1.0),
        selected_context_count=selected_context_count,
        selected_sources=selected_sources,
        issue_types=() if audit is None else audit.issue_types,
        failure_stage=_failure_stage(
            match_status=answer_match.status,
            tags=tags,
            audit=audit,
            candidate_status=None if candidate_match is None else candidate_match.status,
            context_coverage=context_coverage,
        ),
        conversion_outcome=_conversion_outcome(
            answer_match=answer_match,
            tags=tags,
            audit=audit,
            candidate_status=None if candidate_match is None else candidate_match.status,
            context_coverage=context_coverage,
        ),
        prediction_matches_audit=prediction_matches_audit,
    )


def _failure_stage(
    *,
    match_status: str,
    tags: tuple[str, ...],
    audit: SubmissionAudit | None,
    candidate_status: str | None,
    context_coverage: float | None,
) -> FailureStage:
    if match_status == "exact":
        return "correct"
    if match_status != "missing" and audit is not None and audit.confidence_level == "high":
        return "high_non_exact"
    if audit is None:
        return "unclassified"
    if match_status == "missing":
        if not audit.selected_contexts:
            return "no_context"
        if candidate_status in {"exact", "partial"}:
            return "answer_rejected"
        if set(tags) & _UNSUPPORTED_TAGS:
            return "unsupported_capability"
        if context_coverage == 1.0:
            return "answer_extraction"
        return "retrieval"
    if context_coverage == 1.0:
        return "answer_selection"
    return "retrieval_or_reasoning"


def _conversion_outcome(
    *,
    answer_match: AnswerMatch,
    tags: tuple[str, ...],
    audit: SubmissionAudit | None,
    candidate_status: str | None,
    context_coverage: float | None,
) -> ConversionOutcome | None:
    if context_coverage != 1.0:
        return None
    if answer_match.status == "exact":
        return "correct"
    if answer_match.status == "missing":
        if audit is not None and audit.verification_succeeded is False:
            return "verification_failed"
        if candidate_status in {"exact", "partial"}:
            return "verification_failed"
        if set(tags) & _UNSUPPORTED_TAGS:
            return "capability_gate"
        return "answer_not_extracted"
    if answer_match.status == "partial":
        if answer_match.reference_elements:
            return "incomplete_enumeration"
        return "over_answered"
    return "wrong_answer_selected"


def _build_summary(
    items: tuple[AnswerEvaluationItem, ...],
    *,
    reference_file_sha256: str,
    predictions_file_sha256: str,
    answers_jsonl_sha256: str | None,
) -> AnswerEvaluationSummary:
    question_count = len(items)
    status_counts = Counter(item.match_status for item in items)
    concrete_items = tuple(item for item in items if item.is_concrete_answer)
    exact_count = status_counts["exact"]
    high_items = tuple(item for item in items if item.confidence_level == "high")
    high_exact_count = sum(item.match_status == "exact" for item in high_items)
    return AnswerEvaluationSummary(
        question_count=question_count,
        exact_count=exact_count,
        partial_count=status_counts["partial"],
        missing_count=status_counts["missing"],
        mismatch_count=status_counts["mismatch"],
        concrete_answer_count=len(concrete_items),
        coverage=_rate(len(concrete_items), question_count),
        exact_precision=_rate(exact_count, len(concrete_items)),
        strict_proxy_score=_mean_score(items, "strict"),
        optimistic_proxy_score=_mean_score(items, "optimistic"),
        high_confidence_count=len(high_items),
        high_confidence_exact_count=high_exact_count,
        high_confidence_non_exact_count=len(high_items) - high_exact_count,
        high_confidence_exact_precision=_rate(high_exact_count, len(high_items)),
        reference_fully_in_context_count=sum(
            item.reference_fully_in_context is True for item in items
        ),
        reference_fully_in_context_non_exact_count=sum(
            item.reference_fully_in_context is True and item.match_status != "exact"
            for item in items
        ),
        candidate_exact_count=sum(item.candidate_match_status == "exact" for item in items),
        prediction_audit_mismatch_count=sum(
            item.prediction_matches_audit is False for item in items
        ),
        by_question_tag=_group_summary_by_tag(items),
        by_confidence=_group_summary(
            items,
            key_values=tuple(
                "unknown" if item.confidence_level is None else item.confidence_level
                for item in items
            ),
        ),
        by_failure_stage=dict(sorted(Counter(item.failure_stage for item in items).items())),
        by_conversion_outcome=dict(
            sorted(
                Counter(
                    item.conversion_outcome for item in items if item.conversion_outcome is not None
                ).items()
            )
        ),
        reference_file_sha256=reference_file_sha256,
        predictions_file_sha256=predictions_file_sha256,
        answers_jsonl_sha256=answers_jsonl_sha256,
    )


def _build_risk_coverage(
    items: tuple[AnswerEvaluationItem, ...],
    *,
    has_audits: bool,
) -> tuple[RiskCoveragePoint, ...]:
    policies: list[tuple[str, frozenset[str] | None]] = [("all_concrete", None)]
    if has_audits:
        policies.extend(
            [
                ("high_only", frozenset({"high"})),
                ("high_or_medium", frozenset({"high", "medium"})),
            ]
        )
    return tuple(
        _risk_coverage_point(items, policy=policy, confidence_levels=levels)
        for policy, levels in policies
    )


def _risk_coverage_point(
    items: tuple[AnswerEvaluationItem, ...],
    *,
    policy: str,
    confidence_levels: frozenset[str] | None,
) -> RiskCoveragePoint:
    selected = tuple(
        item
        for item in items
        if item.is_concrete_answer
        and (
            confidence_levels is None
            or (item.confidence_level is not None and item.confidence_level in confidence_levels)
        )
    )
    status_counts = Counter(item.match_status for item in selected)
    exact_count = status_counts["exact"]
    return RiskCoveragePoint(
        policy=policy,
        selected_answers=len(selected),
        coverage=_rate(len(selected), len(items)),
        exact_answers=exact_count,
        partial_answers=status_counts["partial"],
        mismatch_answers=status_counts["mismatch"],
        exact_precision=_rate(exact_count, len(selected)),
        strict_proxy_score=(
            0.0 if not items else sum(item.strict_proxy_score for item in selected) / len(items)
        ),
    )


def _group_summary_by_tag(
    items: tuple[AnswerEvaluationItem, ...],
) -> dict[str, JsonValue]:
    grouped: dict[str, list[AnswerEvaluationItem]] = defaultdict(list)
    for item in items:
        for tag in item.question_tags:
            grouped[tag].append(item)
    return {tag: _evaluation_bucket(tuple(grouped[tag])) for tag in sorted(grouped)}


def _group_summary(
    items: tuple[AnswerEvaluationItem, ...],
    *,
    key_values: tuple[str, ...],
) -> dict[str, JsonValue]:
    grouped: dict[str, list[AnswerEvaluationItem]] = defaultdict(list)
    for item, key in zip(items, key_values, strict=True):
        grouped[key].append(item)
    return {key: _evaluation_bucket(tuple(grouped[key])) for key in sorted(grouped)}


def _evaluation_bucket(items: tuple[AnswerEvaluationItem, ...]) -> dict[str, JsonValue]:
    counts = Counter(item.match_status for item in items)
    concrete_count = sum(item.is_concrete_answer for item in items)
    return {
        "questions": len(items),
        "exact": counts["exact"],
        "partial": counts["partial"],
        "missing": counts["missing"],
        "mismatch": counts["mismatch"],
        "concrete_answers": concrete_count,
        "coverage": _rate(concrete_count, len(items)),
        "exact_precision": _rate(counts["exact"], concrete_count),
    }


def _mean_score(items: tuple[AnswerEvaluationItem, ...], score_type: str) -> float:
    if not items:
        return 0.0
    if score_type == "strict":
        return sum(item.strict_proxy_score for item in items) / len(items)
    return sum(item.optimistic_proxy_score for item in items) / len(items)


def _validate_indexes(
    reference_indexes: set[int],
    actual_indexes: set[int],
    *,
    input_name: str,
) -> None:
    if reference_indexes == actual_indexes:
        return
    missing = sorted(reference_indexes - actual_indexes)
    extra = sorted(actual_indexes - reference_indexes)
    raise AnswerEvaluationInputError(
        f"{input_name}のindexが正解CSVと一致しません。missing={missing}, extra={extra}"
    )


def _source_label(relative_path: str, locator: str | None) -> str:
    return relative_path if locator is None else f"{relative_path}#{locator}"


def _rate(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator
