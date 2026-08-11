"""組織ホールドアウトで根拠完全性の汎化性能を評価する。"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import PurePosixPath
from statistics import median

from signate_drive_rag.answer_evaluation.generalization_models import (
    CompletenessThresholdPoint,
    EvaluationSlice,
    GeneralizationEvaluationItem,
    GeneralizationEvaluationResult,
    GeneralizationEvaluationSummary,
    OrganizationHoldoutFold,
)
from signate_drive_rag.answer_evaluation.models import (
    AnswerEvaluationItem,
    AnswerEvaluationResult,
    PredictionAnswer,
    SubmissionAudit,
)
from signate_drive_rag.rag.evidence_completeness import (
    EvidenceCompletenessEvaluator,
    EvidenceSource,
)
from signate_drive_rag.rag.question_analysis import classify_question
from signate_drive_rag.retrieval.source_hints import (
    compact_text,
    extract_query_source_hints,
    match_source_path,
)

_ABSTENTION_ANSWER = "わかりません。"


class GeneralizationEvaluationService:
    """未知組織を模した閾値校正と処理タイプ別評価を行う。"""

    def __init__(self, *, threshold_step: float = 0.05) -> None:
        if not 0.0 < threshold_step <= 1.0:
            raise ValueError("threshold_stepは0より大きく1以下である必要があります。")
        self._threshold_step = threshold_step
        self._completeness_evaluator = EvidenceCompletenessEvaluator()

    def evaluate(
        self,
        answer_evaluation: AnswerEvaluationResult,
        audits: tuple[SubmissionAudit, ...],
    ) -> GeneralizationEvaluationResult:
        """回答監査から組織別・質問タイプ別・LOO閾値評価を返す。"""
        audit_by_index = {audit.index: audit for audit in audits}
        item_indexes = {item.index for item in answer_evaluation.items}
        if item_indexes != set(audit_by_index):
            raise ValueError("汎化評価の質問indexと監査indexが一致しません。")

        scope_by_path = _source_scope_by_path(
            tuple(context.relative_path for audit in audits for context in audit.selected_contexts)
        )
        items = tuple(
            _generalization_item(
                item,
                audit_by_index[item.index],
                scope_by_path=scope_by_path,
                evaluator=self._completeness_evaluator,
            )
            for item in answer_evaluation.items
        )
        thresholds = _thresholds(self._threshold_step)
        threshold_sweep = tuple(_threshold_point(items, threshold) for threshold in thresholds)
        organizations = tuple(sorted({item.organization for item in items}))
        holdout_folds = tuple(
            fold
            for organization in organizations
            if (
                fold := _holdout_fold(
                    items,
                    held_out_organization=organization,
                    thresholds=thresholds,
                )
            )
            is not None
        )
        recommended_threshold = (
            round(median(fold.selected_threshold for fold in holdout_folds), 6)
            if holdout_folds
            else _best_threshold_point(threshold_sweep).threshold
        )
        calibrated = _threshold_point(items, recommended_threshold)
        predicted_answer_by_index = {
            item.index: item.predicted_answer for item in answer_evaluation.items
        }
        calibrated_predictions = tuple(
            PredictionAnswer(
                index=item.index,
                answer=(
                    predicted_answer_by_index[item.index]
                    if item.is_concrete_answer and item.completeness_score >= recommended_threshold
                    else _ABSTENTION_ANSWER
                ),
            )
            for item in items
        )
        by_organization = _slices(items, key="organization")
        by_question_type = _slices(items, key="question_type")
        return GeneralizationEvaluationResult(
            items=items,
            by_organization=by_organization,
            by_question_type=by_question_type,
            threshold_sweep=threshold_sweep,
            holdout_folds=holdout_folds,
            calibrated_predictions=calibrated_predictions,
            summary=GeneralizationEvaluationSummary(
                question_count=len(items),
                organization_count=len(by_organization),
                question_type_count=len(by_question_type),
                threshold_step=self._threshold_step,
                recommended_threshold=recommended_threshold,
                calibrated_selected_answers=calibrated.selected_answers,
                calibrated_coverage=calibrated.coverage,
                calibrated_exact_precision=calibrated.exact_precision,
                calibrated_strict_proxy_score=calibrated.strict_proxy_score,
                holdout_fold_count=len(holdout_folds),
                mean_holdout_coverage=_mean(tuple(fold.holdout_coverage for fold in holdout_folds)),
                mean_holdout_exact_precision=_mean(
                    tuple(fold.holdout_exact_precision for fold in holdout_folds)
                ),
                mean_holdout_strict_proxy_score=_mean(
                    tuple(fold.holdout_strict_proxy_score for fold in holdout_folds)
                ),
            ),
        )


def _generalization_item(
    item: AnswerEvaluationItem,
    audit: SubmissionAudit,
    *,
    scope_by_path: dict[str, str],
    evaluator: EvidenceCompletenessEvaluator,
) -> GeneralizationEvaluationItem:
    score = audit.evidence_completeness_score
    if score is None:
        assessment = evaluator.assess(
            query=item.question,
            answer=item.predicted_answer,
            sources=tuple(
                EvidenceSource(
                    relative_path=context.relative_path,
                    text=context.text,
                    metadata=context.metadata,
                )
                for context in audit.selected_contexts
            ),
            verification_verdict=audit.verification_verdict,
        )
        score = assessment.score
    return GeneralizationEvaluationItem(
        index=item.index,
        organization=_organization(audit, scope_by_path=scope_by_path),
        question_type=classify_question(item.question),
        completeness_score=score,
        match_status=item.match_status,
        is_concrete_answer=item.is_concrete_answer,
        strict_proxy_score=item.strict_proxy_score,
    )


def _source_scope_by_path(paths: tuple[str, ...]) -> dict[str, str]:
    parts_by_path = {path: PurePosixPath(path.replace("\\", "/")).parts for path in paths}
    children_by_root: dict[str, set[str]] = defaultdict(set)
    for parts in parts_by_path.values():
        if len(parts) >= 2:
            children_by_root[parts[0]].add(parts[1])
    return {
        path: "/".join(
            parts[: 2 if len(parts) >= 2 and len(children_by_root.get(parts[0], set())) >= 2 else 1]
        )
        for path, parts in parts_by_path.items()
    }


def _organization(audit: SubmissionAudit, *, scope_by_path: dict[str, str]) -> str:
    hints = extract_query_source_hints(audit.question)
    if hints.source_label is not None and hints.requires_source_label_match:
        matched_scopes = tuple(
            scope_by_path[context.relative_path]
            for context in audit.selected_contexts
            if context.relative_path in scope_by_path
            and match_source_path(hints, context.relative_path).source_label_matches
        )
        if matched_scopes:
            return _most_common_scope(matched_scopes)
        # 誤検索した文書の組織へ質問を混ぜないため、質問側の明示名を独立した層にする。
        return f"query:{compact_text(hints.source_label)}"
    scopes = tuple(
        scope_by_path[context.relative_path]
        for context in audit.selected_contexts
        if context.relative_path in scope_by_path
    )
    if scopes:
        return _most_common_scope(scopes)
    return "unknown"


def _most_common_scope(scopes: tuple[str, ...]) -> str:
    counts = Counter(scopes)
    return sorted(counts, key=lambda scope: (-counts[scope], scopes.index(scope), scope))[0]


def _thresholds(step: float) -> tuple[float, ...]:
    values = {0.0, 1.0}
    current = step
    while current < 1.0:
        values.add(round(current, 6))
        current += step
    return tuple(sorted(values))


def _threshold_point(
    items: tuple[GeneralizationEvaluationItem, ...],
    threshold: float,
) -> CompletenessThresholdPoint:
    selected = tuple(
        item for item in items if item.is_concrete_answer and item.completeness_score >= threshold
    )
    counts = Counter(item.match_status for item in selected)
    exact = counts["exact"]
    return CompletenessThresholdPoint(
        threshold=threshold,
        selected_answers=len(selected),
        coverage=_rate(len(selected), len(items)),
        exact_answers=exact,
        partial_answers=counts["partial"],
        mismatch_answers=counts["mismatch"],
        exact_precision=_rate(exact, len(selected)),
        strict_proxy_score=(
            0.0 if not items else sum(item.strict_proxy_score for item in selected) / len(items)
        ),
    )


def _best_threshold_point(
    points: tuple[CompletenessThresholdPoint, ...],
) -> CompletenessThresholdPoint:
    return max(
        points,
        key=lambda point: (
            point.strict_proxy_score,
            point.exact_precision,
            point.threshold,
        ),
    )


def _holdout_fold(
    items: tuple[GeneralizationEvaluationItem, ...],
    *,
    held_out_organization: str,
    thresholds: tuple[float, ...],
) -> OrganizationHoldoutFold | None:
    training = tuple(item for item in items if item.organization != held_out_organization)
    holdout = tuple(item for item in items if item.organization == held_out_organization)
    if not training or not holdout:
        return None
    training_point = _best_threshold_point(
        tuple(_threshold_point(training, threshold) for threshold in thresholds)
    )
    holdout_point = _threshold_point(holdout, training_point.threshold)
    return OrganizationHoldoutFold(
        held_out_organization=held_out_organization,
        training_questions=len(training),
        holdout_questions=len(holdout),
        selected_threshold=training_point.threshold,
        training_strict_proxy_score=training_point.strict_proxy_score,
        holdout_selected_answers=holdout_point.selected_answers,
        holdout_coverage=holdout_point.coverage,
        holdout_exact_precision=holdout_point.exact_precision,
        holdout_strict_proxy_score=holdout_point.strict_proxy_score,
    )


def _slices(
    items: tuple[GeneralizationEvaluationItem, ...],
    *,
    key: str,
) -> tuple[EvaluationSlice, ...]:
    grouped: dict[str, list[GeneralizationEvaluationItem]] = defaultdict(list)
    for item in items:
        value = item.organization if key == "organization" else item.question_type
        grouped[value].append(item)
    return tuple(_slice(name, tuple(grouped[name])) for name in sorted(grouped))


def _slice(name: str, items: tuple[GeneralizationEvaluationItem, ...]) -> EvaluationSlice:
    counts = Counter(item.match_status for item in items)
    concrete = tuple(item for item in items if item.is_concrete_answer)
    return EvaluationSlice(
        name=name,
        question_count=len(items),
        exact_count=counts["exact"],
        partial_count=counts["partial"],
        missing_count=counts["missing"],
        mismatch_count=counts["mismatch"],
        concrete_answer_count=len(concrete),
        coverage=_rate(len(concrete), len(items)),
        exact_precision=_rate(counts["exact"], len(concrete)),
        strict_proxy_score=_mean(tuple(item.strict_proxy_score for item in items)),
        mean_completeness_score=_mean(tuple(item.completeness_score for item in items)),
    )


def _rate(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _mean(values: tuple[float, ...]) -> float:
    return 0.0 if not values else sum(values) / len(values)
