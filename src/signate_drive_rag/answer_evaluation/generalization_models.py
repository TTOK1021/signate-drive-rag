"""未知組織への汎化評価で使用する不変モデル。"""

from dataclasses import dataclass

from signate_drive_rag.answer_evaluation.models import AnswerMatchStatus, PredictionAnswer
from signate_drive_rag.rag.question_analysis import QuestionType


@dataclass(frozen=True, slots=True)
class GeneralizationEvaluationItem:
    """1質問の組織・処理タイプ・根拠完全性。"""

    index: int
    organization: str
    question_type: QuestionType
    completeness_score: float
    match_status: AnswerMatchStatus
    is_concrete_answer: bool
    strict_proxy_score: float


@dataclass(frozen=True, slots=True)
class EvaluationSlice:
    """組織または質問タイプ単位の評価値。"""

    name: str
    question_count: int
    exact_count: int
    partial_count: int
    missing_count: int
    mismatch_count: int
    concrete_answer_count: int
    coverage: float
    exact_precision: float
    strict_proxy_score: float
    mean_completeness_score: float


@dataclass(frozen=True, slots=True)
class CompletenessThresholdPoint:
    """根拠完全性の回答採用閾値ごとの精度とカバレッジ。"""

    threshold: float
    selected_answers: int
    coverage: float
    exact_answers: int
    partial_answers: int
    mismatch_answers: int
    exact_precision: float
    strict_proxy_score: float


@dataclass(frozen=True, slots=True)
class OrganizationHoldoutFold:
    """1組織を未知データとした閾値校正結果。"""

    held_out_organization: str
    training_questions: int
    holdout_questions: int
    selected_threshold: float
    training_strict_proxy_score: float
    holdout_selected_answers: int
    holdout_coverage: float
    holdout_exact_precision: float
    holdout_strict_proxy_score: float


@dataclass(frozen=True, slots=True)
class GeneralizationEvaluationSummary:
    """組織ホールドアウトと推奨閾値の集計。"""

    question_count: int
    organization_count: int
    question_type_count: int
    threshold_step: float
    recommended_threshold: float
    calibrated_selected_answers: int
    calibrated_coverage: float
    calibrated_exact_precision: float
    calibrated_strict_proxy_score: float
    holdout_fold_count: int
    mean_holdout_coverage: float
    mean_holdout_exact_precision: float
    mean_holdout_strict_proxy_score: float


@dataclass(frozen=True, slots=True)
class GeneralizationEvaluationResult:
    """未知組織への汎化評価成果物一式。"""

    items: tuple[GeneralizationEvaluationItem, ...]
    by_organization: tuple[EvaluationSlice, ...]
    by_question_type: tuple[EvaluationSlice, ...]
    threshold_sweep: tuple[CompletenessThresholdPoint, ...]
    holdout_folds: tuple[OrganizationHoldoutFold, ...]
    calibrated_predictions: tuple[PredictionAnswer, ...]
    summary: GeneralizationEvaluationSummary
