"""提出回答の評価で使用する不変モデル。"""

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from signate_drive_rag.domain.extracted_document import JsonValue

AnswerMatchStatus: TypeAlias = Literal["exact", "partial", "missing", "mismatch"]
ConversionOutcome: TypeAlias = Literal[
    "correct",
    "verification_failed",
    "capability_gate",
    "incomplete_enumeration",
    "over_answered",
    "wrong_answer_selected",
    "answer_not_extracted",
]
FailureStage: TypeAlias = Literal[
    "correct",
    "no_context",
    "retrieval",
    "unsupported_capability",
    "answer_extraction",
    "answer_rejected",
    "high_non_exact",
    "answer_selection",
    "retrieval_or_reasoning",
    "unclassified",
]


@dataclass(frozen=True, slots=True)
class ReferenceAnswer:
    """valid質問と正解。"""

    index: int
    question: str
    answer: str


@dataclass(frozen=True, slots=True)
class PredictionAnswer:
    """提出CSVから読み込んだ回答。"""

    index: int
    answer: str


@dataclass(frozen=True, slots=True)
class AuditContext:
    """回答生成時に選択された根拠。"""

    source_id: str | None
    rank: int | None
    chunk_id: str | None
    relative_path: str
    locator: str | None
    parser_name: str | None
    unit_type: str | None
    retrieval_score: float | None
    channel_ranks: tuple[tuple[str, int], ...]
    heading_path: tuple[str, ...]
    text: str
    metadata: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SubmissionAudit:
    """提出回答に対応するRAG監査情報。"""

    index: int
    question: str
    answer: str
    used_fallback: bool
    confidence_level: str | None
    evidence_stage: str | None
    candidate_answer: str | None
    verification_verdict: str | None
    verification_succeeded: bool | None
    verification_reason: str | None
    selected_contexts: tuple[AuditContext, ...]
    issue_types: tuple[str, ...]
    evidence_completeness_score: float | None = None
    evidence_completeness_signals: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AnswerMatch:
    """正解と予測回答の決定的な比較結果。"""

    status: AnswerMatchStatus
    reference_elements: tuple[str, ...]
    matched_elements: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnswerEvaluationItem:
    """1質問に対する提出回答の評価結果。"""

    index: int
    question: str
    reference_answer: str
    predicted_answer: str
    match_status: AnswerMatchStatus
    strict_proxy_score: float
    optimistic_proxy_score: float
    is_concrete_answer: bool
    question_tags: tuple[str, ...]
    confidence_level: str | None
    evidence_stage: str | None
    verification_verdict: str | None
    verification_succeeded: bool | None
    verification_reason: str | None
    candidate_answer: str | None
    candidate_match_status: AnswerMatchStatus | None
    reference_context_coverage: float | None
    reference_fully_in_context: bool | None
    selected_context_count: int | None
    selected_sources: tuple[str, ...]
    issue_types: tuple[str, ...]
    failure_stage: FailureStage
    conversion_outcome: ConversionOutcome | None
    prediction_matches_audit: bool | None


@dataclass(frozen=True, slots=True)
class RiskCoveragePoint:
    """回答採用方針ごとの精度とカバレッジ。"""

    policy: str
    selected_answers: int
    coverage: float
    exact_answers: int
    partial_answers: int
    mismatch_answers: int
    exact_precision: float
    strict_proxy_score: float


@dataclass(frozen=True, slots=True)
class AnswerEvaluationSummary:
    """提出回答評価の集計結果。"""

    question_count: int
    exact_count: int
    partial_count: int
    missing_count: int
    mismatch_count: int
    concrete_answer_count: int
    coverage: float
    exact_precision: float
    strict_proxy_score: float
    optimistic_proxy_score: float
    high_confidence_count: int
    high_confidence_exact_count: int
    high_confidence_non_exact_count: int
    high_confidence_exact_precision: float
    reference_fully_in_context_count: int
    reference_fully_in_context_non_exact_count: int
    candidate_exact_count: int
    prediction_audit_mismatch_count: int
    by_question_tag: dict[str, JsonValue] = field(default_factory=dict)
    by_confidence: dict[str, JsonValue] = field(default_factory=dict)
    by_failure_stage: dict[str, int] = field(default_factory=dict)
    by_conversion_outcome: dict[str, int] = field(default_factory=dict)
    reference_file_sha256: str = ""
    predictions_file_sha256: str = ""
    answers_jsonl_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class AnswerEvaluationResult:
    """提出回答の評価結果とrisk-coverage。"""

    items: tuple[AnswerEvaluationItem, ...]
    risk_coverage: tuple[RiskCoveragePoint, ...]
    summary: AnswerEvaluationSummary
