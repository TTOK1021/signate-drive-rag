"""コンペ提出処理で使用する不変モデル。"""

from dataclasses import dataclass

from signate_drive_rag.rag import RagAnswer


@dataclass(frozen=True, slots=True)
class CompetitionQuestion:
    """質問CSVから読み込んだ1件の質問。"""

    index: int
    question: str


@dataclass(frozen=True, slots=True)
class SubmissionItem:
    """1質問に対する提出回答と監査情報。"""

    index: int
    question: str
    answer: str
    answer_token_upper_bound: int
    was_truncated: bool
    used_fallback: bool
    rag_answer: RagAnswer | None
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class SubmissionSummary:
    """コンペ提出回答の生成集計。"""

    question_count: int
    generation_succeeded_count: int
    generation_failed_count: int
    fallback_answer_count: int
    low_confidence_abstention_count: int
    answer_verification_attempt_count: int
    answer_verification_revised_count: int
    truncated_answer_count: int
    answers_with_citations: int
    maximum_answer_token_upper_bound: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    """質問順を固定したコンペ提出処理結果。"""

    items: tuple[SubmissionItem, ...]
    summary: SubmissionSummary
