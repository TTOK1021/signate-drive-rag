"""根拠付きRAG回答で使用する不変モデル。"""

from dataclasses import dataclass
from typing import Literal

from signate_drive_rag.citation import CitationValidation
from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.generation import TokenUsage


@dataclass(frozen=True, slots=True)
class RagContext:
    """LLMへ渡す1件の検索根拠。"""

    source_id: str
    rank: int
    chunk_id: str
    relative_path: str
    locator: str
    unit_type: str
    parser_name: str
    retrieval_score: float
    channel_ranks: dict[str, int]
    text: str
    metadata: dict[str, JsonValue]
    token_count: int


@dataclass(frozen=True, slots=True)
class RagContextBuildSummary:
    """検索結果からLLMコンテキストを選択した集計。"""

    retrieved_result_count: int
    selected_context_count: int
    selected_document_count: int
    excluded_empty_count: int
    excluded_duplicate_chunk_count: int
    excluded_duplicate_locator_count: int
    excluded_duplicate_content_count: int
    excluded_document_limit_count: int
    excluded_token_budget_count: int
    context_tokens: int
    context_characters: int


@dataclass(frozen=True, slots=True)
class RagContextBuildResult:
    """選択済みRAGコンテキストとLLM入力本文。"""

    contexts: tuple[RagContext, ...]
    context_text: str
    summary: RagContextBuildSummary


@dataclass(frozen=True, slots=True)
class RagContextConfig:
    """RAGコンテキスト選択設定。"""

    max_contexts: int = 6
    max_contexts_per_document: int = 3
    context_token_budget: int = 2800


@dataclass(frozen=True, slots=True)
class RagPrompt:
    """バージョン付きRAGプロンプト。"""

    prompt_id: str
    prompt_sha256: str
    system_prompt: str
    user_prompt: str


@dataclass(frozen=True, slots=True)
class RagCitation:
    """回答から参照された検索根拠。"""

    source_id: str
    relative_path: str
    locator: str
    rank: int
    retrieval_score: float
    unit_type: str


@dataclass(frozen=True, slots=True)
class RagTiming:
    """RAG回答の処理時間。"""

    retrieval_seconds: float
    context_build_seconds: float
    generation_seconds: float
    total_seconds: float


@dataclass(frozen=True, slots=True)
class RagIssue:
    """RAG処理または回答検証で検出した問題。"""

    issue_type: str
    message: str


@dataclass(frozen=True, slots=True)
class RagEvidenceAssessment:
    """回答を生成・採用できる根拠強度の判定結果。"""

    is_sufficient: bool
    confidence_level: Literal["high", "medium", "low"]
    stage: str
    reason: str
    required_hints: tuple[str, ...]
    matched_hints: tuple[str, ...]
    candidate_answer: str | None
    completeness_score: float | None = None
    completeness_signals: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RagAnswerVerification:
    """中信頼回答に対するLLM検証の監査情報。"""

    succeeded: bool
    verdict: str | None
    answer: str | None
    reason: str
    model: str
    finish_reason: str | None
    request_id: str | None
    usage: TokenUsage
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class RagAnswer:
    """検索・コンテキスト・回答生成の結果。"""

    query: str
    retriever_name: str
    answer: str
    citations: tuple[RagCitation, ...]
    citation_validation: CitationValidation
    retrieved_result_count: int
    selected_context_count: int
    context_tokens: int
    generation_model: str
    prompt_id: str
    prompt_sha256: str
    answer_contract_policy_id: str
    answer_contract: dict[str, JsonValue]
    timing: RagTiming
    usage: TokenUsage
    issues: tuple[RagIssue, ...]
    evidence_assessment: RagEvidenceAssessment
    answer_verification: RagAnswerVerification | None
    selected_contexts: tuple[RagContext, ...]
    context_summary: RagContextBuildSummary
    generation_succeeded: bool
    finish_reason: str | None
    request_id: str | None


@dataclass(frozen=True, slots=True)
class RagEvaluationItem:
    """質問IDを付与したRAG回答評価単位。"""

    query_id: str
    query_type: str
    answer: RagAnswer


@dataclass(frozen=True, slots=True)
class RagEvaluationSummary:
    """複数質問のRAG生成集計。"""

    query_count: int
    generation_success_count: int
    generation_failed_count: int
    no_context_count: int
    answers_with_citations: int
    answers_without_citations: int
    answers_with_unknown_citations: int
    insufficient_evidence_answers: int
    low_confidence_abstention_count: int
    answer_verification_attempt_count: int
    answer_verification_succeeded_count: int
    answer_verification_revised_count: int
    mean_retrieval_seconds: float
    mean_context_build_seconds: float
    mean_generation_seconds: float
    p95_generation_seconds: float
    mean_total_seconds: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    total_tokens: int


@dataclass(frozen=True, slots=True)
class RagEvaluationResult:
    """RAGバッチ評価の回答と集計。"""

    items: tuple[RagEvaluationItem, ...]
    summary: RagEvaluationSummary
    manifest: dict[str, JsonValue]
