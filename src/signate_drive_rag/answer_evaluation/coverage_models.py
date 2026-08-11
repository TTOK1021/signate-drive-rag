"""正解根拠が抽出・チャンク成果物へ保存された範囲を表すモデル。"""

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from signate_drive_rag.domain.extracted_document import JsonValue

CoverageStatus: TypeAlias = Literal[
    "direct_chunk",
    "same_document",
    "distributed_documents",
    "partial_evidence",
    "derivation_required",
    "visual_relation_required",
    "not_found",
]


@dataclass(frozen=True, slots=True)
class CorpusCoverageHit:
    """正解表現またはその構成要素が見つかった原本位置。"""

    relative_path: str
    locator: str | None
    parser_name: str
    unit_type: str
    coverage: float
    path_match_score: int
    matched_elements: tuple[str, ...]
    text_preview: str


@dataclass(frozen=True, slots=True)
class CorpusCoverageItem:
    """1問に対する抽出・チャンク段階の正解根拠保存状況。"""

    index: int
    question: str
    reference_answer: str
    question_tags: tuple[str, ...]
    status: CoverageStatus
    recommended_capability: str | None
    maximum_document_coverage: float
    maximum_chunk_coverage: float
    corpus_coverage: float
    source_aligned_direct_hit: bool
    metadata_signals: tuple[str, ...]
    document_hits: tuple[CorpusCoverageHit, ...]
    chunk_hits: tuple[CorpusCoverageHit, ...]


@dataclass(frozen=True, slots=True)
class CorpusCoverageSummary:
    """正解根拠保存状況の集計。"""

    question_count: int
    direct_chunk_count: int
    same_document_count: int
    distributed_documents_count: int
    partial_evidence_count: int
    derivation_required_count: int
    visual_relation_required_count: int
    not_found_count: int
    source_aligned_direct_count: int
    by_status: dict[str, int]
    by_recommended_capability: dict[str, int]
    references_sha256: str
    documents_sha256: str
    chunks_sha256: str
    metadata_signal_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CorpusCoverageResult:
    """正解根拠保存監査の質問別結果と集計。"""

    items: tuple[CorpusCoverageItem, ...]
    summary: CorpusCoverageSummary
    settings: dict[str, JsonValue]
