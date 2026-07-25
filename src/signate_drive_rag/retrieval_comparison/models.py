"""検索評価比較で使用するモデル。"""

from dataclasses import dataclass

from signate_drive_rag.domain.extracted_document import JsonValue


@dataclass(frozen=True, slots=True)
class QueryRetrieverDiff:
    """1質問に対する検索器間の差分。"""

    query_id: str
    query: str
    query_type: str
    bm25_top_paths: tuple[str, ...]
    dense_top_paths: tuple[str, ...]
    top1_same: bool
    top5_overlap_count: int
    top5_jaccard: float
    bm25_only_paths: tuple[str, ...]
    dense_only_paths: tuple[str, ...]
    bm25_top1: dict[str, JsonValue] | None
    dense_top1: dict[str, JsonValue] | None


@dataclass(frozen=True, slots=True)
class RetrieverComparisonSummary:
    """検索器比較の集計情報。"""

    query_count: int
    compared_queries: int
    top1_same_count: int
    top1_same_rate: float
    mean_top5_overlap_count: float
    mean_top5_jaccard: float


@dataclass(frozen=True, slots=True)
class RetrieverComparisonResult:
    """検索器比較の成果物一式。"""

    summary: RetrieverComparisonSummary
    query_diffs: tuple[QueryRetrieverDiff, ...]
