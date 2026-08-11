"""チャンク検索結果から原本候補を選び、文書階層の順位を構築する。"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from signate_drive_rag.retrieval.models import SearchResult
from signate_drive_rag.retrieval.rrf import fuse_rankings
from signate_drive_rag.retrieval.source_catalog import SourceResolution

DOCUMENT_CHANNEL = "document"
DOCUMENT_INTERNAL_CHANNEL = "document_internal"
INFERRED_DOCUMENT_RELATION = "retrieval_candidate"


@dataclass(frozen=True, slots=True)
class DocumentCandidate:
    """複数のチャンク検索チャネルから選ばれた原本候補。"""

    rank: int
    relative_path: str
    score: float
    channel_ranks: dict[str, int]


def rank_candidate_documents(
    channel_results: Mapping[str, tuple[SearchResult, ...]],
    *,
    top_k: int,
    rrf_k: int,
) -> tuple[DocumentCandidate, ...]:
    """各チャネルの最上位チャンクを使って原本単位のRRF順位を返す。"""
    if top_k <= 0:
        raise ValueError("文書候補のtop_kは1以上である必要があります。")
    if rrf_k <= 0:
        raise ValueError("文書候補のrrf_kは1以上である必要があります。")

    path_rankings = {
        channel: _unique_paths(results) for channel, results in channel_results.items() if results
    }
    fused = fuse_rankings(path_rankings, rrf_k=rrf_k)
    return tuple(
        DocumentCandidate(
            rank=rank,
            relative_path=result.item_id,
            score=result.score,
            channel_ranks=result.channel_ranks,
        )
        for rank, result in enumerate(fused[:top_k], start=1)
    )


def candidate_resolution(
    candidates: tuple[DocumentCandidate, ...],
) -> SourceResolution:
    """推定した原本候補を内部検索用の解決結果へ変換する。"""
    paths = tuple(candidate.relative_path for candidate in candidates)
    return SourceResolution(
        primary_paths=paths,
        related_paths=(),
        relation_by_path=MappingProxyType({path: INFERRED_DOCUMENT_RELATION for path in paths}),
    )


def document_chunk_ranking(
    candidates: tuple[DocumentCandidate, ...],
    results_by_chunk_id: Mapping[str, SearchResult],
) -> tuple[str, ...]:
    """文書順位を、文書内の既存候補チャンクへ決定的に展開する。"""
    document_rank = {candidate.relative_path: candidate.rank for candidate in candidates}
    matched = (
        result for result in results_by_chunk_id.values() if result.relative_path in document_rank
    )
    return tuple(
        result.chunk_id
        for result in sorted(
            matched,
            key=lambda result: (
                document_rank[result.relative_path],
                min(result.channel_ranks.values(), default=result.rank),
                result.rank,
                result.relative_path.casefold(),
                result.chunk_id,
            ),
        )
    )


def _unique_paths(results: tuple[SearchResult, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(result.relative_path for result in results))
