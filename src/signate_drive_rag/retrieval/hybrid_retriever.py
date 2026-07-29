"""Dense検索とBM25検索を決定的に統合する。"""

from signate_drive_rag.retrieval.bm25_retriever import Retriever, SearchInputError
from signate_drive_rag.retrieval.models import SearchResult
from signate_drive_rag.retrieval.rrf import fuse_rankings
from signate_drive_rag.retrieval.source_hints import (
    PathSourceMatch,
    extract_query_source_hints,
    match_source_path,
)

DENSE_CHANNEL = "dense"
BM25_CHANNEL = "bm25"
PATH_CHANNEL = "path"


class HybridRetriever:
    """Dense・BM25・明示ファイル名一致をRRFで統合するRetriever。"""

    def __init__(
        self,
        dense_retriever: Retriever,
        bm25_retriever: Retriever,
        *,
        candidate_multiplier: int = 5,
        rrf_k: int = 60,
    ) -> None:
        """統合候補数とRRF設定を検証して保持する。"""
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplierは1以上である必要があります。")
        if rrf_k <= 0:
            raise ValueError("rrf_kは1以上である必要があります。")
        self._dense_retriever = dense_retriever
        self._bm25_retriever = bm25_retriever
        self._candidate_multiplier = candidate_multiplier
        self._rrf_k = rrf_k

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """両Retrieverの候補を取得し、外側のRRF順位を返す。"""
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        if query.strip() == "":
            raise SearchInputError("queryは空にできません。")

        candidate_count = max(top_k * self._candidate_multiplier, top_k)
        dense_results = self._dense_retriever.search(query, candidate_count)
        bm25_results = self._bm25_retriever.search(query, candidate_count)
        result_by_chunk_id = _result_by_chunk_id(dense_results, bm25_results)
        if not result_by_chunk_id:
            return ()

        source_matches = {
            chunk_id: match_source_path(
                extract_query_source_hints(query),
                result.relative_path,
            )
            for chunk_id, result in result_by_chunk_id.items()
        }
        allowed_chunk_ids = _source_aligned_chunk_ids(source_matches)
        result_by_chunk_id = {
            chunk_id: result
            for chunk_id, result in result_by_chunk_id.items()
            if chunk_id in allowed_chunk_ids
        }
        dense_results = tuple(
            result for result in dense_results if result.chunk_id in allowed_chunk_ids
        )
        bm25_results = tuple(
            result for result in bm25_results if result.chunk_id in allowed_chunk_ids
        )
        channel_rankings: dict[str, tuple[str, ...]] = {
            DENSE_CHANNEL: tuple(result.chunk_id for result in dense_results),
            BM25_CHANNEL: tuple(result.chunk_id for result in bm25_results),
        }
        path_ranking = _path_ranking(
            result_by_chunk_id,
            source_matches=source_matches,
            dense_results=dense_results,
            bm25_results=bm25_results,
        )
        if path_ranking:
            channel_rankings[PATH_CHANNEL] = path_ranking

        fused_results = fuse_rankings(channel_rankings, rrf_k=self._rrf_k)
        return tuple(
            _search_result(
                rank=rank,
                fused_score=fused_result.score,
                channel_ranks=fused_result.channel_ranks,
                source=result_by_chunk_id[fused_result.item_id],
            )
            for rank, fused_result in enumerate(fused_results[:top_k], start=1)
        )


def _result_by_chunk_id(
    dense_results: tuple[SearchResult, ...],
    bm25_results: tuple[SearchResult, ...],
) -> dict[str, SearchResult]:
    """同一chunkはDense側を優先し、原本情報を1件へ正規化する。"""
    results = {result.chunk_id: result for result in bm25_results}
    results.update({result.chunk_id: result for result in dense_results})
    return results


def _path_ranking(
    result_by_chunk_id: dict[str, SearchResult],
    *,
    source_matches: dict[str, PathSourceMatch],
    dense_results: tuple[SearchResult, ...],
    bm25_results: tuple[SearchResult, ...],
) -> tuple[str, ...]:
    """質問の原本手掛かりと一致した候補を強度順に返す。"""
    source_ranks: dict[str, list[int]] = {}
    for results in (dense_results, bm25_results):
        for rank, result in enumerate(results, start=1):
            source_ranks.setdefault(result.chunk_id, []).append(rank)
    matched = [
        result
        for result in result_by_chunk_id.values()
        if source_matches[result.chunk_id].score > 0
    ]
    if not matched:
        return ()
    strongest_score = max(source_matches[result.chunk_id].score for result in matched)
    strongest_matches = [
        result for result in matched if source_matches[result.chunk_id].score == strongest_score
    ]
    return tuple(
        result.chunk_id
        for result in sorted(
            strongest_matches,
            key=lambda result: (
                -source_matches[result.chunk_id].score,
                min(source_ranks[result.chunk_id]),
                result.relative_path.casefold(),
                result.chunk_id,
            ),
        )
    )


def _source_aligned_chunk_ids(
    source_matches: dict[str, PathSourceMatch],
) -> frozenset[str]:
    """組織名とファイル名の両方が解決できた場合だけ候補を限定する。"""
    has_source_label_match = any(match.source_label_matches for match in source_matches.values())
    has_filename_match = any(match.filename_matches for match in source_matches.values())
    if not has_source_label_match or not has_filename_match:
        return frozenset(source_matches)

    aligned = {
        chunk_id
        for chunk_id, match in source_matches.items()
        if match.source_label_matches and match.filename_matches
    }
    # 積集合が空なら質問表現の誤抽出を疑い、候補を失わないsoft boostへ戻す。
    return frozenset(aligned or source_matches)


def _search_result(
    *,
    rank: int,
    fused_score: float,
    channel_ranks: dict[str, int],
    source: SearchResult,
) -> SearchResult:
    return SearchResult(
        rank=rank,
        chunk_id=source.chunk_id,
        relative_path=source.relative_path,
        locator=source.locator,
        parser_name=source.parser_name,
        unit_type=source.unit_type,
        score=fused_score,
        channel_ranks=channel_ranks,
        text=source.text,
        metadata=source.metadata,
    )
