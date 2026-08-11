"""Dense検索とBM25検索を決定的に統合する。"""

from pathlib import PurePosixPath

from signate_drive_rag.retrieval.bm25_retriever import Retriever, SearchInputError
from signate_drive_rag.retrieval.code_analysis import (
    CODE_ANALYSIS_CHANNEL,
    PythonCodeQueryEngine,
)
from signate_drive_rag.retrieval.evidence_graph import (
    EvidenceGraph,
    EvidenceGraphExpander,
)
from signate_drive_rag.retrieval.evidence_neighborhood import (
    NEIGHBOR_SEED_LIMIT,
    EvidenceNeighborhoodExpander,
)
from signate_drive_rag.retrieval.hierarchical import (
    DOCUMENT_INTERNAL_CHANNEL,
    candidate_resolution,
    rank_candidate_documents,
)
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.relation_graph import (
    DocumentRelationGraph,
    RelationGraphExpander,
)
from signate_drive_rag.retrieval.rrf import RrfResult, fuse_rankings
from signate_drive_rag.retrieval.source_catalog import SOURCE_FILE_CHANNEL, SourceCatalog
from signate_drive_rag.retrieval.source_hints import (
    PathSourceMatch,
    QuerySourceHints,
    compact_text,
    extract_query_source_hints,
    match_source_path,
)
from signate_drive_rag.retrieval.structural_query import (
    STRUCTURAL_QUERY_CHANNEL,
    StructuralQueryEngine,
)
from signate_drive_rag.retrieval.structured_data import (
    STRUCTURED_DATA_CHANNEL,
    StructuredDataQueryEngine,
)
from signate_drive_rag.retrieval.styled_text import (
    STYLE_EXTRACTION_CHANNEL,
    StyleExtractionQueryEngine,
)
from signate_drive_rag.retrieval.version_comparison import (
    VERSION_COMPARISON_CHANNEL,
    VersionComparisonQueryEngine,
)

DENSE_CHANNEL = "dense"
BM25_CHANNEL = "bm25"
PATH_CHANNEL = "path"
STRONG_PATH_RANK_MAX = 5
SOURCE_REFERENCE_TOP_K = 20
CANDIDATE_EXPANSION_DIVISOR = 5


class HybridRetriever:
    """Dense・BM25・明示ファイル名一致をRRFで統合するRetriever。"""

    def __init__(
        self,
        dense_retriever: Retriever,
        bm25_retriever: Retriever,
        *,
        source_records: tuple[LexicalRecord, ...] = (),
        relation_graph: DocumentRelationGraph | None = None,
        evidence_graph: EvidenceGraph | None = None,
        candidate_multiplier: int = 5,
        rrf_k: int = 60,
        hierarchical_document_limit: int = 5,
    ) -> None:
        """統合候補数とRRF設定を検証して保持する。"""
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplierは1以上である必要があります。")
        if rrf_k <= 0:
            raise ValueError("rrf_kは1以上である必要があります。")
        if hierarchical_document_limit <= 0:
            raise ValueError("hierarchical_document_limitは1以上である必要があります。")
        self._dense_retriever = dense_retriever
        self._bm25_retriever = bm25_retriever
        self._source_records = source_records
        self._source_catalog = SourceCatalog(source_records)
        self._structured_data_engine = StructuredDataQueryEngine(self._source_catalog)
        self._code_query_engine = PythonCodeQueryEngine(self._source_catalog)
        self._style_query_engine = StyleExtractionQueryEngine(self._source_catalog)
        self._structural_query_engine = StructuralQueryEngine(self._source_catalog)
        self._version_comparison_engine = VersionComparisonQueryEngine(self._source_catalog)
        self._neighborhood_expander = EvidenceNeighborhoodExpander(source_records)
        if evidence_graph is not None:
            self._graph_expander: EvidenceGraphExpander | RelationGraphExpander | None = (
                EvidenceGraphExpander(evidence_graph, source_records)
            )
        elif relation_graph is not None:
            self._graph_expander = RelationGraphExpander(relation_graph, source_records)
        else:
            self._graph_expander = None
        self._source_reference_lines_by_label: dict[str, tuple[str, ...]] = {}
        self._candidate_multiplier = candidate_multiplier
        self._rrf_k = rrf_k
        self._hierarchical_document_limit = hierarchical_document_limit

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """両Retrieverの候補を取得し、外側のRRF順位を返す。"""
        return self._search(query, top_k=top_k, include_candidate_expansions=False)

    def search_candidates(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """RRF順位へ文書内・前後チャンク候補を加えて再ランキングへ渡す。"""
        return self._search(query, top_k=top_k, include_candidate_expansions=True)

    def _search(
        self,
        query: str,
        *,
        top_k: int,
        include_candidate_expansions: bool,
    ) -> tuple[SearchResult, ...]:
        """派生候補をRRF票にせず、必要な呼出しだけへ追加する。"""
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        if query.strip() == "":
            raise SearchInputError("queryは空にできません。")

        candidate_count = max(top_k * self._candidate_multiplier, top_k)
        source_resolution = self._source_catalog.resolve(query)
        structured_results = self._structured_data_engine.search(
            query,
            resolution=source_resolution,
        )
        code_results = self._code_query_engine.search(
            query,
            resolution=source_resolution,
        )
        style_results = self._style_query_engine.search(
            query,
            resolution=source_resolution,
        )
        structural_results = self._structural_query_engine.search(
            query,
            resolution=source_resolution,
        )
        version_comparison_results = self._version_comparison_engine.search(
            query,
            resolution=source_resolution,
        )
        dense_results = self._dense_retriever.search(query, candidate_count)
        bm25_results = self._bm25_retriever.search(query, candidate_count)
        if source_resolution.primary_paths:
            source_result_channel = SOURCE_FILE_CHANNEL
            source_results = self._source_catalog.search(
                query,
                top_k=candidate_count,
                resolution=source_resolution,
            )
        elif include_candidate_expansions and self._source_records:
            source_result_channel = DOCUMENT_INTERNAL_CHANNEL
            document_candidates = rank_candidate_documents(
                {
                    DENSE_CHANNEL: dense_results,
                    BM25_CHANNEL: bm25_results,
                },
                top_k=self._hierarchical_document_limit,
                rrf_k=self._rrf_k,
            )
            source_results = self._source_catalog.search(
                query,
                top_k=candidate_count,
                resolution=candidate_resolution(document_candidates),
                channel=DOCUMENT_INTERNAL_CHANNEL,
            )
        else:
            source_result_channel = DOCUMENT_INTERNAL_CHANNEL
            source_results = ()
        neighbor_results = (
            self._neighborhood_expander.expand(
                (
                    *dense_results[:NEIGHBOR_SEED_LIMIT],
                    *bm25_results[:NEIGHBOR_SEED_LIMIT],
                    *source_results[:NEIGHBOR_SEED_LIMIT],
                ),
                top_k=candidate_count,
            )
            if include_candidate_expansions
            else ()
        )
        graph_results = (
            self._graph_expander.expand(
                query,
                (
                    *source_results[:NEIGHBOR_SEED_LIMIT],
                    *dense_results[:NEIGHBOR_SEED_LIMIT],
                    *bm25_results[:NEIGHBOR_SEED_LIMIT],
                ),
                top_k=candidate_count,
            )
            if include_candidate_expansions and self._graph_expander is not None
            else ()
        )
        result_by_chunk_id = _result_by_chunk_id(
            dense_results,
            bm25_results,
            source_results,
            structured_results,
            code_results,
            style_results,
            structural_results,
            version_comparison_results,
            neighbor_results,
            graph_results,
        )
        if not result_by_chunk_id:
            return ()

        hints = extract_query_source_hints(query)
        source_matches = _candidate_source_matches(
            hints,
            result_by_chunk_id,
            source_reference_lines=self._source_reference_lines(hints.source_label),
        )
        allowed_chunk_ids = _source_aligned_chunk_ids(source_matches)
        if source_resolution.primary_paths:
            resolved_paths = frozenset(source_resolution.all_paths)
            allowed_chunk_ids = frozenset(
                chunk_id
                for chunk_id, result in result_by_chunk_id.items()
                if result.relative_path in resolved_paths
            )
            # グラフ候補は再ランキング専用なので、解決済み原本の制限とは別に保持する。
            allowed_chunk_ids |= frozenset(result.chunk_id for result in graph_results)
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
        source_results = tuple(
            result for result in source_results if result.chunk_id in allowed_chunk_ids
        )
        structured_results = tuple(
            result for result in structured_results if result.chunk_id in allowed_chunk_ids
        )
        code_results = tuple(
            result for result in code_results if result.chunk_id in allowed_chunk_ids
        )
        style_results = tuple(
            result for result in style_results if result.chunk_id in allowed_chunk_ids
        )
        structural_results = tuple(
            result for result in structural_results if result.chunk_id in allowed_chunk_ids
        )
        version_comparison_results = tuple(
            result for result in version_comparison_results if result.chunk_id in allowed_chunk_ids
        )
        neighbor_results = tuple(
            result for result in neighbor_results if result.chunk_id in allowed_chunk_ids
        )
        graph_results = tuple(
            result for result in graph_results if result.chunk_id in allowed_chunk_ids
        )
        channel_rankings: dict[str, tuple[str, ...]] = {
            DENSE_CHANNEL: tuple(result.chunk_id for result in dense_results),
            BM25_CHANNEL: tuple(result.chunk_id for result in bm25_results),
        }
        if source_results and source_result_channel == SOURCE_FILE_CHANNEL:
            channel_rankings[source_result_channel] = tuple(
                result.chunk_id for result in source_results
            )
        if structured_results:
            channel_rankings[STRUCTURED_DATA_CHANNEL] = tuple(
                result.chunk_id for result in structured_results
            )
        if code_results:
            channel_rankings[CODE_ANALYSIS_CHANNEL] = tuple(
                result.chunk_id for result in code_results
            )
        if style_results:
            channel_rankings[STYLE_EXTRACTION_CHANNEL] = tuple(
                result.chunk_id for result in style_results
            )
        if structural_results:
            channel_rankings[STRUCTURAL_QUERY_CHANNEL] = tuple(
                result.chunk_id for result in structural_results
            )
        if version_comparison_results:
            channel_rankings[VERSION_COMPARISON_CHANNEL] = tuple(
                result.chunk_id for result in version_comparison_results
            )
        primary_source_results = (
            source_results if source_result_channel == SOURCE_FILE_CHANNEL else ()
        )
        path_ranking = _path_ranking(
            result_by_chunk_id,
            source_matches=source_matches,
            dense_results=dense_results,
            bm25_results=bm25_results,
            source_results=primary_source_results,
            structured_results=structured_results,
            code_results=code_results,
            style_results=style_results,
            structural_results=structural_results,
            version_comparison_results=version_comparison_results,
        )
        if path_ranking:
            channel_rankings[PATH_CHANNEL] = path_ranking

        fused_results = fuse_rankings(channel_rankings, rrf_k=self._rrf_k)
        if path_ranking:
            fused_results = tuple(sorted(fused_results, key=_hybrid_source_sort_key))
        primary_results = tuple(
            _search_result(
                rank=rank,
                fused_score=fused_result.score,
                channel_ranks=fused_result.channel_ranks,
                source=result_by_chunk_id[fused_result.item_id],
            )
            for rank, fused_result in enumerate(fused_results[:top_k], start=1)
        )
        if not include_candidate_expansions:
            return primary_results

        expansion_limit = max(1, top_k // CANDIDATE_EXPANSION_DIVISOR)
        candidate_only_results = _candidate_only_results(
            (source_results if source_result_channel == DOCUMENT_INTERNAL_CHANNEL else ()),
            neighbor_results,
            graph_results,
            excluded_chunk_ids=frozenset(result.chunk_id for result in primary_results),
            limit=expansion_limit,
        )
        return (
            *primary_results,
            *(
                _candidate_only_result(
                    source,
                    rank=len(primary_results) + offset,
                )
                for offset, source in enumerate(candidate_only_results, start=1)
            ),
        )

    def _source_reference_lines(self, source_label: str | None) -> tuple[str, ...]:
        """パスで解けない略称を文書内の対応記述から解決する。"""
        if source_label is None or not self._source_records:
            return ()
        compact_label = compact_text(source_label)
        if compact_label == "":
            return ()
        cached = self._source_reference_lines_by_label.get(compact_label)
        if cached is not None:
            return cached

        reference_results = self._bm25_retriever.search(
            source_label,
            top_k=SOURCE_REFERENCE_TOP_K,
        )
        lines = tuple(
            line
            for result in reference_results
            for line in result.text.splitlines()
            if compact_label in compact_text(line)
        )
        # 補助検索で拾えない表記だけは、解決漏れを避けるため索引本文へ戻る。
        if not lines:
            lines = tuple(
                line
                for record in self._source_records
                for line in record.text.splitlines()
                if compact_label in compact_text(line)
            )
        self._source_reference_lines_by_label[compact_label] = lines
        return lines


def _candidate_source_matches(
    hints: QuerySourceHints,
    result_by_chunk_id: dict[str, SearchResult],
    *,
    source_reference_lines: tuple[str, ...] = (),
) -> dict[str, PathSourceMatch]:
    matches = {
        chunk_id: match_source_path(hints, result.relative_path)
        for chunk_id, result in result_by_chunk_id.items()
    }
    if hints.source_label is None:
        return matches

    # パスへ正式名称が直接一致する場合は、別名記述による一致範囲の拡大が誤混入を招く。
    if any(match.source_label_matches for match in matches.values()):
        return matches

    group_by_chunk_id = _source_group_by_chunk_id(result_by_chunk_id)
    compact_label = compact_text(hints.source_label)
    alias_groups = {
        group_by_chunk_id[chunk_id]
        for chunk_id, result in result_by_chunk_id.items()
        if compact_label != "" and compact_label in compact_text(result.text)
    }
    alias_groups.update(
        _groups_referenced_by_lines(
            frozenset(group_by_chunk_id.values()),
            source_reference_lines,
        )
    )
    if not alias_groups:
        return matches

    return {
        chunk_id: (
            match
            if match.source_label_matches or group_by_chunk_id[chunk_id] not in alias_groups
            else PathSourceMatch(
                source_label_matches=True,
                filename_matches=match.filename_matches,
                extension_matches=match.extension_matches,
                score=match.score + 100,
            )
        )
        for chunk_id, match in matches.items()
    }


def _groups_referenced_by_lines(
    groups: frozenset[str],
    reference_lines: tuple[str, ...],
) -> set[str]:
    """略称と同じ行に現れる組織名を候補パスへ結び付ける。"""
    compact_lines = tuple(compact_text(line) for line in reference_lines)
    return {
        group
        for group in groups
        if (
            len(compact_text(PurePosixPath(group).name)) >= 4
            and any(compact_text(PurePosixPath(group).name) in line for line in compact_lines)
        )
    }


def _source_group_by_chunk_id(
    result_by_chunk_id: dict[str, SearchResult],
) -> dict[str, str]:
    parts_by_chunk_id = {
        chunk_id: PurePosixPath(result.relative_path.replace("\\", "/")).parts
        for chunk_id, result in result_by_chunk_id.items()
    }
    second_parts_by_root: dict[str, set[str]] = {}
    for parts in parts_by_chunk_id.values():
        if len(parts) >= 2:
            second_parts_by_root.setdefault(parts[0], set()).add(parts[1])

    return {
        chunk_id: "/".join(
            parts[
                : 2
                if len(parts) >= 2 and len(second_parts_by_root.get(parts[0], set())) >= 2
                else 1
            ]
        )
        for chunk_id, parts in parts_by_chunk_id.items()
    }


def _hybrid_source_sort_key(result: RrfResult) -> tuple[int, int, float, int, str]:
    path_rank = result.channel_ranks.get(PATH_CHANNEL)
    has_strong_path = path_rank is not None and path_rank <= STRONG_PATH_RANK_MAX
    return (
        0 if has_strong_path else 1,
        path_rank if has_strong_path and path_rank is not None else STRONG_PATH_RANK_MAX + 1,
        -result.score,
        min(result.channel_ranks.values()),
        result.item_id,
    )


def _result_by_chunk_id(
    dense_results: tuple[SearchResult, ...],
    bm25_results: tuple[SearchResult, ...],
    source_results: tuple[SearchResult, ...] = (),
    structured_results: tuple[SearchResult, ...] = (),
    code_results: tuple[SearchResult, ...] = (),
    style_results: tuple[SearchResult, ...] = (),
    structural_results: tuple[SearchResult, ...] = (),
    version_comparison_results: tuple[SearchResult, ...] = (),
    neighbor_results: tuple[SearchResult, ...] = (),
    graph_results: tuple[SearchResult, ...] = (),
) -> dict[str, SearchResult]:
    """同一chunkはDense側を優先し、原本情報を1件へ正規化する。"""
    results = {result.chunk_id: result for result in graph_results}
    results.update({result.chunk_id: result for result in neighbor_results})
    results.update({result.chunk_id: result for result in bm25_results})
    results.update({result.chunk_id: result for result in dense_results})
    results.update({result.chunk_id: result for result in source_results})
    results.update({result.chunk_id: result for result in structured_results})
    results.update({result.chunk_id: result for result in code_results})
    results.update({result.chunk_id: result for result in style_results})
    results.update({result.chunk_id: result for result in structural_results})
    results.update({result.chunk_id: result for result in version_comparison_results})
    return results


def _path_ranking(
    result_by_chunk_id: dict[str, SearchResult],
    *,
    source_matches: dict[str, PathSourceMatch],
    dense_results: tuple[SearchResult, ...],
    bm25_results: tuple[SearchResult, ...],
    source_results: tuple[SearchResult, ...] = (),
    structured_results: tuple[SearchResult, ...] = (),
    code_results: tuple[SearchResult, ...] = (),
    style_results: tuple[SearchResult, ...] = (),
    structural_results: tuple[SearchResult, ...] = (),
    version_comparison_results: tuple[SearchResult, ...] = (),
) -> tuple[str, ...]:
    """質問の原本手掛かりと一致した候補を強度順に返す。"""
    source_ranks: dict[str, list[int]] = {}
    for results in (
        dense_results,
        bm25_results,
        source_results,
        structured_results,
        code_results,
        style_results,
        structural_results,
        version_comparison_results,
    ):
        for rank, result in enumerate(results, start=1):
            source_ranks.setdefault(result.chunk_id, []).append(rank)
    matched = [
        result_by_chunk_id[chunk_id]
        for chunk_id in source_ranks
        if source_matches[chunk_id].score > 0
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


def _candidate_only_results(
    document_results: tuple[SearchResult, ...],
    neighbor_results: tuple[SearchResult, ...],
    graph_results: tuple[SearchResult, ...] = (),
    *,
    excluded_chunk_ids: frozenset[str],
    limit: int,
) -> tuple[SearchResult, ...]:
    """相関する派生経路を票にせず、両経路から候補を均等に残す。"""
    ordered: list[SearchResult] = []
    position_by_chunk_id: dict[str, int] = {}
    result_groups = (document_results, neighbor_results, graph_results)
    for position in range(max((len(results) for results in result_groups), default=0)):
        for results in result_groups:
            if position >= len(results):
                continue
            result = results[position]
            if result.chunk_id in excluded_chunk_ids:
                continue
            existing_position = position_by_chunk_id.get(result.chunk_id)
            if existing_position is not None:
                ordered[existing_position] = _merge_candidate_only_result(
                    ordered[existing_position], result
                )
                continue
            if len(ordered) >= limit:
                continue
            position_by_chunk_id[result.chunk_id] = len(ordered)
            ordered.append(result)
        if len(ordered) >= limit:
            break
    return tuple(ordered)


def _merge_candidate_only_result(
    first: SearchResult,
    second: SearchResult,
) -> SearchResult:
    """同じ派生候補の経路情報を診断用に統合する。"""
    return SearchResult(
        rank=first.rank,
        chunk_id=first.chunk_id,
        relative_path=first.relative_path,
        locator=first.locator,
        parser_name=first.parser_name,
        unit_type=first.unit_type,
        score=0.0,
        channel_ranks={**first.channel_ranks, **second.channel_ranks},
        text=first.text,
        metadata={**first.metadata, **second.metadata},
    )


def _candidate_only_result(source: SearchResult, *, rank: int) -> SearchResult:
    """派生経路を保持しつつ、検索scoreを加点しない候補へ変換する。"""
    metadata = dict(source.metadata)
    metadata["candidate_only"] = True
    return SearchResult(
        rank=rank,
        chunk_id=source.chunk_id,
        relative_path=source.relative_path,
        locator=source.locator,
        parser_name=source.parser_name,
        unit_type=source.unit_type,
        score=0.0,
        channel_ranks=dict(source.channel_ranks),
        text=source.text,
        metadata=metadata,
    )
