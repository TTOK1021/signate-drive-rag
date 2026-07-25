"""BM25検索結果を複数質問で評価する処理。"""

import statistics
from collections import Counter, defaultdict
from typing import cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval import Retriever
from signate_drive_rag.retrieval.models import SearchResult
from signate_drive_rag.search_evaluation.models import (
    EvaluatedSearchResult,
    ExpectedRelevantResult,
    QueryEvaluationResult,
    SearchEvaluationQuery,
    SearchEvaluationResult,
    SearchEvaluationSummary,
)


def is_expected_match(
    search_result: SearchResult | EvaluatedSearchResult,
    expected: ExpectedRelevantResult,
) -> bool:
    """検索結果が評価用期待結果に一致するか判定する。"""
    if search_result.relative_path != expected.relative_path:
        return False
    if expected.locator is None:
        return True
    return search_result.locator == expected.locator


class SearchEvaluationService:
    """複数質問に対して検索を実行し、検索性能を評価する。"""

    def __init__(self, retriever: Retriever) -> None:
        """検索器を1つだけ保持する。"""
        self._retriever = retriever

    def evaluate(
        self,
        queries: tuple[SearchEvaluationQuery, ...],
        *,
        top_k: int,
        index_source_sha256: str,
        query_file_sha256: str,
        candidate_multiplier: int,
        rrf_k: int,
        preview_chars: int,
        report_results_per_query: int,
        retriever_name: str = "bm25",
    ) -> SearchEvaluationResult:
        """質問入力順に検索し、質問単位と全体の指標を計算する。"""
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        query_results = tuple(self._evaluate_query(query, top_k=top_k) for query in queries)
        summary = _build_summary(
            query_results,
            index_source_sha256=index_source_sha256,
            query_file_sha256=query_file_sha256,
            top_k=top_k,
            candidate_multiplier=candidate_multiplier,
            rrf_k=rrf_k,
            preview_chars=preview_chars,
            report_results_per_query=report_results_per_query,
            retriever_name=retriever_name,
        )
        return SearchEvaluationResult(query_results=query_results, summary=summary)

    def _evaluate_query(
        self,
        query: SearchEvaluationQuery,
        *,
        top_k: int,
    ) -> QueryEvaluationResult:
        """1質問の検索結果に評価情報を付ける。"""
        search_results = self._retriever.search(query.query, top_k=top_k)
        timing = _last_timing_record(self._retriever)
        evaluated_results = tuple(
            _to_evaluated_result(
                search_result,
                expected_relevant=query.expected_relevant,
            )
            for search_result in search_results
        )
        is_auto_evaluated = len(query.expected_relevant) > 0
        if not is_auto_evaluated:
            return QueryEvaluationResult(
                query_id=query.query_id,
                query=query.query,
                query_type=query.query_type,
                is_auto_evaluated=False,
                hit_at_1=None,
                hit_at_3=None,
                hit_at_5=None,
                hit_at_10=None,
                first_relevant_rank=None,
                reciprocal_rank=None,
                results=evaluated_results,
                notes=query.notes,
                timing=timing,
            )

        first_relevant_rank = _first_relevant_rank(evaluated_results)
        reciprocal_rank = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
        return QueryEvaluationResult(
            query_id=query.query_id,
            query=query.query,
            query_type=query.query_type,
            is_auto_evaluated=True,
            hit_at_1=_hit_at(first_relevant_rank, 1),
            hit_at_3=_hit_at(first_relevant_rank, 3),
            hit_at_5=_hit_at(first_relevant_rank, 5),
            hit_at_10=_hit_at(first_relevant_rank, 10),
            first_relevant_rank=first_relevant_rank,
            reciprocal_rank=reciprocal_rank,
            results=evaluated_results,
            notes=query.notes,
            timing=timing,
        )


def _to_evaluated_result(
    search_result: SearchResult,
    *,
    expected_relevant: tuple[ExpectedRelevantResult, ...],
) -> EvaluatedSearchResult:
    """既存SearchResultへ一致判定だけを付与する。"""
    return EvaluatedSearchResult(
        rank=search_result.rank,
        chunk_id=search_result.chunk_id,
        relative_path=search_result.relative_path,
        locator=search_result.locator,
        parser_name=search_result.parser_name,
        unit_type=search_result.unit_type,
        score=search_result.score,
        channel_ranks=search_result.channel_ranks,
        text=search_result.text,
        metadata=search_result.metadata,
        is_expected_match=any(
            is_expected_match(search_result, expected) for expected in expected_relevant
        ),
    )


def _first_relevant_rank(results: tuple[EvaluatedSearchResult, ...]) -> int | None:
    """最初に関連結果が現れる順位を返す。"""
    for result in results:
        if result.is_expected_match:
            return result.rank
    return None


def _hit_at(first_relevant_rank: int | None, k: int) -> bool:
    """指定順位以内に関連結果があるか判定する。"""
    return first_relevant_rank is not None and first_relevant_rank <= k


def _build_summary(
    query_results: tuple[QueryEvaluationResult, ...],
    *,
    index_source_sha256: str,
    query_file_sha256: str,
    top_k: int,
    candidate_multiplier: int,
    rrf_k: int,
    preview_chars: int,
    report_results_per_query: int,
    retriever_name: str,
) -> SearchEvaluationSummary:
    """質問単位の結果から全体サマリーを構築する。"""
    auto_results = tuple(result for result in query_results if result.is_auto_evaluated)
    auto_count = len(auto_results)
    hit_at_1_count = sum(1 for result in auto_results if result.hit_at_1)
    hit_at_3_count = sum(1 for result in auto_results if result.hit_at_3)
    hit_at_5_count = sum(1 for result in auto_results if result.hit_at_5)
    hit_at_10_count = sum(1 for result in auto_results if result.hit_at_10)
    reciprocal_rank_sum = sum(
        0.0 if result.reciprocal_rank is None else result.reciprocal_rank for result in auto_results
    )
    return SearchEvaluationSummary(
        total_queries=len(query_results),
        auto_evaluated_queries=auto_count,
        manual_review_queries=len(query_results) - auto_count,
        hit_at_1_count=hit_at_1_count,
        hit_at_1_rate=_rate(hit_at_1_count, auto_count),
        hit_at_3_count=hit_at_3_count,
        hit_at_3_rate=_rate(hit_at_3_count, auto_count),
        hit_at_5_count=hit_at_5_count,
        hit_at_5_rate=_rate(hit_at_5_count, auto_count),
        hit_at_10_count=hit_at_10_count,
        hit_at_10_rate=_rate(hit_at_10_count, auto_count),
        mean_reciprocal_rank=0.0 if auto_count == 0 else reciprocal_rank_sum / auto_count,
        queries_with_no_results=sum(1 for result in query_results if len(result.results) == 0),
        by_query_type=_build_query_type_summary(query_results),
        index_source_sha256=index_source_sha256,
        query_file_sha256=query_file_sha256,
        top_k=top_k,
        candidate_multiplier=candidate_multiplier,
        rrf_k=rrf_k,
        preview_chars=preview_chars,
        report_results_per_query=report_results_per_query,
        retriever_name=retriever_name,
        mean_top1_score=_score_stat(query_results, "mean"),
        median_top1_score=_score_stat(query_results, "median"),
        minimum_top1_score=_score_stat(query_results, "min"),
        maximum_top1_score=_score_stat(query_results, "max"),
        timing_seconds=_build_timing_summary(query_results),
        by_result_suffix=_count_top_results(query_results, "suffix"),
        by_result_parser=_count_top_results(query_results, "parser_name"),
        by_result_unit_type=_count_top_results(query_results, "unit_type"),
    )


def _build_query_type_summary(
    query_results: tuple[QueryEvaluationResult, ...],
) -> dict[str, JsonValue]:
    """query_typeごとの指標を決定的な順序で集計する。"""
    grouped_results: dict[str, list[QueryEvaluationResult]] = defaultdict(list)
    for result in query_results:
        grouped_results[result.query_type].append(result)

    summary: dict[str, JsonValue] = {}
    for query_type in sorted(grouped_results):
        results = tuple(grouped_results[query_type])
        auto_results = tuple(result for result in results if result.is_auto_evaluated)
        auto_count = len(auto_results)
        hit_at_1_count = sum(1 for result in auto_results if result.hit_at_1)
        hit_at_3_count = sum(1 for result in auto_results if result.hit_at_3)
        hit_at_5_count = sum(1 for result in auto_results if result.hit_at_5)
        hit_at_10_count = sum(1 for result in auto_results if result.hit_at_10)
        reciprocal_rank_sum = sum(
            0.0 if result.reciprocal_rank is None else result.reciprocal_rank
            for result in auto_results
        )
        summary[query_type] = {
            "total_queries": len(results),
            "auto_evaluated_queries": auto_count,
            "manual_review_queries": len(results) - auto_count,
            "hit_at_1_count": hit_at_1_count,
            "hit_at_1_rate": _rate(hit_at_1_count, auto_count),
            "hit_at_3_count": hit_at_3_count,
            "hit_at_3_rate": _rate(hit_at_3_count, auto_count),
            "hit_at_5_count": hit_at_5_count,
            "hit_at_5_rate": _rate(hit_at_5_count, auto_count),
            "hit_at_10_count": hit_at_10_count,
            "hit_at_10_rate": _rate(hit_at_10_count, auto_count),
            "mrr": 0.0 if auto_count == 0 else reciprocal_rank_sum / auto_count,
        }
    return summary


def _rate(count: int, denominator: int) -> float:
    """分母0では0.0に固定し、評価対象外を指標へ混ぜない。"""
    if denominator == 0:
        return 0.0
    return count / denominator


def _last_timing_record(retriever: object) -> dict[str, float]:
    """Retriever固有の計測情報がある場合だけ、評価結果へ取り込む。"""
    timing = getattr(retriever, "last_timing", None)
    if timing is None:
        return {}
    to_record = getattr(timing, "to_record", None)
    if not callable(to_record):
        return {}
    value = to_record()
    if not isinstance(value, dict):
        return {}
    return {
        key: float(item)
        for key, item in value.items()
        if isinstance(key, str) and isinstance(item, int | float)
    }


def _score_stat(query_results: tuple[QueryEvaluationResult, ...], name: str) -> float:
    """score尺度はRetrieverごとなので、単一評価内の分布だけを出す。"""
    scores = [result.results[0].score for result in query_results if result.results]
    if not scores:
        return 0.0
    if name == "mean":
        return statistics.fmean(scores)
    if name == "median":
        return float(statistics.median(scores))
    if name == "min":
        return min(scores)
    if name == "max":
        return max(scores)
    raise ValueError(f"未対応の統計量です: {name}")


def _build_timing_summary(query_results: tuple[QueryEvaluationResult, ...]) -> dict[str, JsonValue]:
    """評価の再現性確認に必要な時間統計をquery単位の記録から集計する。"""
    timing_keys = sorted({key for result in query_results for key in result.timing})
    summary: dict[str, JsonValue] = {}
    for key in timing_keys:
        values = [result.timing[key] for result in query_results if key in result.timing]
        summary[key] = cast(JsonValue, _timing_stats(values))
    return summary


def _timing_stats(values: list[float]) -> dict[str, float]:
    sorted_values = sorted(values)
    if not sorted_values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    p95_index = min(len(sorted_values) - 1, int((len(sorted_values) - 1) * 0.95))
    return {
        "mean": statistics.fmean(sorted_values),
        "median": float(statistics.median(sorted_values)),
        "p95": sorted_values[p95_index],
        "max": max(sorted_values),
    }


def _count_top_results(
    query_results: tuple[QueryEvaluationResult, ...],
    field_name: str,
) -> dict[str, int]:
    """検索結果の偏りを見るため、各queryのtop1だけを決定的に集計する。"""
    counter: Counter[str] = Counter()
    for query_result in query_results:
        if not query_result.results:
            continue
        top_result = query_result.results[0]
        if field_name == "suffix":
            value = top_result.metadata.get("suffix")
            key = (
                value
                if isinstance(value, str) and value
                else _suffix_from_path(top_result.relative_path)
            )
        else:
            raw_value = getattr(top_result, field_name)
            key = raw_value if isinstance(raw_value, str) and raw_value else ""
        counter[key] += 1
    return dict(sorted(counter.items()))


def _suffix_from_path(relative_path: str) -> str:
    if "." not in relative_path:
        return ""
    return "." + relative_path.rsplit(".", 1)[1].lower()
