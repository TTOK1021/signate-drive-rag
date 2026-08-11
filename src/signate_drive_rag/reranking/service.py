"""検索候補をCross-Encoderで再ランキングする。"""

from __future__ import annotations

import math
import time
from typing import Protocol

from signate_drive_rag.reranking.model import PairScoringModel, RerankingError
from signate_drive_rag.reranking.models import RERANKER_CHANNEL, RerankTiming
from signate_drive_rag.retrieval.bm25_retriever import (
    CandidateExpandingRetriever,
    Retriever,
    SearchInputError,
)
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.tokenizer import build_context_text


class SearchReranker(Protocol):
    """取得済み検索候補を質問との関連度で並べ替える。"""

    def rerank(
        self,
        query: str,
        candidates: tuple[SearchResult, ...],
        *,
        top_k: int,
    ) -> tuple[SearchResult, ...]:
        """候補を再採点し、上位結果を返す。"""
        ...


class CrossEncoderReranker:
    """質問と候補本文を同時入力して関連度を再計算する。"""

    def __init__(self, model: PairScoringModel, *, batch_size: int) -> None:
        """モデルと推論batch sizeを保持する。"""
        if batch_size <= 0:
            raise ValueError("rerankerのbatch_sizeは1以上である必要があります。")
        self._model = model
        self._batch_size = batch_size
        self.last_timing: RerankTiming | None = None

    def rerank(
        self,
        query: str,
        candidates: tuple[SearchResult, ...],
        *,
        top_k: int,
    ) -> tuple[SearchResult, ...]:
        """決定的な演算結果を保護し、残りをCross-Encoderで並べ替える。"""
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        if query.strip() == "":
            raise SearchInputError("queryは空にできません。")
        started_at = time.perf_counter()
        if not candidates:
            self.last_timing = RerankTiming(candidate_count=0, elapsed_seconds=0.0)
            return ()

        pairs = tuple((query, _candidate_text(candidate)) for candidate in candidates)
        scores = self._model.score_pairs(pairs, batch_size=self._batch_size)
        if len(scores) != len(candidates):
            raise RerankingError("再ランキングscore数が候補数と一致しません。")
        if any(not math.isfinite(float(score)) for score in scores):
            raise RerankingError("再ランキングscoreに非有限値が含まれています。")

        scored = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: (
                0 if _is_deterministic_result(item[0]) else 1,
                -float(item[1]),
                item[0].rank,
                item[0].relative_path.casefold(),
                item[0].locator or "",
                item[0].chunk_id,
            ),
        )
        results = tuple(
            _reranked_result(
                candidate,
                rank=rank,
                score=float(score),
                model_name=self._model.name,
            )
            for rank, (candidate, score) in enumerate(scored[:top_k], start=1)
        )
        self.last_timing = RerankTiming(
            candidate_count=len(candidates),
            elapsed_seconds=time.perf_counter() - started_at,
        )
        return results


def _is_deterministic_result(candidate: SearchResult) -> bool:
    operation = candidate.metadata.get("deterministic_operation")
    answer = candidate.metadata.get("deterministic_answer")
    return isinstance(operation, str) and isinstance(answer, str) and answer != ""


class RerankingRetriever:
    """任意の候補生成Retrieverへ再ランキングを追加する。"""

    def __init__(
        self,
        candidate_retriever: Retriever,
        reranker: SearchReranker,
        *,
        candidate_multiplier: int,
    ) -> None:
        """候補数倍率を検証し、再利用可能なモデルを保持する。"""
        if candidate_multiplier <= 0:
            raise ValueError("rerank candidate_multiplierは1以上である必要があります。")
        self._candidate_retriever = candidate_retriever
        self._reranker = reranker
        self._candidate_multiplier = candidate_multiplier
        self.last_timing: RerankTiming | None = None

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """候補を広めに取得してCross-Encoderで上位を選び直す。"""
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        if query.strip() == "":
            raise SearchInputError("queryは空にできません。")
        started_at = time.perf_counter()
        candidate_count = max(top_k, top_k * self._candidate_multiplier)
        if isinstance(self._candidate_retriever, CandidateExpandingRetriever):
            candidates = self._candidate_retriever.search_candidates(query, candidate_count)
        else:
            candidates = self._candidate_retriever.search(query, candidate_count)
        results = self._reranker.rerank(query, candidates, top_k=top_k)
        self.last_timing = RerankTiming(
            candidate_count=len(candidates),
            elapsed_seconds=time.perf_counter() - started_at,
        )
        return results


def _candidate_text(candidate: SearchResult) -> str:
    record = LexicalRecord(
        record_index=0,
        chunk_id=candidate.chunk_id,
        relative_path=candidate.relative_path,
        parser_name=candidate.parser_name,
        unit_type=candidate.unit_type,
        text=candidate.text,
        locator=candidate.locator,
        metadata=candidate.metadata,
    )
    return f"{build_context_text(record)}\n\n本文:\n{candidate.text}"


def _reranked_result(
    candidate: SearchResult,
    *,
    rank: int,
    score: float,
    model_name: str,
) -> SearchResult:
    metadata = dict(candidate.metadata)
    metadata.update(
        {
            "pre_rerank_rank": candidate.rank,
            "pre_rerank_score": candidate.score,
            "reranker_model": model_name,
            "reranker_score": score,
        }
    )
    channel_ranks = dict(candidate.channel_ranks)
    channel_ranks[RERANKER_CHANNEL] = rank
    return SearchResult(
        rank=rank,
        chunk_id=candidate.chunk_id,
        relative_path=candidate.relative_path,
        locator=candidate.locator,
        parser_name=candidate.parser_name,
        unit_type=candidate.unit_type,
        score=score,
        channel_ranks=channel_ranks,
        text=candidate.text,
        metadata=metadata,
    )
