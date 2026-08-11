"""Cross-Encoder再ランキング処理のテスト。"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from signate_drive_rag.reranking import (
    CrossEncoderReranker,
    RerankingError,
    RerankingRetriever,
)
from signate_drive_rag.retrieval import SearchInputError, SearchResult


class FakePairScoringModel:
    """入力を記録し、固定scoreを返す偽モデル。"""

    def __init__(self, scores: Sequence[float]) -> None:
        self.scores = np.asarray(scores, dtype=np.float32)
        self.received_pairs: tuple[tuple[str, str], ...] = ()
        self.received_batch_size: int | None = None

    @property
    def name(self) -> str:
        """テスト用モデル名を返す。"""
        return "test/multilingual-reranker"

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int,
    ) -> np.ndarray:
        """受け取った組とbatch sizeを保存する。"""
        self.received_pairs = tuple(pairs)
        self.received_batch_size = batch_size
        return self.scores


class FakeCandidateRetriever:
    """固定候補を返し、要求件数を記録する検索器。"""

    def __init__(self, results: tuple[SearchResult, ...]) -> None:
        self.results = results
        self.requested_top_k: list[int] = []

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """固定候補を要求件数まで返す。"""
        self.requested_top_k.append(top_k)
        return self.results[:top_k]


class FakeExpandingCandidateRetriever(FakeCandidateRetriever):
    """通常候補とは別に再ランキング専用候補を返す検索器。"""

    def __init__(
        self,
        results: tuple[SearchResult, ...],
        expanded_results: tuple[SearchResult, ...],
    ) -> None:
        super().__init__(results)
        self.expanded_results = expanded_results
        self.requested_candidate_top_k: list[int] = []

    def search_candidates(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """再ランキング専用候補を返し、要求件数を記録する。"""
        self.requested_candidate_top_k.append(top_k)
        return self.expanded_results


def _result(chunk_id: str, *, rank: int, path: str, text: str) -> SearchResult:
    return SearchResult(
        rank=rank,
        chunk_id=chunk_id,
        relative_path=path,
        locator=f"page:{rank}",
        parser_name="pypdf",
        unit_type="pdf_page_text",
        score=1.0 / rank,
        channel_ranks={"dense": rank},
        text=text,
        metadata={"heading_path": ["分析", "結果"]},
    )


def test_cross_encoder_reranker_orders_scores_and_preserves_provenance() -> None:
    """関連度順へ並べ替え、原本位置と再ランキング前情報を保持する。"""
    candidates = (
        _result("first", rank=1, path="案件/報告書.pdf", text="一般的な説明"),
        _result("answer", rank=2, path="案件/報告書.pdf", text="質問への回答根拠"),
    )
    model = FakePairScoringModel((0.1, 0.9))

    results = CrossEncoderReranker(model, batch_size=4).rerank(
        "回答根拠は何ですか",
        candidates,
        top_k=2,
    )

    assert [result.chunk_id for result in results] == ["answer", "first"]
    assert [result.rank for result in results] == [1, 2]
    assert results[0].relative_path == "案件/報告書.pdf"
    assert results[0].locator == "page:2"
    assert results[0].score == pytest.approx(0.9)
    assert results[0].channel_ranks == {"dense": 2, "cross_encoder": 1}
    assert results[0].metadata["pre_rerank_rank"] == 2
    assert results[0].metadata["pre_rerank_score"] == 0.5
    assert results[0].metadata["reranker_model"] == "test/multilingual-reranker"
    assert model.received_batch_size == 4
    assert model.received_pairs[0][0] == "回答根拠は何ですか"
    assert "path=案件/報告書.pdf" in model.received_pairs[0][1]
    assert "locator=page:1" in model.received_pairs[0][1]
    assert "heading_path=分析 結果" in model.received_pairs[0][1]
    assert "一般的な説明" in model.received_pairs[0][1]


def test_cross_encoder_reranker_uses_original_rank_for_equal_scores() -> None:
    """同じ関連度では候補生成時の順位を保って結果を再現可能にする。"""
    candidates = (
        _result("first", rank=1, path="資料/b.txt", text="同点"),
        _result("second", rank=2, path="資料/a.txt", text="同点"),
    )

    results = CrossEncoderReranker(
        FakePairScoringModel((0.5, 0.5)),
        batch_size=2,
    ).rerank("質問", candidates, top_k=2)

    assert [result.chunk_id for result in results] == ["first", "second"]


def test_cross_encoder_reranker_preserves_deterministic_answer() -> None:
    """決定的に算出した候補をCross-Encoderの低scoreで脱落させない。"""
    ordinary = _result("ordinary", rank=1, path="資料/report.txt", text="説明文")
    deterministic = replace(
        _result("calculated", rank=2, path="資料/metrics.csv", text="平均: 25"),
        metadata={
            "deterministic_operation": "filtered_average",
            "deterministic_answer": "25",
        },
    )

    results = CrossEncoderReranker(
        FakePairScoringModel((0.99, 0.01)),
        batch_size=2,
    ).rerank("平均はいくつですか", (ordinary, deterministic), top_k=2)

    assert [result.chunk_id for result in results] == ["calculated", "ordinary"]


def test_reranking_retriever_requests_expanded_candidates_before_reranking() -> None:
    """最終件数より広い候補集合を候補生成器へ要求する。"""
    candidates = tuple(
        _result(str(rank), rank=rank, path=f"資料/{rank}.txt", text=str(rank))
        for rank in range(1, 7)
    )
    candidate_retriever = FakeCandidateRetriever(candidates)
    reranker = CrossEncoderReranker(
        FakePairScoringModel((0.1, 0.2, 0.3, 0.4, 0.5, 0.6)),
        batch_size=2,
    )

    results = RerankingRetriever(
        candidate_retriever,
        reranker,
        candidate_multiplier=3,
    ).search("質問", top_k=2)

    assert candidate_retriever.requested_top_k == [6]
    assert [result.chunk_id for result in results] == ["6", "5"]


def test_reranking_retriever_uses_candidate_only_expansion_when_available() -> None:
    """派生候補対応検索器では通常検索を介さず専用候補集合を再採点する。"""
    primary = _result("primary", rank=1, path="資料/a.txt", text="概要")
    expansion = replace(
        _result("expansion", rank=2, path="資料/a.txt", text="回答根拠"),
        score=0.0,
        channel_ranks={"document_internal": 1},
        metadata={"candidate_only": True},
    )
    candidate_retriever = FakeExpandingCandidateRetriever(
        (primary,),
        (primary, expansion),
    )

    results = RerankingRetriever(
        candidate_retriever,
        CrossEncoderReranker(FakePairScoringModel((0.1, 0.9)), batch_size=2),
        candidate_multiplier=2,
    ).search("回答根拠は何ですか", top_k=1)

    assert candidate_retriever.requested_top_k == []
    assert candidate_retriever.requested_candidate_top_k == [2]
    assert [result.chunk_id for result in results] == ["expansion"]


@pytest.mark.parametrize("scores", [(0.1,), (float("nan"), 0.2)])
def test_cross_encoder_reranker_rejects_invalid_scores(scores: tuple[float, ...]) -> None:
    """候補数不一致や非有限値を順位へ混入させない。"""
    candidates = (
        _result("a", rank=1, path="資料/a.txt", text="a"),
        _result("b", rank=2, path="資料/b.txt", text="b"),
    )

    with pytest.raises(RerankingError):
        CrossEncoderReranker(FakePairScoringModel(scores), batch_size=1).rerank(
            "質問", candidates, top_k=2
        )


def test_reranking_retriever_validates_public_options() -> None:
    """空質問と不正な件数・倍率を明示的に拒否する。"""
    candidate_retriever = FakeCandidateRetriever(())
    reranker = CrossEncoderReranker(FakePairScoringModel(()), batch_size=1)

    with pytest.raises(ValueError):
        RerankingRetriever(candidate_retriever, reranker, candidate_multiplier=0)
    retriever = RerankingRetriever(candidate_retriever, reranker, candidate_multiplier=1)
    with pytest.raises(ValueError):
        retriever.search("質問", top_k=0)
    with pytest.raises(SearchInputError, match="queryは空にできません"):
        retriever.search(" ", top_k=1)
