"""DenseとBM25のハイブリッド検索テスト。"""

import pytest

from signate_drive_rag.retrieval import HybridRetriever, SearchInputError, SearchResult


class FakeRetriever:
    """固定順位を返し、要求候補数を記録するRetriever。"""

    def __init__(self, results: tuple[SearchResult, ...]) -> None:
        self.results = results
        self.requested_top_k: list[int] = []

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """固定結果をtop_kまで返す。"""
        self.requested_top_k.append(top_k)
        return self.results[:top_k]


def result(
    chunk_id: str,
    *,
    rank: int,
    relative_path: str,
    channel: str,
) -> SearchResult:
    """テスト用検索結果を作る。"""
    return SearchResult(
        rank=rank,
        chunk_id=chunk_id,
        relative_path=relative_path,
        locator=f"item:{rank}",
        parser_name="plain_text",
        unit_type="text",
        score=1.0 / rank,
        channel_ranks={channel: rank},
        text=f"{chunk_id} text",
        metadata={},
    )


def test_hybrid_retriever_fuses_dense_and_bm25_without_duplicates() -> None:
    """両検索器に現れるchunkを1件へ統合し、外側順位を保持する。"""
    dense = FakeRetriever(
        (
            result("dense-only", rank=1, relative_path="資料/a.txt", channel="dense"),
            result("both", rank=2, relative_path="資料/b.txt", channel="dense"),
        )
    )
    bm25 = FakeRetriever(
        (
            result("bm25-only", rank=1, relative_path="資料/c.txt", channel="content_word"),
            result("both", rank=2, relative_path="資料/b.txt", channel="content_word"),
        )
    )

    results = HybridRetriever(dense, bm25, candidate_multiplier=2).search("質問", top_k=3)

    assert [item.chunk_id for item in results] == ["both", "bm25-only", "dense-only"]
    assert results[0].channel_ranks == {"bm25": 2, "dense": 2}
    assert [item.rank for item in results] == [1, 2, 3]
    assert dense.requested_top_k == [6]
    assert bm25.requested_top_k == [6]


def test_hybrid_retriever_prioritizes_explicit_japanese_filename() -> None:
    """質問に明示された日本語basenameをpathチャネルで優先する。"""
    dense = FakeRetriever(
        (
            result("other", rank=1, relative_path="別案件/報告書.pdf", channel="dense"),
            result(
                "target",
                rank=2,
                relative_path="対象案件/最終報告書.pdf",
                channel="dense",
            ),
        )
    )
    bm25 = FakeRetriever(
        (
            result("other", rank=1, relative_path="別案件/報告書.pdf", channel="content_word"),
            result(
                "target",
                rank=2,
                relative_path="対象案件/最終報告書.pdf",
                channel="content_word",
            ),
        )
    )

    results = HybridRetriever(dense, bm25).search(
        "最終報告書.pdfに記載された値は何ですか",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "target"
    assert results[0].channel_ranks == {"bm25": 2, "dense": 2, "path": 1}
    assert results[1].chunk_id == "other"
    assert "path" not in results[1].channel_ranks


def test_hybrid_retriever_filters_by_source_label_and_filename_together() -> None:
    """組織名と同名ファイルを同時に満たす原本だけへ候補を絞る。"""
    dense = FakeRetriever(
        (
            result(
                "wrong-project",
                rank=1,
                relative_path="株式会社別組織/分析/modeling.py",
                channel="dense",
            ),
            result(
                "wrong-file",
                rank=2,
                relative_path="株式会社対象組織/分析/features.py",
                channel="dense",
            ),
            result(
                "target",
                rank=3,
                relative_path="株式会社対象組織/分析/modeling.py",
                channel="dense",
            ),
        )
    )
    bm25 = FakeRetriever(dense.results)

    results = HybridRetriever(dense, bm25).search(
        "対象組織のmodeling.pyにある設定を答えてください",
        top_k=3,
    )

    assert [item.chunk_id for item in results] == ["target"]
    assert results[0].channel_ranks["path"] == 1


def test_hybrid_retriever_keeps_rankings_without_resolvable_source_hint() -> None:
    """候補パスで解決できない略称だけでは検索結果を捨てない。"""
    dense = FakeRetriever((result("dense", rank=1, relative_path="案件/a.txt", channel="dense"),))
    bm25 = FakeRetriever(
        (result("bm25", rank=1, relative_path="案件/b.txt", channel="content_word"),)
    )

    results = HybridRetriever(dense, bm25).search("ABCの担当者は誰ですか", top_k=2)

    assert {item.chunk_id for item in results} == {"dense", "bm25"}


def test_hybrid_retriever_soft_boosts_source_label_without_filtering() -> None:
    """組織名だけの一致は他候補を除外せず、path順位として加点する。"""
    dense = FakeRetriever(
        (
            result("other", rank=1, relative_path="別組織/契約.txt", channel="dense"),
            result("target", rank=2, relative_path="対象組織/契約.txt", channel="dense"),
        )
    )
    bm25 = FakeRetriever(
        (
            result("other", rank=1, relative_path="別組織/契約.txt", channel="content_word"),
            result(
                "target",
                rank=2,
                relative_path="対象組織/契約.txt",
                channel="content_word",
            ),
        )
    )

    results = HybridRetriever(dense, bm25).search(
        "対象組織の契約金額を答えてください",
        top_k=2,
    )

    assert [item.chunk_id for item in results] == ["target", "other"]
    assert results[0].channel_ranks == {"bm25": 2, "dense": 2, "path": 1}
    assert "path" not in results[1].channel_ranks


def test_hybrid_retriever_is_deterministic_and_validates_options() -> None:
    """同点順位を再現し、不正な検索条件を拒否する。"""
    dense = FakeRetriever(())
    bm25 = FakeRetriever(())
    retriever = HybridRetriever(dense, bm25)

    assert retriever.search("質問", top_k=10) == ()
    with pytest.raises(SearchInputError):
        retriever.search(" ", top_k=10)
    with pytest.raises(ValueError):
        retriever.search("質問", top_k=0)
    with pytest.raises(ValueError):
        HybridRetriever(dense, bm25, candidate_multiplier=0)
    with pytest.raises(ValueError):
        HybridRetriever(dense, bm25, rrf_k=0)
