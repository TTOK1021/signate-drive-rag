"""原本階層の候補生成テスト。"""

from signate_drive_rag.retrieval.hierarchical import (
    candidate_resolution,
    document_chunk_ranking,
    rank_candidate_documents,
)
from signate_drive_rag.retrieval.models import SearchResult


def make_result(
    chunk_id: str,
    *,
    rank: int,
    path: str,
    channel: str,
) -> SearchResult:
    """文書候補テスト用の検索結果を作る。"""
    return SearchResult(
        rank=rank,
        chunk_id=chunk_id,
        relative_path=path,
        locator=f"section:{rank}",
        parser_name="markdown",
        unit_type="markdown_section",
        score=1.0 / rank,
        channel_ranks={channel: rank},
        text=chunk_id,
        metadata={},
    )


def test_rank_candidate_documents_uses_each_documents_best_chunk_once() -> None:
    """長い文書の重複チャンク数ではなくチャネル内の最良順位を使う。"""
    dense = (
        make_result("a-1", rank=1, path="docs/a.md", channel="dense"),
        make_result("a-2", rank=2, path="docs/a.md", channel="dense"),
        make_result("a-3", rank=3, path="docs/a.md", channel="dense"),
        make_result("b-1", rank=4, path="docs/b.md", channel="dense"),
    )
    bm25 = (
        make_result("b-2", rank=1, path="docs/b.md", channel="bm25"),
        make_result("a-4", rank=2, path="docs/a.md", channel="bm25"),
    )

    candidates = rank_candidate_documents(
        {"dense": dense, "bm25": bm25},
        top_k=2,
        rrf_k=60,
    )

    assert {candidate.relative_path for candidate in candidates} == {
        "docs/a.md",
        "docs/b.md",
    }
    candidate_by_path = {candidate.relative_path: candidate for candidate in candidates}
    assert candidate_by_path["docs/a.md"].channel_ranks == {"bm25": 2, "dense": 1}
    assert candidate_by_path["docs/b.md"].channel_ranks == {"bm25": 1, "dense": 2}


def test_candidate_resolution_and_chunk_ranking_preserve_document_order() -> None:
    """選択原本の順位を内部チャンクへ展開し、解決理由を保持する。"""
    results = (
        make_result("b", rank=1, path="docs/b.md", channel="dense"),
        make_result("a", rank=2, path="docs/a.md", channel="dense"),
    )
    candidates = rank_candidate_documents(
        {"dense": results},
        top_k=2,
        rrf_k=60,
    )
    by_chunk_id = {result.chunk_id: result for result in reversed(results)}

    resolution = candidate_resolution(candidates)
    ranking = document_chunk_ranking(candidates, by_chunk_id)

    assert resolution.primary_paths == ("docs/b.md", "docs/a.md")
    assert set(resolution.relation_by_path.values()) == {"retrieval_candidate"}
    assert ranking == ("b", "a")
