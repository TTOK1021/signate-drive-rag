"""構造条件付き前後チャンク展開のテスト。"""

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.evidence_neighborhood import (
    EvidenceNeighborhoodExpander,
)
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult


def make_record(
    chunk_id: str,
    *,
    index: int,
    path: str = "docs/guide.md",
    heading: str = "運用",
    sheet: str | None = None,
) -> LexicalRecord:
    """前後関係を持つ検索recordを作る。"""
    metadata: dict[str, JsonValue] = {"heading_path": [heading]}
    if sheet is not None:
        metadata["sheet_name"] = sheet
    return LexicalRecord(
        record_index=index,
        chunk_id=chunk_id,
        relative_path=path,
        parser_name="markdown",
        unit_type="markdown_section",
        text=f"{chunk_id}の本文",
        locator=f"section:{index}",
        metadata=metadata,
    )


def make_seed(record: LexicalRecord) -> SearchResult:
    """recordと同じ原本情報を持つ検索候補を作る。"""
    return SearchResult(
        rank=1,
        chunk_id=record.chunk_id,
        relative_path=record.relative_path,
        locator=record.locator,
        parser_name=record.parser_name,
        unit_type=record.unit_type,
        score=1.0,
        channel_ranks={"dense": 1},
        text=record.text,
        metadata=record.metadata,
    )


def test_evidence_neighborhood_expands_previous_and_next_chunks() -> None:
    """同じ原本・見出しに属する直前と直後を決定順で候補化する。"""
    previous = make_record("previous", index=0)
    seed = make_record("seed", index=1)
    following = make_record("following", index=2)
    expander = EvidenceNeighborhoodExpander((previous, seed, following))

    results = expander.expand((make_seed(seed),), top_k=5)

    assert [result.chunk_id for result in results] == ["previous", "following"]
    assert results[0].metadata["evidence_relation"] == "previous_chunk"
    assert results[1].metadata["evidence_relation"] == "next_chunk"
    assert all(result.metadata["neighbor_of_chunk_id"] == "seed" for result in results)
    assert [result.channel_ranks for result in results] == [
        {"neighbor": 1},
        {"neighbor": 2},
    ]


def test_evidence_neighborhood_does_not_cross_sheet_or_heading_root() -> None:
    """隣接位置でも異なるシートや見出しルートへ根拠を拡張しない。"""
    other_sheet = make_record("sheet-a", index=0, sheet="入力")
    seed = make_record("seed", index=1, sheet="集計")
    other_heading = make_record("other-heading", index=2, heading="付録", sheet="集計")
    expander = EvidenceNeighborhoodExpander((other_sheet, seed, other_heading))

    assert expander.expand((make_seed(seed),), top_k=5) == ()


def test_evidence_neighborhood_deduplicates_repeated_seeds() -> None:
    """複数検索チャネルで同じseedが出ても前後候補を重複させない。"""
    previous = make_record("previous", index=0)
    seed = make_record("seed", index=1)
    expander = EvidenceNeighborhoodExpander((previous, seed))
    repeated_seed = make_seed(seed)

    results = expander.expand((repeated_seed, repeated_seed), top_k=5)

    assert [result.chunk_id for result in results] == ["previous"]
