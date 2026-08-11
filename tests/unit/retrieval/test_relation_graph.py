"""軽量文書関係グラフのテスト。"""

from pathlib import Path

import pytest

from signate_drive_rag.retrieval import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.relation_graph import (
    RelationGraphExpander,
    build_document_relation_graph,
)
from signate_drive_rag.retrieval.relation_graph_store import (
    RelationGraphError,
    load_document_relation_graph,
    save_document_relation_graph,
)


def test_build_document_relation_graph_detects_generic_document_relations() -> None:
    """版違い、Notebook画像、明示参照、同一stemを原本構造から検出する。"""
    records = _records()

    graph = build_document_relation_graph(records, source_sha256="chunks-sha")

    relations = {(edge.source_path, edge.target_path, edge.relation_type) for edge in graph.edges}
    assert (
        "プロジェクト/組織A/old/提案書.pptx",
        "プロジェクト/組織A/提案書.pptx",
        "version_variant",
    ) in relations
    assert (
        "プロジェクト/組織A/figures/chart.png",
        "プロジェクト/組織A/notebooks/analysis.ipynb",
        "notebook_generated_image",
    ) in relations
    assert (
        "プロジェクト/組織A/metrics.json",
        "プロジェクト/組織A/report.md",
        "explicit_reference",
    ) in relations
    assert (
        "プロジェクト/組織A/report.md",
        "プロジェクト/組織A/report.pdf",
        "same_stem",
    ) in relations
    assert graph.summary.document_count == 8
    assert graph.summary.source_scope_count == 2


def test_relation_graph_expander_only_adds_candidates_for_relation_query() -> None:
    """通常質問では展開せず、版比較質問では関係先の候補だけを追加する。"""
    records = _records()
    graph = build_document_relation_graph(records, source_sha256="chunks-sha")
    expander = RelationGraphExpander(graph, records)
    seed = _search_result(records[0])

    assert expander.expand("担当者は誰ですか", (seed,), top_k=5) == ()

    expanded = expander.expand("旧版と最新版の担当者を比較してください", (seed,), top_k=5)

    assert any(result.relative_path == "プロジェクト/組織A/提案書.pptx" for result in expanded)
    latest = next(
        result for result in expanded if result.relative_path == "プロジェクト/組織A/提案書.pptx"
    )
    assert latest.metadata["graph_relation"] == "version_variant"
    assert latest.metadata["graph_hops"] == 1


def test_document_relation_graph_store_round_trips_and_validates_source_generation(
    tmp_path: Path,
) -> None:
    """保存内容を再読込でき、異なるBM25世代との混用を拒否する。"""
    graph = build_document_relation_graph(_records(), source_sha256="chunks-sha")
    output_dir = tmp_path / "relation-graph"

    save_document_relation_graph(graph, output_dir)

    loaded = load_document_relation_graph(
        output_dir,
        expected_source_sha256="chunks-sha",
    )
    assert loaded == graph
    assert not (tmp_path / "relation-graph.tmp").exists()
    with pytest.raises(RelationGraphError, match="SHA-256"):
        load_document_relation_graph(
            output_dir,
            expected_source_sha256="different-sha",
        )


def _records() -> tuple[LexicalRecord, ...]:
    values = (
        ("プロジェクト/組織A/old/提案書.pptx", "担当者: 旧担当"),
        ("プロジェクト/組織A/提案書.pptx", "担当者: 新担当"),
        ("プロジェクト/組織A/notebooks/analysis.ipynb", "figures/chart.pngを保存"),
        ("プロジェクト/組織A/figures/chart.png", "グラフのOCR本文"),
        ("プロジェクト/組織A/report.md", "metrics.jsonを参照した報告"),
        ("プロジェクト/組織A/metrics.json", "評価指標: 0.9"),
        ("プロジェクト/組織A/report.pdf", "報告書PDF"),
        ("プロジェクト/組織B/notes.txt", "別組織の資料"),
    )
    return tuple(
        LexicalRecord(
            record_index=index,
            chunk_id=f"chunk-{index}",
            relative_path=path,
            parser_name="plain_text",
            unit_type="text",
            text=text,
            locator=f"item:{index}",
            metadata={},
        )
        for index, (path, text) in enumerate(values)
    )


def _search_result(record: LexicalRecord) -> SearchResult:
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
