"""質問・正解非依存の型付きEvidence Graphのテスト。"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.evidence_graph import (
    EVIDENCE_GRAPH_BUILD_POLICY,
    EvidenceGraph,
    EvidenceGraphError,
    EvidenceGraphExpander,
    build_evidence_graph,
    plan_evidence_graph_query,
)
from signate_drive_rag.retrieval.evidence_graph_store import (
    load_evidence_graph,
    save_evidence_graph,
)
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult


def test_build_evidence_graph_preserves_typed_structure_and_provenance() -> None:
    """原本、シート、表、chunkの階層と全edgeの導出根拠を保持する。"""
    graph = build_evidence_graph(_records(), source_sha256="chunks-sha")

    assert graph.build_policy == EVIDENCE_GRAPH_BUILD_POLICY
    assert graph.summary.by_node_type["source_scope"] == 2
    assert graph.summary.by_node_type["document"] == 5
    assert graph.summary.by_node_type["sheet"] == 2
    assert graph.summary.by_node_type["table"] == 2
    assert graph.summary.by_node_type["chunk"] == 5
    assert graph.summary.by_edge_type["version_variant"] == 1
    assert all(edge.provenance for edge in graph.edges)
    assert all(item.relative_path for edge in graph.edges for item in edge.provenance)


def test_build_evidence_graph_is_independent_of_record_order_and_text_values() -> None:
    """入力順や本文中の業務値が変わっても構造グラフを変えない。"""
    records = _records()
    reordered = tuple(reversed(records))
    changed_values = tuple(
        replace(record, text=record.text.replace("120", "975").replace("90", "431"))
        for record in records
    )

    baseline = build_evidence_graph(records, source_sha256="chunks-sha")

    assert build_evidence_graph(reordered, source_sha256="chunks-sha") == baseline
    assert build_evidence_graph(changed_values, source_sha256="chunks-sha") == baseline


def test_build_evidence_graph_keeps_topology_when_names_are_replaced() -> None:
    """組織名や原本名を置換しても型と接続関係の形を維持する。"""
    baseline = build_evidence_graph(_records(), source_sha256="chunks-sha")
    renamed_records = tuple(
        replace(
            record,
            chunk_id=record.chunk_id.replace("plan", "schedule"),
            relative_path=(
                record.relative_path.replace("組織A", "部門X")
                .replace("組織B", "部門Y")
                .replace("計画", "予定")
            ),
            text=record.text.replace("計画.xlsx", "予定.xlsx"),
        )
        for record in _records()
    )
    renamed = build_evidence_graph(renamed_records, source_sha256="chunks-sha")

    assert _topology_signature(renamed) == _topology_signature(baseline)


def test_build_evidence_graph_does_not_rewire_existing_nodes_for_unrelated_document() -> None:
    """無関係な原本追加で既存ノード間の接続を変更しない。"""
    records = _records()
    baseline = build_evidence_graph(records, source_sha256="chunks-sha")
    unrelated = _record(
        99,
        "unrelated",
        "プロジェクト/組織C/議事録.txt",
        "独立した議事録",
    )
    expanded = build_evidence_graph((*records, unrelated), source_sha256="chunks-sha")
    baseline_node_ids = {node.node_id for node in baseline.nodes}
    existing_edges = tuple(
        edge
        for edge in expanded.edges
        if edge.source_node_id in baseline_node_ids and edge.target_node_id in baseline_node_ids
    )

    assert tuple(node for node in expanded.nodes if node.node_id in baseline_node_ids) == (
        baseline.nodes
    )
    assert existing_edges == baseline.edges


def test_plan_evidence_graph_query_uses_generic_intent_and_structure_terms() -> None:
    """固有名詞ではなく比較操作と文書構造から探索計画を作る。"""
    assert plan_evidence_graph_query("担当者は誰ですか") is None

    plan = plan_evidence_graph_query("旧版と最新版の表を比較してください")

    assert plan is not None
    assert "version_variant" in plan.relation_types
    assert "table" in plan.preferred_node_types
    assert plan.scope_mode == "same_scope"


def test_evidence_graph_expander_prefers_matching_structure_for_relation_query() -> None:
    """版比較のときだけ関連原本をたどり、表構造を持つ候補を返す。"""
    records = _records()
    graph = build_evidence_graph(records, source_sha256="chunks-sha")
    expander = EvidenceGraphExpander(graph, records)
    seed = _search_result(records[0])

    assert expander.expand("売上はいくらですか", (seed,), top_k=5) == ()

    expanded = expander.expand(
        "旧版と最新版の表で売上を比較してください",
        (seed,),
        top_k=5,
    )

    latest = next(
        result for result in expanded if result.relative_path == "プロジェクト/組織A/計画.xlsx"
    )
    assert latest.metadata["graph_relation"] == "version_variant"
    assert latest.metadata["graph_node_types"] == ["sheet", "table"]
    assert latest.channel_ranks == {"evidence_graph": latest.rank}


def test_evidence_graph_store_round_trips_and_declares_training_data_independence(
    tmp_path: Path,
) -> None:
    """保存内容を再読込でき、質問・正解・評価ラベル非依存をmanifestへ記録する。"""
    graph = build_evidence_graph(_records(), source_sha256="chunks-sha")
    output_dir = tmp_path / "evidence"

    save_evidence_graph(graph, output_dir)

    assert (
        load_evidence_graph(
            output_dir,
            expected_source_sha256="chunks-sha",
        )
        == graph
    )
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["construction_inputs"] == {
        "evaluation_labels": False,
        "lexical_records": True,
        "queries": False,
        "reference_answers": False,
    }
    assert not (tmp_path / "evidence.tmp").exists()
    with pytest.raises(EvidenceGraphError, match="SHA-256"):
        load_evidence_graph(output_dir, expected_source_sha256="different-sha")


def _records() -> tuple[LexicalRecord, ...]:
    return (
        _record(
            0,
            "plan-old",
            "プロジェクト/組織A/old/計画.xlsx",
            "売上 90",
            locator="sheet:集計/table:1/rows:2-2",
            unit_type="table_rows",
            metadata={"sheet_name": "集計", "source_locator": "table:1/rows:2-2"},
        ),
        _record(
            1,
            "plan-new",
            "プロジェクト/組織A/計画.xlsx",
            "売上 120",
            locator="sheet:集計/table:1/rows:2-2",
            unit_type="table_rows",
            metadata={"sheet_name": "集計", "source_locator": "table:1/rows:2-2"},
        ),
        _record(
            2,
            "report",
            "プロジェクト/組織A/報告.md",
            "計画.xlsxを参照した報告",
            locator="heading:概要",
            metadata={"heading_path": ["概要"]},
        ),
        _record(
            3,
            "slides",
            "プロジェクト/組織A/説明.pptx",
            "売上の説明",
            locator="slide:2",
            metadata={"slide_number": 2, "slide_title": "売上"},
        ),
        _record(
            4,
            "notes",
            "プロジェクト/組織B/メモ.txt",
            "別組織のメモ",
        ),
    )


def _record(
    record_index: int,
    chunk_id: str,
    relative_path: str,
    text: str,
    *,
    locator: str | None = None,
    unit_type: str = "text",
    metadata: dict[str, JsonValue] | None = None,
) -> LexicalRecord:
    return LexicalRecord(
        record_index=record_index,
        chunk_id=chunk_id,
        relative_path=relative_path,
        parser_name="fixture",
        unit_type=unit_type,
        text=text,
        locator=locator,
        metadata=metadata or {},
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


def _topology_signature(graph: EvidenceGraph) -> tuple[object, ...]:
    node_by_id = {node.node_id: node for node in graph.nodes}
    edge_type_pairs = tuple(
        sorted(
            (
                node_by_id[edge.source_node_id].node_type,
                edge.edge_type,
                node_by_id[edge.target_node_id].node_type,
            )
            for edge in graph.edges
        )
    )
    return graph.summary, edge_type_pairs
