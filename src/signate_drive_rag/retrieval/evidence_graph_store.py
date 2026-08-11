"""型付きEvidence Graphを決定的かつアトミックに保存・読込する。"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.evidence_graph import (
    EVIDENCE_GRAPH_BUILD_POLICY,
    EVIDENCE_GRAPH_SCHEMA_VERSION,
    EvidenceEdge,
    EvidenceEdgeType,
    EvidenceGraph,
    EvidenceGraphError,
    EvidenceGraphSummary,
    EvidenceNode,
    EvidenceNodeType,
    EvidenceProvenance,
    EvidenceProvenanceMethod,
    evidence_edge_to_record,
    evidence_node_to_record,
)

MANIFEST_FILE_NAME = "manifest.json"
NODES_FILE_NAME = "nodes.jsonl"
EDGES_FILE_NAME = "edges.jsonl"

_NODE_TYPES = frozenset(
    {
        "source_scope",
        "document",
        "section",
        "sheet",
        "slide",
        "page",
        "table",
        "notebook_cell",
        "code",
        "figure",
        "chunk",
    }
)
_EDGE_TYPES = frozenset(
    {
        "contains",
        "version_variant",
        "notebook_generated_image",
        "same_stem",
        "explicit_reference",
    }
)
_PROVENANCE_METHODS = frozenset(
    {
        "path_structure",
        "record_metadata",
        "content_reference",
        "filename_structure",
    }
)


def save_evidence_graph(
    graph: EvidenceGraph,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> None:
    """一時ディレクトリへの完了後にEvidence Graphを置き換える。"""
    if output_dir.exists() and not overwrite:
        raise EvidenceGraphError(f"出力ディレクトリが既に存在します: {output_dir}")
    temporary_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        _write_json(
            temporary_dir / MANIFEST_FILE_NAME,
            {
                "schema_version": EVIDENCE_GRAPH_SCHEMA_VERSION,
                "source_sha256": graph.source_sha256,
                "build_policy": graph.build_policy,
                "construction_inputs": {
                    "lexical_records": True,
                    "queries": False,
                    "reference_answers": False,
                    "evaluation_labels": False,
                },
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
                "summary": cast(JsonValue, asdict(graph.summary)),
            },
        )
        _write_jsonl(
            temporary_dir / NODES_FILE_NAME,
            tuple(evidence_node_to_record(node) for node in graph.nodes),
        )
        _write_jsonl(
            temporary_dir / EDGES_FILE_NAME,
            tuple(evidence_edge_to_record(edge) for edge in graph.edges),
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temporary_dir.replace(output_dir)
    except Exception:
        # 途中成果物を完成済みグラフと誤認させないため、一時領域だけを除去する。
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def load_evidence_graph(
    graph_dir: Path,
    *,
    expected_source_sha256: str | None = None,
) -> EvidenceGraph:
    """構造、構築方針、入力世代を検証してEvidence Graphを読み込む。"""
    if not graph_dir.is_dir():
        raise EvidenceGraphError(f"Evidence Graphディレクトリが存在しません: {graph_dir}")
    manifest = _load_object(graph_dir / MANIFEST_FILE_NAME)
    if _require_int(manifest, "schema_version", MANIFEST_FILE_NAME) != (
        EVIDENCE_GRAPH_SCHEMA_VERSION
    ):
        raise EvidenceGraphError("未対応のEvidence Graph schema_versionです。")
    source_sha256 = _require_str(manifest, "source_sha256", MANIFEST_FILE_NAME)
    if expected_source_sha256 is not None and source_sha256 != expected_source_sha256:
        raise EvidenceGraphError(
            "Evidence GraphとBM25インデックスの入力chunks SHA-256が一致しません。"
        )
    build_policy = _require_str(manifest, "build_policy", MANIFEST_FILE_NAME)
    if build_policy != EVIDENCE_GRAPH_BUILD_POLICY:
        raise EvidenceGraphError("未対応のEvidence Graph構築方針です。")
    _validate_construction_inputs(manifest)

    nodes = _load_nodes(graph_dir / NODES_FILE_NAME)
    edges = _load_edges(graph_dir / EDGES_FILE_NAME)
    if len(nodes) != _require_int(manifest, "node_count", MANIFEST_FILE_NAME):
        raise EvidenceGraphError("manifestのnode_countとnodes.jsonl件数が一致しません。")
    if len(edges) != _require_int(manifest, "edge_count", MANIFEST_FILE_NAME):
        raise EvidenceGraphError("manifestのedge_countとedges.jsonl件数が一致しません。")
    node_ids = {node.node_id for node in nodes}
    if len(node_ids) != len(nodes):
        raise EvidenceGraphError("nodes.jsonlに重複node_idがあります。")
    if any(
        edge.source_node_id not in node_ids or edge.target_node_id not in node_ids for edge in edges
    ):
        raise EvidenceGraphError("edges.jsonlが未登録のnode_idを参照しています。")
    edge_keys = {(edge.source_node_id, edge.target_node_id, edge.edge_type) for edge in edges}
    if len(edge_keys) != len(edges):
        raise EvidenceGraphError("edges.jsonlに重複エッジがあります。")
    chunk_ids = [node.chunk_id for node in nodes if node.node_type == "chunk"]
    if any(chunk_id is None for chunk_id in chunk_ids) or len(set(chunk_ids)) != len(chunk_ids):
        raise EvidenceGraphError("chunk nodeには一意なchunk_idが必要です。")

    summary = _summarize(nodes, edges)
    manifest_summary = manifest.get("summary")
    if manifest_summary != asdict(summary):
        raise EvidenceGraphError("manifestのsummaryとグラフ内容が一致しません。")
    return EvidenceGraph(
        source_sha256=source_sha256,
        build_policy=build_policy,
        nodes=nodes,
        edges=edges,
        summary=summary,
    )


def _validate_construction_inputs(manifest: dict[str, Any]) -> None:
    value = manifest.get("construction_inputs")
    if not isinstance(value, dict):
        raise EvidenceGraphError("manifestにconstruction_inputsが必要です。")
    expected = {
        "lexical_records": True,
        "queries": False,
        "reference_answers": False,
        "evaluation_labels": False,
    }
    if value != expected:
        raise EvidenceGraphError(
            "Evidence Graphは質問・正解・評価ラベル非依存で構築する必要があります。"
        )


def _summarize(
    nodes: tuple[EvidenceNode, ...],
    edges: tuple[EvidenceEdge, ...],
) -> EvidenceGraphSummary:
    node_counts = Counter(node.node_type for node in nodes)
    edge_counts = Counter(edge.edge_type for edge in edges)
    return EvidenceGraphSummary(
        node_count=len(nodes),
        edge_count=len(edges),
        by_node_type={name: node_counts[name] for name in sorted(node_counts)},
        by_edge_type={name: edge_counts[name] for name in sorted(edge_counts)},
    )


def _write_json(path: Path, value: dict[str, JsonValue]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, records: tuple[dict[str, JsonValue], ...]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _load_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise EvidenceGraphError(f"必須ファイルが存在しません: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EvidenceGraphError(f"JSONオブジェクトが必要です: {path}")
    return value


def _load_nodes(path: Path) -> tuple[EvidenceNode, ...]:
    nodes: list[EvidenceNode] = []
    for line_number, value in _load_jsonl(path):
        source = f"{path}:{line_number}"
        node_type = _require_str(value, "node_type", source)
        if node_type not in _NODE_TYPES:
            raise EvidenceGraphError(f"{source}: 未対応のnode_typeです。")
        nodes.append(
            EvidenceNode(
                node_id=_require_str(value, "node_id", source),
                node_type=cast(EvidenceNodeType, node_type),
                label=_require_str(value, "label", source),
                relative_path=_optional_str(value, "relative_path", source),
                locator=_optional_str(value, "locator", source),
                chunk_id=_optional_str(value, "chunk_id", source),
            )
        )
    return tuple(nodes)


def _load_edges(path: Path) -> tuple[EvidenceEdge, ...]:
    edges: list[EvidenceEdge] = []
    for line_number, value in _load_jsonl(path):
        source = f"{path}:{line_number}"
        edge_type = _require_str(value, "edge_type", source)
        if edge_type not in _EDGE_TYPES:
            raise EvidenceGraphError(f"{source}: 未対応のedge_typeです。")
        raw_provenance = value.get("provenance")
        if not isinstance(raw_provenance, list) or not raw_provenance:
            raise EvidenceGraphError(f"{source}: provenanceは1件以上必要です。")
        provenance = tuple(
            _load_provenance(item, f"{source}:provenance[{index}]")
            for index, item in enumerate(raw_provenance)
        )
        edges.append(
            EvidenceEdge(
                source_node_id=_require_str(value, "source_node_id", source),
                target_node_id=_require_str(value, "target_node_id", source),
                edge_type=cast(EvidenceEdgeType, edge_type),
                provenance=provenance,
            )
        )
    return tuple(edges)


def _load_provenance(value: object, source: str) -> EvidenceProvenance:
    if not isinstance(value, dict):
        raise EvidenceGraphError(f"{source}: JSONオブジェクトが必要です。")
    method = _require_str(value, "method", source)
    if method not in _PROVENANCE_METHODS:
        raise EvidenceGraphError(f"{source}: 未対応のprovenance methodです。")
    return EvidenceProvenance(
        method=cast(EvidenceProvenanceMethod, method),
        relative_path=_require_str(value, "relative_path", source),
        locator=_optional_str(value, "locator", source),
    )


def _load_jsonl(path: Path) -> tuple[tuple[int, dict[str, Any]], ...]:
    if not path.is_file():
        raise EvidenceGraphError(f"必須ファイルが存在しません: {path}")
    records: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if line.strip() == "":
                raise EvidenceGraphError(f"{path}:{line_number}: 空行は使用できません。")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise EvidenceGraphError(f"{path}:{line_number}: JSONオブジェクトが必要です。")
            records.append((line_number, value))
    return tuple(records)


def _require_str(mapping: dict[str, Any], key: str, source: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or value == "":
        raise EvidenceGraphError(f"{source}: {key}: 空でない文字列が必要です。")
    return value


def _optional_str(mapping: dict[str, Any], key: str, source: str) -> str | None:
    value = mapping.get(key)
    if value is not None and not isinstance(value, str):
        raise EvidenceGraphError(f"{source}: {key}: 文字列またはnullが必要です。")
    return value


def _require_int(mapping: dict[str, Any], key: str, source: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceGraphError(f"{source}: {key}: 整数が必要です。")
    return value
