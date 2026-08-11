"""軽量文書関係グラフを決定的かつアトミックに保存・読込する。"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.relation_graph import (
    RELATION_GRAPH_SCHEMA_VERSION,
    DocumentRelationEdge,
    DocumentRelationGraph,
    DocumentRelationGraphSummary,
    DocumentRelationNode,
    RelationGraphError,
    RelationType,
    relation_graph_edge_to_record,
    relation_graph_node_to_record,
)

MANIFEST_FILE_NAME = "manifest.json"
NODES_FILE_NAME = "nodes.jsonl"
EDGES_FILE_NAME = "edges.jsonl"

_RELATION_TYPES = frozenset(
    {
        "version_variant",
        "notebook_generated_image",
        "same_stem",
        "explicit_reference",
    }
)


def save_document_relation_graph(
    graph: DocumentRelationGraph,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> None:
    """一時ディレクトリへの完了後にグラフ成果物を置き換える。"""
    if output_dir.exists() and not overwrite:
        raise RelationGraphError(f"出力ディレクトリが既に存在します: {output_dir}")
    temporary_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        _write_json(
            temporary_dir / MANIFEST_FILE_NAME,
            {
                "schema_version": RELATION_GRAPH_SCHEMA_VERSION,
                "source_sha256": graph.source_sha256,
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
                "summary": cast(JsonValue, asdict(graph.summary)),
            },
        )
        _write_jsonl(
            temporary_dir / NODES_FILE_NAME,
            tuple(relation_graph_node_to_record(node) for node in graph.nodes),
        )
        _write_jsonl(
            temporary_dir / EDGES_FILE_NAME,
            tuple(relation_graph_edge_to_record(edge) for edge in graph.edges),
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temporary_dir.replace(output_dir)
    except Exception:
        # 途中成果物を正常なグラフ世代と誤認させないため、まとめて破棄する。
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def load_document_relation_graph(
    graph_dir: Path,
    *,
    expected_source_sha256: str | None = None,
) -> DocumentRelationGraph:
    """構造と入力世代を検証して文書関係グラフを読み込む。"""
    if not graph_dir.is_dir():
        raise RelationGraphError(f"関係グラフディレクトリが存在しません: {graph_dir}")
    manifest = _load_object(graph_dir / MANIFEST_FILE_NAME)
    if _require_int(manifest, "schema_version", MANIFEST_FILE_NAME) != (
        RELATION_GRAPH_SCHEMA_VERSION
    ):
        raise RelationGraphError("未対応の関係グラフschema_versionです。")
    source_sha256 = _require_str(manifest, "source_sha256", MANIFEST_FILE_NAME)
    if expected_source_sha256 is not None and source_sha256 != expected_source_sha256:
        raise RelationGraphError("関係グラフとBM25インデックスの入力chunks SHA-256が一致しません。")

    nodes = _load_nodes(graph_dir / NODES_FILE_NAME)
    edges = _load_edges(graph_dir / EDGES_FILE_NAME)
    if len(nodes) != _require_int(manifest, "node_count", MANIFEST_FILE_NAME):
        raise RelationGraphError("manifestのnode_countとnodes.jsonl件数が一致しません。")
    if len(edges) != _require_int(manifest, "edge_count", MANIFEST_FILE_NAME):
        raise RelationGraphError("manifestのedge_countとedges.jsonl件数が一致しません。")
    node_paths = {node.relative_path for node in nodes}
    if len(node_paths) != len(nodes):
        raise RelationGraphError("nodes.jsonlに重複relative_pathがあります。")
    if any(
        edge.source_path not in node_paths or edge.target_path not in node_paths for edge in edges
    ):
        raise RelationGraphError("edges.jsonlが未登録の文書頂点を参照しています。")
    if len({(edge.source_path, edge.target_path, edge.relation_type) for edge in edges}) != len(
        edges
    ):
        raise RelationGraphError("edges.jsonlに重複エッジがあります。")

    relation_counts: dict[str, int] = {}
    for edge in edges:
        relation_counts[edge.relation_type] = relation_counts.get(edge.relation_type, 0) + 1
    summary = DocumentRelationGraphSummary(
        document_count=len(nodes),
        edge_count=len(edges),
        source_scope_count=len({node.source_scope for node in nodes}),
        by_relation={key: relation_counts[key] for key in sorted(relation_counts)},
    )
    return DocumentRelationGraph(
        source_sha256=source_sha256,
        nodes=nodes,
        edges=edges,
        summary=summary,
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
        raise RelationGraphError(f"必須ファイルが存在しません: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RelationGraphError(f"JSONオブジェクトが必要です: {path}")
    return value


def _load_nodes(path: Path) -> tuple[DocumentRelationNode, ...]:
    nodes: list[DocumentRelationNode] = []
    for line_number, value in _load_jsonl(path):
        nodes.append(
            DocumentRelationNode(
                relative_path=_require_str(value, "relative_path", f"{path}:{line_number}"),
                source_scope=_require_str(value, "source_scope", f"{path}:{line_number}"),
                suffix=_require_str(value, "suffix", f"{path}:{line_number}"),
                normalized_stem=_require_str(
                    value,
                    "normalized_stem",
                    f"{path}:{line_number}",
                ),
            )
        )
    return tuple(nodes)


def _load_edges(path: Path) -> tuple[DocumentRelationEdge, ...]:
    edges: list[DocumentRelationEdge] = []
    for line_number, value in _load_jsonl(path):
        relation_type = _require_str(value, "relation_type", f"{path}:{line_number}")
        if relation_type not in _RELATION_TYPES:
            raise RelationGraphError(f"{path}:{line_number}: 未対応のrelation_typeです。")
        edges.append(
            DocumentRelationEdge(
                source_path=_require_str(value, "source_path", f"{path}:{line_number}"),
                target_path=_require_str(value, "target_path", f"{path}:{line_number}"),
                relation_type=cast(RelationType, relation_type),
            )
        )
    return tuple(edges)


def _load_jsonl(path: Path) -> tuple[tuple[int, dict[str, Any]], ...]:
    if not path.is_file():
        raise RelationGraphError(f"必須ファイルが存在しません: {path}")
    records: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if line.strip() == "":
                raise RelationGraphError(f"{path}:{line_number}: 空行は使用できません。")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RelationGraphError(f"{path}:{line_number}: JSONオブジェクトが必要です。")
            records.append((line_number, value))
    return tuple(records)


def _require_str(mapping: dict[str, Any], key: str, source: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise RelationGraphError(f"{source}: {key}: 文字列が必要です。")
    return value


def _require_int(mapping: dict[str, Any], key: str, source: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RelationGraphError(f"{source}: {key}: 整数が必要です。")
    return value
