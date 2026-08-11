"""抽出構造と原本関係だけから型付きEvidence Graphを構築する。"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal, cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.relation_graph import (
    RelationType,
    build_document_relation_graph,
)
from signate_drive_rag.retrieval.tokenizer import (
    JapaneseNgramTokenizer,
    WordTokenizer,
    build_context_text,
)

EVIDENCE_GRAPH_BUILD_POLICY = "structure_derived_evidence_graph_v1"
EVIDENCE_GRAPH_CHANNEL = "evidence_graph"
EVIDENCE_GRAPH_SCHEMA_VERSION = 1

EvidenceNodeType = Literal[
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
]
EvidenceEdgeType = Literal[
    "contains",
    "version_variant",
    "notebook_generated_image",
    "same_stem",
    "explicit_reference",
]
EvidenceProvenanceMethod = Literal[
    "path_structure",
    "record_metadata",
    "content_reference",
    "filename_structure",
]
GraphScopeMode = Literal["none", "same_scope", "all_scopes"]

_RELATION_PRIORITY: dict[str, int] = {
    "version_variant": 0,
    "notebook_generated_image": 1,
    "explicit_reference": 2,
    "same_stem": 3,
    "same_scope": 4,
    "all_scopes": 5,
}
_VERSION_MARKERS = ("旧版", "最新版", "変更前", "変更後", "版違い", "差分")
_MEDIA_MARKERS = (
    "notebook",
    "ipynb",
    "画像",
    "図",
    "グラフ",
    "figure",
    "可視化",
    "あわせて",
)
_RELATION_MARKERS = (
    "比較",
    "変更",
    "差分",
    "両方",
    "それぞれ",
    "改善幅",
    "を用いて",
    "複数資料",
    "関連資料",
    "参照",
    "以前",
    "以降",
)
_GLOBAL_SCOPE_MARKERS = ("全案件", "全プロジェクト", "すべての案件", "各案件")
_SAME_SCOPE_MARKERS = (
    "比較",
    "変更",
    "差分",
    "両方",
    "それぞれ",
    "改善幅",
    "を用いて",
    "複数資料",
    "以前",
    "以降",
)
_STRUCTURE_MARKERS: tuple[tuple[EvidenceNodeType, tuple[str, ...]], ...] = (
    ("table", ("表", "条件", "集計", "平均", "合計", "最大", "最小", "行", "列")),
    ("sheet", ("シート", "sheet", "excel", "xlsx")),
    ("slide", ("スライド", "提案書", "pptx")),
    ("page", ("ページ", "pdf")),
    ("section", ("見出し", "章", "節", "スコープ", "項")),
    ("notebook_cell", ("notebook", "ipynb", "セル", "出力")),
    ("code", ("コード", "関数", "変数", "dtype", "python", ".py")),
    ("figure", ("画像", "図", "グラフ", "figure", "可視化")),
)
_PAGE_PATTERN = re.compile(r"(?:^|/)page:(\d+)")
_SLIDE_PATTERN = re.compile(r"(?:^|/)slide:(\d+)")
_CELL_PATTERN = re.compile(r"(?:^|/)cell:(\d+)")
_TABLE_PATTERN = re.compile(r"^(.*?table:\d+)")


@dataclass(frozen=True, slots=True)
class EvidenceProvenance:
    """グラフ要素を原本位置へ戻すための導出情報。"""

    method: EvidenceProvenanceMethod
    relative_path: str
    locator: str | None


@dataclass(frozen=True, slots=True)
class EvidenceNode:
    """型と原本位置を持つEvidence Graphの頂点。"""

    node_id: str
    node_type: EvidenceNodeType
    label: str
    relative_path: str | None
    locator: str | None
    chunk_id: str | None


@dataclass(frozen=True, slots=True)
class EvidenceEdge:
    """導出根拠を持つEvidence Graphの有向辺。"""

    source_node_id: str
    target_node_id: str
    edge_type: EvidenceEdgeType
    provenance: tuple[EvidenceProvenance, ...]


@dataclass(frozen=True, slots=True)
class EvidenceGraphSummary:
    """型付きEvidence Graphの集計情報。"""

    node_count: int
    edge_count: int
    by_node_type: dict[str, int]
    by_edge_type: dict[str, int]


@dataclass(frozen=True, slots=True)
class EvidenceGraph:
    """特定質問を使わず抽出構造だけから構築したEvidence Graph。"""

    source_sha256: str
    build_policy: str
    nodes: tuple[EvidenceNode, ...]
    edges: tuple[EvidenceEdge, ...]
    summary: EvidenceGraphSummary


@dataclass(frozen=True, slots=True)
class EvidenceGraphQueryPlan:
    """質問表現から一般化可能なグラフ探索条件を表す。"""

    relation_types: frozenset[RelationType]
    preferred_node_types: frozenset[EvidenceNodeType]
    scope_mode: GraphScopeMode


@dataclass(frozen=True, slots=True)
class _StructureDescriptor:
    node_type: EvidenceNodeType
    key: str
    label: str
    locator: str | None


class EvidenceGraphError(ValueError):
    """Evidence Graphの構造または入力世代が不正な場合の例外。"""


def build_evidence_graph(
    records: tuple[LexicalRecord, ...],
    *,
    source_sha256: str,
) -> EvidenceGraph:
    """BM25 recordの構造metadataだけから型付きグラフを構築する。"""
    if source_sha256.strip() == "":
        raise ValueError("source_sha256は空にできません。")
    document_graph = build_document_relation_graph(records, source_sha256=source_sha256)
    nodes_by_id: dict[str, EvidenceNode] = {}
    edge_provenance: dict[tuple[str, str, EvidenceEdgeType], set[EvidenceProvenance]] = defaultdict(
        set
    )
    document_node_by_path: dict[str, str] = {}
    scope_node_by_name: dict[str, str] = {}

    for document in document_graph.nodes:
        scope_node_id = scope_node_by_name.setdefault(
            document.source_scope,
            _node_id("source_scope", document.source_scope),
        )
        nodes_by_id.setdefault(
            scope_node_id,
            EvidenceNode(
                node_id=scope_node_id,
                node_type="source_scope",
                label=PurePosixPath(document.source_scope).name,
                relative_path=document.source_scope,
                locator=None,
                chunk_id=None,
            ),
        )
        document_node_id = _node_id("document", document.relative_path)
        document_node_by_path[document.relative_path] = document_node_id
        nodes_by_id[document_node_id] = EvidenceNode(
            node_id=document_node_id,
            node_type="document",
            label=PurePosixPath(document.relative_path).name,
            relative_path=document.relative_path,
            locator=None,
            chunk_id=None,
        )
        _add_evidence_edge(
            edge_provenance,
            scope_node_id,
            document_node_id,
            "contains",
            EvidenceProvenance("path_structure", document.relative_path, None),
        )

    for relation in document_graph.edges:
        _add_evidence_edge(
            edge_provenance,
            document_node_by_path[relation.source_path],
            document_node_by_path[relation.target_path],
            cast(EvidenceEdgeType, relation.relation_type),
            EvidenceProvenance(
                _relation_provenance_method(relation.relation_type),
                relation.source_path,
                None,
            ),
        )

    for record in sorted(records, key=lambda item: (item.record_index, item.chunk_id)):
        document_node_id = document_node_by_path[record.relative_path]
        parent_node_id = document_node_id
        for descriptor in _structure_chain(record):
            structure_node_id = _node_id(
                descriptor.node_type,
                record.relative_path,
                parent_node_id,
                descriptor.key,
            )
            nodes_by_id.setdefault(
                structure_node_id,
                EvidenceNode(
                    node_id=structure_node_id,
                    node_type=descriptor.node_type,
                    label=descriptor.label,
                    relative_path=record.relative_path,
                    locator=descriptor.locator,
                    chunk_id=None,
                ),
            )
            _add_evidence_edge(
                edge_provenance,
                parent_node_id,
                structure_node_id,
                "contains",
                EvidenceProvenance(
                    "record_metadata",
                    record.relative_path,
                    descriptor.locator,
                ),
            )
            parent_node_id = structure_node_id

        chunk_node_id = _node_id("chunk", record.chunk_id)
        nodes_by_id[chunk_node_id] = EvidenceNode(
            node_id=chunk_node_id,
            node_type="chunk",
            label=record.chunk_id,
            relative_path=record.relative_path,
            locator=record.locator,
            chunk_id=record.chunk_id,
        )
        _add_evidence_edge(
            edge_provenance,
            parent_node_id,
            chunk_node_id,
            "contains",
            EvidenceProvenance("record_metadata", record.relative_path, record.locator),
        )

    nodes = tuple(
        sorted(
            nodes_by_id.values(),
            key=lambda node: (
                node.node_type,
                (node.relative_path or "").casefold(),
                node.locator or "",
                node.node_id,
            ),
        )
    )
    edges = tuple(
        EvidenceEdge(
            source_node_id=source,
            target_node_id=target,
            edge_type=edge_type,
            provenance=tuple(
                sorted(
                    provenances,
                    key=lambda item: (
                        item.method,
                        item.relative_path.casefold(),
                        item.locator or "",
                    ),
                )
            ),
        )
        for (source, target, edge_type), provenances in sorted(
            edge_provenance.items(),
            key=lambda item: (item[0][2], item[0][0], item[0][1]),
        )
    )
    node_counts = Counter(node.node_type for node in nodes)
    edge_counts = Counter(edge.edge_type for edge in edges)
    return EvidenceGraph(
        source_sha256=source_sha256,
        build_policy=EVIDENCE_GRAPH_BUILD_POLICY,
        nodes=nodes,
        edges=edges,
        summary=EvidenceGraphSummary(
            node_count=len(nodes),
            edge_count=len(edges),
            by_node_type={name: node_counts[name] for name in sorted(node_counts)},
            by_edge_type={name: edge_counts[name] for name in sorted(edge_counts)},
        ),
    )


def plan_evidence_graph_query(query: str) -> EvidenceGraphQueryPlan | None:
    """固有名詞を使わず、質問の操作と構造語から探索計画を作る。"""
    normalized_query = query.casefold()
    has_relation_intent = any(
        marker.casefold() in normalized_query
        for marker in (*_RELATION_MARKERS, *_VERSION_MARKERS, *_MEDIA_MARKERS)
    )
    if not has_relation_intent:
        return None

    relations: set[RelationType] = {"explicit_reference", "same_stem"}
    if any(marker.casefold() in normalized_query for marker in _VERSION_MARKERS):
        relations.add("version_variant")
    if any(marker.casefold() in normalized_query for marker in _MEDIA_MARKERS):
        relations.add("notebook_generated_image")
    preferred_types = frozenset(
        node_type
        for node_type, markers in _STRUCTURE_MARKERS
        if any(marker.casefold() in normalized_query for marker in markers)
    )
    if any(marker.casefold() in normalized_query for marker in _GLOBAL_SCOPE_MARKERS):
        scope_mode: GraphScopeMode = "all_scopes"
    elif any(marker.casefold() in normalized_query for marker in _SAME_SCOPE_MARKERS):
        scope_mode = "same_scope"
    else:
        scope_mode = "none"
    return EvidenceGraphQueryPlan(
        relation_types=frozenset(relations),
        preferred_node_types=preferred_types,
        scope_mode=scope_mode,
    )


class EvidenceGraphExpander:
    """型付きグラフをたどり、質問構造に合う再ランキング候補を返す。"""

    def __init__(self, graph: EvidenceGraph, records: tuple[LexicalRecord, ...]) -> None:
        self._graph = graph
        self._records_by_chunk_id = {record.chunk_id: record for record in records}
        self._records_by_path: dict[str, tuple[LexicalRecord, ...]] = {}
        grouped_records: dict[str, list[LexicalRecord]] = defaultdict(list)
        for record in records:
            grouped_records[record.relative_path].append(record)
        self._records_by_path = {
            path: tuple(sorted(path_records, key=lambda item: item.record_index))
            for path, path_records in grouped_records.items()
        }
        node_by_id = {node.node_id: node for node in graph.nodes}
        document_paths = {
            node.relative_path
            for node in graph.nodes
            if node.node_type == "document" and node.relative_path is not None
        }
        if not document_paths.issubset(self._records_by_path):
            raise EvidenceGraphError("Evidence Graphの原本がBM25 recordに存在しません。")
        graph_chunk_ids = {
            node.chunk_id
            for node in graph.nodes
            if node.node_type == "chunk" and node.chunk_id is not None
        }
        if graph_chunk_ids != set(self._records_by_chunk_id):
            raise EvidenceGraphError("Evidence GraphとBM25 recordのchunk集合が一致しません。")

        self._document_node_by_path = {
            node.relative_path: node.node_id
            for node in graph.nodes
            if node.node_type == "document" and node.relative_path is not None
        }
        self._path_by_document_node = {
            node_id: path for path, node_id in self._document_node_by_path.items()
        }
        self._scope_by_path: dict[str, str] = {}
        self._paths_by_scope: dict[str, tuple[str, ...]] = {}
        grouped_scope_paths: dict[str, list[str]] = defaultdict(list)
        self._document_relations: dict[str, list[tuple[str, RelationType]]] = defaultdict(list)
        parent_by_child: dict[str, str] = {}
        for edge in graph.edges:
            source = node_by_id[edge.source_node_id]
            target = node_by_id[edge.target_node_id]
            if edge.edge_type == "contains":
                parent_by_child[target.node_id] = source.node_id
                if source.node_type == "source_scope" and target.node_type == "document":
                    path = cast(str, target.relative_path)
                    self._scope_by_path[path] = source.node_id
                    grouped_scope_paths[source.node_id].append(path)
                continue
            if source.node_type == "document" and target.node_type == "document":
                relation = edge.edge_type
                self._document_relations[source.node_id].append((target.node_id, relation))
                self._document_relations[target.node_id].append((source.node_id, relation))
        self._paths_by_scope = {
            scope: tuple(sorted(paths, key=lambda value: (value.casefold(), value)))
            for scope, paths in grouped_scope_paths.items()
        }
        self._node_types_by_chunk_id = {
            node.chunk_id: _ancestor_node_types(
                node.node_id,
                parent_by_child,
                node_by_id,
            )
            for node in graph.nodes
            if node.node_type == "chunk" and node.chunk_id is not None
        }
        self._tokenizer = WordTokenizer()
        self._ngram_tokenizer = JapaneseNgramTokenizer()

    def expand(
        self,
        query: str,
        seeds: tuple[SearchResult, ...],
        *,
        top_k: int,
        max_hops: int = 1,
    ) -> tuple[SearchResult, ...]:
        """関係探索が必要な質問だけ、型と語一致で候補を追加する。"""
        if top_k <= 0:
            raise ValueError("evidence graphのtop_kは1以上である必要があります。")
        if max_hops <= 0:
            raise ValueError("evidence graphのmax_hopsは1以上である必要があります。")
        plan = plan_evidence_graph_query(query)
        if plan is None or not seeds:
            return ()
        seed_paths = tuple(
            dict.fromkeys(
                result.relative_path
                for result in sorted(seeds, key=lambda item: (item.rank, item.chunk_id))
                if result.relative_path in self._document_node_by_path
            )
        )
        if not seed_paths:
            return ()
        target_paths = self._related_paths(seed_paths, plan, max_hops=max_hops)
        if not target_paths:
            return ()

        query_tokens = self._tokens(query)
        scored: list[tuple[int, int, int, int, LexicalRecord, str, str]] = []
        for path, (distance, relation, source_path) in target_paths.items():
            for record in self._records_by_path.get(path, ()):
                record_tokens = self._tokens(f"{build_context_text(record)}\n{record.text}")
                overlap = len(query_tokens & record_tokens)
                structure_types = self._node_types_by_chunk_id[record.chunk_id]
                structure_match = len(plan.preferred_node_types & structure_types)
                if overlap == 0:
                    continue
                scored.append(
                    (
                        distance,
                        _RELATION_PRIORITY[relation],
                        -structure_match,
                        -overlap,
                        record,
                        relation,
                        source_path,
                    )
                )
        ranked = sorted(
            scored,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
                item[3],
                item[4].relative_path.casefold(),
                item[4].record_index,
                item[4].chunk_id,
            ),
        )
        selected: list[tuple[LexicalRecord, int, int, int, str, str]] = []
        selected_per_path: Counter[str] = Counter()
        for (
            distance,
            _priority,
            negative_structure,
            negative_overlap,
            record,
            relation,
            source,
        ) in ranked:
            if selected_per_path[record.relative_path] >= 2:
                continue
            selected.append(
                (record, distance, -negative_overlap, -negative_structure, relation, source)
            )
            selected_per_path[record.relative_path] += 1
            if len(selected) >= top_k:
                break
        return tuple(
            self._to_search_result(
                record,
                rank=rank,
                distance=distance,
                overlap=overlap,
                structure_match=structure_match,
                relation=relation,
                source_path=source_path,
                scope_mode=plan.scope_mode,
            )
            for rank, (
                record,
                distance,
                overlap,
                structure_match,
                relation,
                source_path,
            ) in enumerate(selected, start=1)
        )

    def _related_paths(
        self,
        seed_paths: tuple[str, ...],
        plan: EvidenceGraphQueryPlan,
        *,
        max_hops: int,
    ) -> dict[str, tuple[int, str, str]]:
        discovered: dict[str, tuple[int, str, str]] = {}
        visited = set(seed_paths)
        queue = deque((path, 0, path) for path in seed_paths)
        while queue:
            path, distance, root_path = queue.popleft()
            if distance >= max_hops:
                continue
            document_node_id = self._document_node_by_path[path]
            for target_node_id, relation in self._document_relations.get(
                document_node_id,
                (),
            ):
                if relation not in plan.relation_types:
                    continue
                related_path = self._path_by_document_node[target_node_id]
                if related_path in visited:
                    continue
                visited.add(related_path)
                next_distance = distance + 1
                discovered[related_path] = (next_distance, relation, root_path)
                queue.append((related_path, next_distance, root_path))

        if plan.scope_mode == "same_scope":
            for seed_path in seed_paths:
                scope = self._scope_by_path[seed_path]
                for related_path in self._paths_by_scope.get(scope, ()):
                    if related_path in visited:
                        continue
                    visited.add(related_path)
                    discovered[related_path] = (1, "same_scope", seed_path)
        elif plan.scope_mode == "all_scopes":
            for related_path in sorted(self._document_node_by_path):
                if related_path in visited:
                    continue
                visited.add(related_path)
                discovered[related_path] = (1, "all_scopes", seed_paths[0])
        return discovered

    def _tokens(self, text: str) -> frozenset[str]:
        return frozenset((*self._tokenizer.tokenize(text), *self._ngram_tokenizer.tokenize(text)))

    def _to_search_result(
        self,
        record: LexicalRecord,
        *,
        rank: int,
        distance: int,
        overlap: int,
        structure_match: int,
        relation: str,
        source_path: str,
        scope_mode: GraphScopeMode,
    ) -> SearchResult:
        metadata: dict[str, JsonValue] = dict(record.metadata)
        metadata.update(
            {
                "graph_build_policy": self._graph.build_policy,
                "graph_relation": relation,
                "graph_source_path": source_path,
                "graph_hops": distance,
                "graph_node_types": cast(
                    JsonValue,
                    sorted(self._node_types_by_chunk_id[record.chunk_id]),
                ),
                "graph_scope_mode": scope_mode,
                "graph_structure_match": structure_match,
            }
        )
        return SearchResult(
            rank=rank,
            chunk_id=record.chunk_id,
            relative_path=record.relative_path,
            locator=record.locator,
            parser_name=record.parser_name,
            unit_type=record.unit_type,
            score=float(overlap + (structure_match * 2)) / max(distance, 1),
            channel_ranks={EVIDENCE_GRAPH_CHANNEL: rank},
            text=record.text,
            metadata=metadata,
        )


def _structure_chain(record: LexicalRecord) -> tuple[_StructureDescriptor, ...]:
    descriptors: list[_StructureDescriptor] = []
    locator = record.locator or ""
    page_number = _metadata_int(record.metadata.get("page_number")) or _pattern_int(
        _PAGE_PATTERN,
        locator,
    )
    slide_number = _metadata_int(record.metadata.get("slide_number")) or _pattern_int(
        _SLIDE_PATTERN,
        locator,
    )
    sheet_name = _metadata_str(record.metadata.get("sheet_name"))
    if page_number is not None:
        descriptors.append(
            _StructureDescriptor(
                "page", str(page_number), f"page:{page_number}", f"page:{page_number}"
            )
        )
    if slide_number is not None:
        slide_label = _metadata_str(record.metadata.get("slide_title")) or f"slide:{slide_number}"
        descriptors.append(
            _StructureDescriptor(
                "slide",
                str(slide_number),
                slide_label,
                f"slide:{slide_number}",
            )
        )
    if sheet_name is not None:
        descriptors.append(
            _StructureDescriptor("sheet", sheet_name, sheet_name, f"sheet:{sheet_name}")
        )

    heading_path = _metadata_string_list(record.metadata.get("heading_path"))
    for depth in range(1, len(heading_path) + 1):
        prefix = heading_path[:depth]
        descriptors.append(
            _StructureDescriptor(
                "section",
                "\x1f".join(prefix),
                prefix[-1],
                f"heading:{'/'.join(prefix)}",
            )
        )

    suffix = PurePosixPath(record.relative_path).suffix.casefold()
    cell_number = _pattern_int(_CELL_PATTERN, locator)
    if suffix == ".ipynb" and cell_number is not None:
        descriptors.append(
            _StructureDescriptor(
                "notebook_cell",
                str(cell_number),
                f"cell:{cell_number}",
                f"cell:{cell_number}",
            )
        )
    if "table_rows" in record.unit_type:
        source_locator = _metadata_str(record.metadata.get("source_locator")) or locator
        table_match = _TABLE_PATTERN.match(source_locator)
        table_locator = table_match.group(1) if table_match is not None else source_locator
        descriptors.append(
            _StructureDescriptor("table", table_locator, table_locator, table_locator)
        )
    if suffix == ".py":
        descriptors.append(_StructureDescriptor("code", "file", record.relative_path, None))
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}:
        descriptors.append(
            _StructureDescriptor(
                "figure", "image", PurePosixPath(record.relative_path).name, locator
            )
        )
    return tuple(descriptors)


def _add_evidence_edge(
    edges: dict[tuple[str, str, EvidenceEdgeType], set[EvidenceProvenance]],
    source_node_id: str,
    target_node_id: str,
    edge_type: EvidenceEdgeType,
    provenance: EvidenceProvenance,
) -> None:
    edges[(source_node_id, target_node_id, edge_type)].add(provenance)


def _relation_provenance_method(relation_type: RelationType) -> EvidenceProvenanceMethod:
    if relation_type in {"notebook_generated_image", "explicit_reference"}:
        return "content_reference"
    return "filename_structure"


def _ancestor_node_types(
    node_id: str,
    parent_by_child: dict[str, str],
    node_by_id: dict[str, EvidenceNode],
) -> frozenset[EvidenceNodeType]:
    node_types: set[EvidenceNodeType] = set()
    current = node_id
    while current in parent_by_child:
        current = parent_by_child[current]
        node_type = node_by_id[current].node_type
        if node_type not in {"source_scope", "document"}:
            node_types.add(node_type)
    return frozenset(node_types)


def _node_id(node_type: EvidenceNodeType, *parts: str) -> str:
    payload = "\x1f".join((node_type, *parts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _metadata_str(value: JsonValue | None) -> str | None:
    return value if isinstance(value, str) and value.strip() != "" else None


def _metadata_int(value: JsonValue | None) -> int | None:
    return value if type(value) is int else None


def _metadata_string_list(value: JsonValue | None) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return ()
    return tuple(cast(list[str], value))


def _pattern_int(pattern: re.Pattern[str], value: str) -> int | None:
    match = pattern.search(value)
    return int(match.group(1)) if match is not None else None


def evidence_node_to_record(node: EvidenceNode) -> dict[str, JsonValue]:
    """Evidence nodeをJSON互換表現へ変換する。"""
    return {
        "node_id": node.node_id,
        "node_type": node.node_type,
        "label": node.label,
        "relative_path": node.relative_path,
        "locator": node.locator,
        "chunk_id": node.chunk_id,
    }


def evidence_edge_to_record(edge: EvidenceEdge) -> dict[str, JsonValue]:
    """Evidence edgeをJSON互換表現へ変換する。"""
    return {
        "source_node_id": edge.source_node_id,
        "target_node_id": edge.target_node_id,
        "edge_type": edge.edge_type,
        "provenance": cast(
            JsonValue,
            [
                {
                    "method": item.method,
                    "relative_path": item.relative_path,
                    "locator": item.locator,
                }
                for item in edge.provenance
            ],
        ),
    }
