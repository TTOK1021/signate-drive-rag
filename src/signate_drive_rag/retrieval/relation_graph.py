"""原本文書間の関係を保持し、関係質問の検索候補を補完する。"""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal, cast

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.source_hints import (
    compact_text,
    extract_query_source_hints,
)
from signate_drive_rag.retrieval.tokenizer import (
    JapaneseNgramTokenizer,
    WordTokenizer,
    build_context_text,
)

RelationType = Literal[
    "version_variant",
    "notebook_generated_image",
    "same_stem",
    "explicit_reference",
]

RELATION_GRAPH_CHANNEL = "relation_graph"
RELATION_GRAPH_SCHEMA_VERSION = 1

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"})
_VERSION_DIRECTORY_NAMES = frozenset({"old", "archive", "archives", "backup"})
_VERSION_SUFFIX_PATTERN = re.compile(
    r"(?:[._ -](?:final|latest)|[._ -](?:v|ver|version)?\d+|"
    r"[._ -]\d{4}[._-]\d{1,2}[._-]\d{1,2})$",
    flags=re.IGNORECASE,
)
_VERSION_MARKERS = ("旧版", "最新版", "変更前", "変更後", "版違い", "差分", "比較", "変更")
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
_RELATION_QUERY_MARKERS = (
    *_VERSION_MARKERS,
    *_MEDIA_MARKERS,
    "複数資料",
    "両方",
    "それぞれ",
    "改善幅",
    "を用いて",
)
_SCOPE_EXPANSION_MARKERS = (
    "比較",
    "変更",
    "差分",
    "変更前",
    "変更後",
    "両方",
    "それぞれ",
    "改善幅",
    "を用いて",
    "複数資料",
)
_RELATION_PRIORITY: dict[str, int] = {
    "version_variant": 0,
    "notebook_generated_image": 1,
    "explicit_reference": 2,
    "same_stem": 3,
    "same_source_scope": 4,
}


@dataclass(frozen=True, slots=True)
class DocumentRelationNode:
    """関係グラフへ登録した原本文書。"""

    relative_path: str
    source_scope: str
    suffix: str
    normalized_stem: str


@dataclass(frozen=True, slots=True)
class DocumentRelationEdge:
    """2つの原本文書間に検出した無向関係。"""

    source_path: str
    target_path: str
    relation_type: RelationType


@dataclass(frozen=True, slots=True)
class DocumentRelationGraphSummary:
    """軽量文書関係グラフの集計情報。"""

    document_count: int
    edge_count: int
    source_scope_count: int
    by_relation: dict[str, int]


@dataclass(frozen=True, slots=True)
class DocumentRelationGraph:
    """BM25の入力世代に対応する文書関係グラフ。"""

    source_sha256: str
    nodes: tuple[DocumentRelationNode, ...]
    edges: tuple[DocumentRelationEdge, ...]
    summary: DocumentRelationGraphSummary

    def neighbors(
        self,
        relative_path: str,
        *,
        relation_types: frozenset[RelationType] | None = None,
    ) -> tuple[tuple[str, RelationType], ...]:
        """指定原本と直接つながる原本を決定的な順序で返す。"""
        related: list[tuple[str, RelationType]] = []
        for edge in self.edges:
            if relation_types is not None and edge.relation_type not in relation_types:
                continue
            if edge.source_path == relative_path:
                related.append((edge.target_path, edge.relation_type))
            elif edge.target_path == relative_path:
                related.append((edge.source_path, edge.relation_type))
        return tuple(
            sorted(
                related,
                key=lambda item: (
                    _RELATION_PRIORITY[item[1]],
                    item[0].casefold(),
                    item[0],
                ),
            )
        )


class RelationGraphError(ValueError):
    """文書関係グラフが不正またはBM25と異なる世代の場合の例外。"""


def build_document_relation_graph(
    records: tuple[LexicalRecord, ...],
    *,
    source_sha256: str,
) -> DocumentRelationGraph:
    """BM25 recordから原本関係だけを抽出した軽量グラフを構築する。"""
    if source_sha256.strip() == "":
        raise ValueError("source_sha256は空にできません。")
    records_by_path: dict[str, list[LexicalRecord]] = defaultdict(list)
    for record in records:
        records_by_path[record.relative_path].append(record)
    paths = tuple(sorted(records_by_path, key=lambda value: (value.casefold(), value)))
    source_scope_by_path = _source_scope_by_path(paths)
    nodes = tuple(
        DocumentRelationNode(
            relative_path=path,
            source_scope=source_scope_by_path[path],
            suffix=PurePosixPath(path).suffix.casefold(),
            normalized_stem=_normalized_stem(PurePosixPath(path)),
        )
        for path in paths
    )

    edge_keys: set[tuple[str, str, RelationType]] = set()
    _add_version_edges(nodes, edge_keys)
    _add_same_stem_edges(nodes, edge_keys)
    _add_notebook_image_edges(records_by_path, nodes, edge_keys)
    _add_explicit_reference_edges(records_by_path, nodes, edge_keys)
    edges = tuple(
        DocumentRelationEdge(source_path=source, target_path=target, relation_type=relation)
        for source, target, relation in sorted(
            edge_keys,
            key=lambda item: (
                _RELATION_PRIORITY[item[2]],
                item[0].casefold(),
                item[1].casefold(),
                item,
            ),
        )
    )
    relation_counts = Counter(edge.relation_type for edge in edges)
    return DocumentRelationGraph(
        source_sha256=source_sha256,
        nodes=nodes,
        edges=edges,
        summary=DocumentRelationGraphSummary(
            document_count=len(nodes),
            edge_count=len(edges),
            source_scope_count=len({node.source_scope for node in nodes}),
            by_relation={name: relation_counts[name] for name in sorted(relation_counts)},
        ),
    )


class RelationGraphExpander:
    """検索seedから文書関係をたどり、再ランキング専用候補を作る。"""

    def __init__(
        self,
        graph: DocumentRelationGraph,
        records: tuple[LexicalRecord, ...],
    ) -> None:
        records_by_path: dict[str, list[LexicalRecord]] = defaultdict(list)
        for record in records:
            records_by_path[record.relative_path].append(record)
        self._records_by_path = {
            path: tuple(sorted(path_records, key=lambda item: item.record_index))
            for path, path_records in records_by_path.items()
        }
        node_paths = {node.relative_path for node in graph.nodes}
        if not node_paths.issubset(self._records_by_path):
            raise RelationGraphError("関係グラフの原本がBM25 recordに存在しません。")
        self._graph = graph
        self._scope_by_path = {node.relative_path: node.source_scope for node in graph.nodes}
        grouped_paths: dict[str, list[str]] = defaultdict(list)
        for node in graph.nodes:
            grouped_paths[node.source_scope].append(node.relative_path)
        self._paths_by_scope = {
            scope: tuple(sorted(paths, key=lambda value: (value.casefold(), value)))
            for scope, paths in grouped_paths.items()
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
        """関係を求める質問だけ、seed外の原本から候補を返す。"""
        if top_k <= 0:
            raise ValueError("relation graphのtop_kは1以上である必要があります。")
        if max_hops <= 0:
            raise ValueError("relation graphのmax_hopsは1以上である必要があります。")
        if not seeds or not _requires_relation_expansion(query):
            return ()

        seed_paths = tuple(
            dict.fromkeys(
                seed.relative_path
                for seed in sorted(seeds, key=lambda item: (item.rank, item.chunk_id))
                if seed.relative_path in self._scope_by_path
            )
        )
        if not seed_paths:
            return ()
        target_paths = self._related_paths(query, seed_paths, max_hops=max_hops)
        if not target_paths:
            return ()

        query_tokens = self._tokens(query)
        scored_records: list[tuple[int, int, int, LexicalRecord, str, str]] = []
        for path, (distance, relation, source_path) in target_paths.items():
            for record in self._records_by_path.get(path, ()):
                record_tokens = self._tokens(f"{build_context_text(record)}\n{record.text}")
                overlap = len(query_tokens & record_tokens)
                if overlap == 0:
                    continue
                scored_records.append(
                    (
                        distance,
                        -overlap,
                        _RELATION_PRIORITY[relation],
                        record,
                        relation,
                        source_path,
                    )
                )

        ranked = sorted(
            scored_records,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
                item[3].relative_path.casefold(),
                item[3].record_index,
                item[3].chunk_id,
            ),
        )
        selected: list[tuple[LexicalRecord, int, int, str, str]] = []
        selected_per_path: Counter[str] = Counter()
        for distance, negative_overlap, _priority, record, relation, source_path in ranked:
            if selected_per_path[record.relative_path] >= 2:
                continue
            selected.append((record, distance, -negative_overlap, relation, source_path))
            selected_per_path[record.relative_path] += 1
            if len(selected) >= top_k:
                break
        return tuple(
            _graph_search_result(
                record,
                rank=rank,
                distance=distance,
                overlap=overlap,
                relation=relation,
                source_path=source_path,
            )
            for rank, (record, distance, overlap, relation, source_path) in enumerate(
                selected,
                start=1,
            )
        )

    def _tokens(self, text: str) -> frozenset[str]:
        """日本語の助詞差で関係候補を失わない粒度の語集合を返す。"""
        return frozenset((*self._tokenizer.tokenize(text), *self._ngram_tokenizer.tokenize(text)))

    def _related_paths(
        self,
        query: str,
        seed_paths: tuple[str, ...],
        *,
        max_hops: int,
    ) -> dict[str, tuple[int, str, str]]:
        allowed_relations = _allowed_relation_types(query)
        discovered: dict[str, tuple[int, str, str]] = {}
        visited = set(seed_paths)
        queue = deque((path, 0, path) for path in seed_paths)
        while queue:
            path, distance, root_path = queue.popleft()
            if distance >= max_hops:
                continue
            for related_path, relation in self._graph.neighbors(
                path,
                relation_types=allowed_relations,
            ):
                if related_path in visited:
                    continue
                visited.add(related_path)
                next_distance = distance + 1
                discovered[related_path] = (next_distance, relation, root_path)
                queue.append((related_path, next_distance, root_path))

        if any(marker in query for marker in _SCOPE_EXPANSION_MARKERS):
            for seed_path in seed_paths:
                scope = self._scope_by_path[seed_path]
                for related_path in self._paths_by_scope.get(scope, ()):
                    if related_path in visited:
                        continue
                    visited.add(related_path)
                    discovered[related_path] = (1, "same_source_scope", seed_path)
        return discovered


def _source_scope_by_path(paths: tuple[str, ...]) -> dict[str, str]:
    parts_by_path = {path: PurePosixPath(path.replace("\\", "/")).parent.parts for path in paths}
    return {path: "/".join(parts[:2]) if parts else "." for path, parts in parts_by_path.items()}


def _normalized_stem(path: PurePosixPath) -> str:
    return compact_text(_VERSION_SUFFIX_PATTERN.sub("", path.stem))


def _version_family(node: DocumentRelationNode) -> tuple[str, str, str]:
    parent = PurePosixPath(node.relative_path).parent
    normalized_parent = "/".join(
        compact_text(part)
        for part in parent.parts
        if part.casefold() not in _VERSION_DIRECTORY_NAMES
    )
    return node.source_scope, f"{normalized_parent}/{node.normalized_stem}", node.suffix


def _add_version_edges(
    nodes: tuple[DocumentRelationNode, ...],
    edge_keys: set[tuple[str, str, RelationType]],
) -> None:
    grouped: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for node in nodes:
        grouped[_version_family(node)].append(node.relative_path)
    for paths in grouped.values():
        if len(paths) < 2:
            continue
        for index, first in enumerate(sorted(paths)):
            for second in sorted(paths)[index + 1 :]:
                _add_edge(edge_keys, first, second, "version_variant")


def _add_same_stem_edges(
    nodes: tuple[DocumentRelationNode, ...],
    edge_keys: set[tuple[str, str, RelationType]],
) -> None:
    grouped: dict[tuple[str, str], list[DocumentRelationNode]] = defaultdict(list)
    for node in nodes:
        if len(node.normalized_stem) >= 4:
            grouped[(node.source_scope, node.normalized_stem)].append(node)
    for stem_nodes in grouped.values():
        ordered = sorted(stem_nodes, key=lambda item: item.relative_path)
        for index, first in enumerate(ordered):
            for second in ordered[index + 1 :]:
                if first.suffix == second.suffix:
                    continue
                _add_edge(edge_keys, first.relative_path, second.relative_path, "same_stem")


def _add_notebook_image_edges(
    records_by_path: dict[str, list[LexicalRecord]],
    nodes: tuple[DocumentRelationNode, ...],
    edge_keys: set[tuple[str, str, RelationType]],
) -> None:
    nodes_by_scope: dict[str, list[DocumentRelationNode]] = defaultdict(list)
    for node in nodes:
        nodes_by_scope[node.source_scope].append(node)
    for notebook in nodes:
        if notebook.suffix != ".ipynb":
            continue
        compact_source = compact_text(
            "\n".join(record.text for record in records_by_path[notebook.relative_path])
        )
        for image in nodes_by_scope[notebook.source_scope]:
            if image.suffix not in _IMAGE_SUFFIXES:
                continue
            image_path = PurePosixPath(image.relative_path)
            if (
                compact_text(image_path.name) in compact_source
                or compact_text(image_path.stem) in compact_source
            ):
                _add_edge(
                    edge_keys,
                    notebook.relative_path,
                    image.relative_path,
                    "notebook_generated_image",
                )


def _add_explicit_reference_edges(
    records_by_path: dict[str, list[LexicalRecord]],
    nodes: tuple[DocumentRelationNode, ...],
    edge_keys: set[tuple[str, str, RelationType]],
) -> None:
    nodes_by_scope: dict[str, list[DocumentRelationNode]] = defaultdict(list)
    for node in nodes:
        nodes_by_scope[node.source_scope].append(node)
    for source in nodes:
        referenced_names = {
            compact_text(filename)
            for record in records_by_path[source.relative_path]
            for filename in extract_query_source_hints(record.text).filenames
        }
        if not referenced_names:
            continue
        for target in nodes_by_scope[source.source_scope]:
            if target.relative_path == source.relative_path:
                continue
            target_path = PurePosixPath(target.relative_path)
            if compact_text(target_path.name) in referenced_names:
                _add_edge(
                    edge_keys,
                    source.relative_path,
                    target.relative_path,
                    "explicit_reference",
                )


def _add_edge(
    edge_keys: set[tuple[str, str, RelationType]],
    first_path: str,
    second_path: str,
    relation_type: RelationType,
) -> None:
    if first_path == second_path:
        return
    source, target = sorted((first_path, second_path), key=lambda value: (value.casefold(), value))
    edge_keys.add((source, target, relation_type))


def _requires_relation_expansion(query: str) -> bool:
    normalized_query = query.casefold()
    return any(marker.casefold() in normalized_query for marker in _RELATION_QUERY_MARKERS)


def _allowed_relation_types(query: str) -> frozenset[RelationType]:
    normalized_query = query.casefold()
    relations: set[RelationType] = {"explicit_reference", "same_stem"}
    if any(marker.casefold() in normalized_query for marker in _VERSION_MARKERS):
        relations.add("version_variant")
    if any(marker.casefold() in normalized_query for marker in _MEDIA_MARKERS):
        relations.add("notebook_generated_image")
    return frozenset(relations)


def _graph_search_result(
    record: LexicalRecord,
    *,
    rank: int,
    distance: int,
    overlap: int,
    relation: str,
    source_path: str,
) -> SearchResult:
    metadata: dict[str, JsonValue] = dict(record.metadata)
    metadata.update(
        {
            "graph_relation": relation,
            "graph_source_path": source_path,
            "graph_hops": distance,
        }
    )
    return SearchResult(
        rank=rank,
        chunk_id=record.chunk_id,
        relative_path=record.relative_path,
        locator=record.locator,
        parser_name=record.parser_name,
        unit_type=record.unit_type,
        score=float(overlap) / max(distance, 1),
        channel_ranks={RELATION_GRAPH_CHANNEL: rank},
        text=record.text,
        metadata=metadata,
    )


def relation_graph_node_to_record(node: DocumentRelationNode) -> dict[str, JsonValue]:
    """文書頂点をJSON互換表現へ変換する。"""
    return cast(
        dict[str, JsonValue],
        {
            "relative_path": node.relative_path,
            "source_scope": node.source_scope,
            "suffix": node.suffix,
            "normalized_stem": node.normalized_stem,
        },
    )


def relation_graph_edge_to_record(edge: DocumentRelationEdge) -> dict[str, JsonValue]:
    """文書関係エッジをJSON互換表現へ変換する。"""
    return cast(
        dict[str, JsonValue],
        {
            "source_path": edge.source_path,
            "target_path": edge.target_path,
            "relation_type": edge.relation_type,
        },
    )
