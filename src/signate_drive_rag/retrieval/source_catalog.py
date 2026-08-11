"""検索候補に依存せず原本と関連ファイルを解決するカタログ。"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType

from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult
from signate_drive_rag.retrieval.source_hints import (
    compact_text,
    extract_query_source_hints,
    match_source_path,
)
from signate_drive_rag.retrieval.tokenizer import WordTokenizer, build_context_text

SOURCE_FILE_CHANNEL = "source_file"
PRIMARY_FILENAME_RELATION = "primary_filename"
PRIMARY_STEM_RELATION = "primary_stem"
PRIMARY_SOURCE_LABEL_RELATION = "primary_source_label"
NOTEBOOK_IMAGE_RELATION = "notebook_generated_image"
VERSION_VARIANT_RELATION = "version_variant"
SOURCE_ALIAS_RELATION = "source_alias"

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"})
_VERSION_DIRECTORY_NAMES = frozenset({"old", "archive", "archives", "backup"})
_VERSION_SUFFIX_PATTERN = re.compile(
    r"(?:[._ -](?:v|ver|version)?\d+|[._ -]\d{4}[._-]\d{1,2}[._-]\d{1,2})$",
    flags=re.IGNORECASE,
)
_TABLE_ROW_PATTERN = re.compile(r"^行\d+:\s*(.+)$")
_ALIAS_SEPARATOR_PATTERN = re.compile(r"[,、\u00a0]+")
_ALIAS_TABLE_HEADER_MARKERS = ("正式名称", "社内用語", "主略称", "別名")


@dataclass(frozen=True, slots=True)
class SourceResolution:
    """質問から解決した原本と、その関連原本。"""

    primary_paths: tuple[str, ...]
    related_paths: tuple[str, ...]
    relation_by_path: Mapping[str, str]

    @property
    def all_paths(self) -> tuple[str, ...]:
        """主原本を先頭にした決定的な対象パスを返す。"""
        return (*self.primary_paths, *self.related_paths)


class SourceCatalog:
    """BM25全recordから原本を先に特定し、原本内部を検索する。"""

    def __init__(self, records: tuple[LexicalRecord, ...]) -> None:
        records_by_path: dict[str, list[LexicalRecord]] = defaultdict(list)
        for record in records:
            records_by_path[record.relative_path].append(record)
        self._records_by_path = {
            path: tuple(sorted(path_records, key=lambda item: item.record_index))
            for path, path_records in sorted(records_by_path.items())
        }
        self._paths = tuple(self._records_by_path)
        self._group_by_path = _source_group_by_path(self._paths)
        self._alias_entries = _build_alias_entries(records)
        self._tokenizer = WordTokenizer()

    def resolve(self, query: str) -> SourceResolution:
        """質問中のファイル手掛かりを全原本パスへ照合する。"""
        hints = extract_query_source_hints(query)
        primary_relations: dict[str, str] = {}
        for path in self._paths:
            match = match_source_path(hints, path)
            if match.filename_matches:
                primary_relations[path] = PRIMARY_FILENAME_RELATION

        if not primary_relations:
            compact_query = compact_text(query)
            source_aligned_paths = _source_aligned_paths(self._paths, hints.source_label)
            for path in source_aligned_paths:
                stem = compact_text(PurePosixPath(path).stem)
                if _is_usable_stem(stem) and stem in compact_query:
                    primary_relations[path] = PRIMARY_STEM_RELATION

        if (
            not primary_relations
            and hints.source_label is not None
            and hints.requires_source_label_match
        ):
            for path in self._paths:
                if match_source_path(hints, path).source_label_matches:
                    primary_relations[path] = PRIMARY_SOURCE_LABEL_RELATION

        if not primary_relations and hints.source_label is not None:
            alias_groups = self._alias_groups(hints.source_label)
            for path in self._paths:
                if self._group_by_path[path] not in alias_groups:
                    continue
                if (
                    hints.extensions
                    and PurePosixPath(path).suffix.casefold() not in hints.extensions
                ):
                    continue
                primary_relations[path] = SOURCE_ALIAS_RELATION

        if hints.source_label is not None and primary_relations:
            directly_aligned = {
                path: relation
                for path, relation in primary_relations.items()
                if match_source_path(hints, path).source_label_matches
            }
            if directly_aligned:
                primary_relations = directly_aligned

        primary_relations = _select_primary_versions(primary_relations, query)

        primary_paths = tuple(sorted(primary_relations, key=_preferred_path_sort_key))
        related_relations = self._related_paths(primary_paths)
        relation_by_path = {**primary_relations, **related_relations}
        return SourceResolution(
            primary_paths=primary_paths,
            related_paths=tuple(sorted(related_relations, key=_preferred_path_sort_key)),
            relation_by_path=MappingProxyType(relation_by_path),
        )

    def _alias_groups(self, source_label: str) -> frozenset[str]:
        """文書内の略称対応行を案件グループへ結び付ける。"""
        compact_label = compact_text(source_label)
        if compact_label == "":
            return frozenset()
        formal_names = tuple(
            compact_text(formal_name)
            for alias, formal_name in self._alias_entries
            if compact_text(alias) == compact_label
        )
        if not formal_names:
            return frozenset()
        groups = frozenset(self._group_by_path.values())
        return frozenset(
            group
            for group in groups
            if (
                len(compact_text(PurePosixPath(group).name)) >= 4
                and any(
                    compact_text(PurePosixPath(group).name) in formal_name
                    for formal_name in formal_names
                )
            )
        )

    def search(
        self,
        query: str,
        *,
        top_k: int,
        resolution: SourceResolution | None = None,
        channel: str = SOURCE_FILE_CHANNEL,
    ) -> tuple[SearchResult, ...]:
        """解決済み原本の内部だけを軽量な語一致で決定的に検索する。"""
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        if channel.strip() == "":
            raise ValueError("原本内部検索のchannelは空にできません。")
        resolved = resolution or self.resolve(query)
        if not resolved.primary_paths:
            return ()

        query_tokens = frozenset(self._tokenizer.tokenize(query))
        scored: list[tuple[int, int, LexicalRecord]] = []
        primary_paths = frozenset(resolved.primary_paths)
        for path in resolved.all_paths:
            relation_priority = 2 if path in primary_paths else 1
            for record in self._records_by_path.get(path, ()):
                record_tokens = frozenset(
                    self._tokenizer.tokenize(f"{record.text}\n{build_context_text(record)}")
                )
                overlap = len(query_tokens & record_tokens)
                scored.append((relation_priority, overlap, record))

        ranked = sorted(
            scored,
            key=lambda item: (
                -item[0],
                -item[1],
                item[2].relative_path.casefold(),
                item[2].record_index,
                item[2].chunk_id,
            ),
        )[:top_k]
        return tuple(
            _to_search_result(
                record,
                rank=rank,
                relation=resolved.relation_by_path[record.relative_path],
                overlap=overlap,
                channel=channel,
            )
            for rank, (_priority, overlap, record) in enumerate(ranked, start=1)
        )

    def records_for_paths(self, paths: tuple[str, ...]) -> tuple[LexicalRecord, ...]:
        """構造化処理向けに、指定原本の全recordを順序固定で返す。"""
        return tuple(record for path in paths for record in self._records_by_path.get(path, ()))

    def all_records(self) -> tuple[LexicalRecord, ...]:
        """原本未解決時の厳格な構造照合向けに全recordを順序固定で返す。"""
        return self.records_for_paths(self._paths)

    def query_alias_expansions(self, query: str) -> tuple[tuple[str, str], ...]:
        """文書内の用語対応表から、質問に含まれる略称と正式表現を返す。"""
        expansions: dict[tuple[str, str], int] = {}
        for alias, formal_name in self._alias_entries:
            position = _alias_position(query, alias)
            if position is not None:
                expansions[(alias, formal_name)] = position
        return tuple(
            expansion
            for expansion, _position in sorted(
                expansions.items(),
                key=lambda item: (item[1], -len(item[0][0]), item[0]),
            )
        )

    def _related_paths(self, primary_paths: tuple[str, ...]) -> dict[str, str]:
        related: dict[str, str] = {}
        primary_set = frozenset(primary_paths)
        for primary_path in primary_paths:
            primary = PurePosixPath(primary_path)
            for candidate_path in self._paths:
                if candidate_path in primary_set or candidate_path in related:
                    continue
                candidate = PurePosixPath(candidate_path)
                if not _same_source_scope(primary, candidate):
                    continue
                if _is_notebook_image_relation(primary_path, candidate_path, self._records_by_path):
                    related[candidate_path] = NOTEBOOK_IMAGE_RELATION
                    continue
                if _version_family_key(primary) == _version_family_key(candidate):
                    related[candidate_path] = VERSION_VARIANT_RELATION
        return related


def _source_aligned_paths(paths: tuple[str, ...], source_label: str | None) -> tuple[str, ...]:
    if source_label is None:
        return paths
    compact_label = compact_text(source_label)
    aligned = tuple(path for path in paths if compact_label in compact_text(path))
    return aligned or paths


def _is_usable_stem(stem: str) -> bool:
    """短いASCII語の偶然一致を避けつつ、日本語の文書種別名を許容する。"""
    return len(stem) >= 4 or (len(stem) >= 3 and not stem.isascii())


def _source_group_by_path(paths: tuple[str, ...]) -> dict[str, str]:
    parts_by_path = {path: PurePosixPath(path.replace("\\", "/")).parts for path in paths}
    second_parts_by_root: dict[str, set[str]] = defaultdict(set)
    for parts in parts_by_path.values():
        if len(parts) >= 2:
            second_parts_by_root[parts[0]].add(parts[1])
    return {
        path: "/".join(
            parts[
                : 2
                if len(parts) >= 2 and len(second_parts_by_root.get(parts[0], set())) >= 2
                else 1
            ]
        )
        for path, parts in parts_by_path.items()
    }


def _alias_position(query: str, alias: str) -> int | None:
    if alias == "":
        return None
    normalized_query = query.casefold()
    normalized_alias = alias.casefold()
    if normalized_alias.isascii():
        match = re.search(
            rf"(?<![A-Za-z0-9_-]){re.escape(normalized_alias)}(?![A-Za-z0-9_-])",
            normalized_query,
        )
        return None if match is None else match.start()
    position = normalized_query.find(normalized_alias)
    return None if position < 0 else position


def _build_alias_entries(records: tuple[LexicalRecord, ...]) -> tuple[tuple[str, str], ...]:
    entries: set[tuple[str, str]] = set()
    for record in records:
        first_line = record.text.partition("\n")[0]
        if not any(marker in first_line for marker in _ALIAS_TABLE_HEADER_MARKERS):
            continue
        for line in record.text.splitlines():
            match = _TABLE_ROW_PATTERN.match(line.strip())
            if match is None:
                continue
            values = [value.strip(" *") for value in match.group(1).split(" | ")]
            if len(values) < 2 or values[0] == "" or values[1] == "":
                continue
            for alias in _ALIAS_SEPARATOR_PATTERN.split(values[1]):
                stripped_alias = alias.strip()
                if stripped_alias != "":
                    entries.add((stripped_alias, values[0]))
    return tuple(sorted(entries, key=lambda item: (item[0].casefold(), item[1].casefold())))


def _is_notebook_image_relation(
    first_path: str,
    second_path: str,
    records_by_path: dict[str, tuple[LexicalRecord, ...]],
) -> bool:
    first = PurePosixPath(first_path)
    second = PurePosixPath(second_path)
    pair = ((first_path, first, second_path, second), (second_path, second, first_path, first))
    for notebook_path, notebook, _image_path, image in pair:
        if notebook.suffix.casefold() != ".ipynb" or image.suffix.casefold() not in _IMAGE_SUFFIXES:
            continue
        image_name = compact_text(image.name)
        image_stem = compact_text(image.stem)
        if any(
            image_name in compact_text(record.text) or image_stem in compact_text(record.text)
            for record in records_by_path.get(notebook_path, ())
        ):
            return True
    return False


def _same_source_scope(first: PurePosixPath, second: PurePosixPath) -> bool:
    first_parts = first.parts[:-1]
    second_parts = second.parts[:-1]
    common_count = 0
    for first_part, second_part in zip(first_parts, second_parts, strict=False):
        if compact_text(first_part) != compact_text(second_part):
            break
        common_count += 1
    return common_count >= min(2, len(first_parts), len(second_parts))


def _version_family_key(path: PurePosixPath) -> tuple[tuple[str, ...], str, str]:
    normalized_parent = tuple(
        compact_text(part)
        for part in path.parts[:-1]
        if part.casefold() not in _VERSION_DIRECTORY_NAMES
    )
    normalized_stem = compact_text(_VERSION_SUFFIX_PATTERN.sub("", path.stem))
    return normalized_parent, normalized_stem, path.suffix.casefold()


def _preferred_path_sort_key(path: str) -> tuple[int, str]:
    parts = tuple(part.casefold() for part in PurePosixPath(path).parts)
    is_old = any(part in _VERSION_DIRECTORY_NAMES for part in parts)
    return (1 if is_old else 0, path.casefold())


def _select_primary_versions(relations: dict[str, str], query: str) -> dict[str, str]:
    grouped: dict[tuple[tuple[str, ...], str, str], list[str]] = defaultdict(list)
    for path in relations:
        grouped[_version_family_key(PurePosixPath(path))].append(path)

    selected: dict[str, str] = {}
    old_only = any(marker in query.casefold() for marker in ("旧版", "old")) and not any(
        marker in query for marker in ("最新版", "比較", "変更前", "変更後")
    )
    for paths in grouped.values():
        candidates = sorted(paths, key=_preferred_path_sort_key)
        if old_only:
            old_candidates = [path for path in candidates if _is_old_path(path)]
            if old_candidates:
                candidates = old_candidates
        selected_path = candidates[0]
        selected[selected_path] = relations[selected_path]
    return selected


def _is_old_path(path: str) -> bool:
    return any(part.casefold() in _VERSION_DIRECTORY_NAMES for part in PurePosixPath(path).parts)


def _to_search_result(
    record: LexicalRecord,
    *,
    rank: int,
    relation: str,
    overlap: int,
    channel: str,
) -> SearchResult:
    metadata = dict(record.metadata)
    metadata["source_relation"] = relation
    return SearchResult(
        rank=rank,
        chunk_id=record.chunk_id,
        relative_path=record.relative_path,
        locator=record.locator,
        parser_name=record.parser_name,
        unit_type=record.unit_type,
        score=float(overlap),
        channel_ranks={channel: rank},
        text=record.text,
        metadata=metadata,
    )


def synthetic_chunk_id(*parts: str) -> str:
    """決定的処理で生成した検索根拠の識別子を作る。"""
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
