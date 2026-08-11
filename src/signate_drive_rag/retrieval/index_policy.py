"""検索インデックスへ登録するチャンクの共通選別規則。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import cast

from signate_drive_rag.chunking.models import RetrievalChunk
from signate_drive_rag.domain.extracted_document import JsonValue

SEARCH_INDEX_POLICY_NAME = "search_index_v1"
EXCLUDED_SEARCH_SUFFIXES = frozenset({".lock"})
DEDUPLICATED_CHUNKS_METADATA_KEY = "deduplicated_source_chunks"

_STANDALONE_LOCATOR_UNIT_TYPES = frozenset(
    {
        "pdf_page_ocr",
        "pdf_page_text",
        "pptx_slide_text",
    }
)
_STANDALONE_NUMBER_PATTERN = re.compile(
    r"(?:page|p|slide|no\.?)?\s*[-#:]?\s*(\d{1,5})(?:\s*/\s*\d{1,5})?\s*[.)]?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SearchIndexSelection:
    """検索インデックスへ登録するチャンクと除外内訳。"""

    chunks: tuple[RetrievalChunk, ...]
    input_chunk_count: int
    excluded_by_reason: dict[str, int]

    def to_manifest_record(self) -> dict[str, JsonValue]:
        """同じ選別規則を再現できるmanifest情報を返す。"""
        return {
            "name": SEARCH_INDEX_POLICY_NAME,
            "input_chunk_count": self.input_chunk_count,
            "indexed_chunk_count": len(self.chunks),
            "excluded_suffixes": cast(JsonValue, sorted(EXCLUDED_SEARCH_SUFFIXES)),
            "excluded_by_reason": dict(sorted(self.excluded_by_reason.items())),
        }


def select_search_index_chunks(
    chunks: Sequence[RetrievalChunk],
) -> SearchIndexSelection:
    """原本位置を失わない範囲で、検索候補として有効なチャンクを選ぶ。"""
    candidates: list[tuple[int, RetrievalChunk]] = []
    excluded_counts: Counter[str] = Counter()
    for input_index, chunk in enumerate(chunks):
        if _suffix(chunk) in EXCLUDED_SEARCH_SUFFIXES:
            excluded_counts["excluded_suffix"] += 1
            continue
        if _is_standalone_locator_marker(chunk):
            excluded_counts["standalone_locator_marker"] += 1
            continue
        candidates.append((input_index, chunk))

    selected = _deduplicate_within_source(candidates, excluded_counts)
    return SearchIndexSelection(
        chunks=selected,
        input_chunk_count=len(chunks),
        excluded_by_reason=dict(sorted(excluded_counts.items())),
    )


def _deduplicate_within_source(
    candidates: list[tuple[int, RetrievalChunk]],
    excluded_counts: Counter[str],
) -> tuple[RetrievalChunk, ...]:
    """異なる原本や抽出単位を混同しない範囲で包含チャンクを統合する。"""
    grouped: dict[tuple[object, ...], list[tuple[int, RetrievalChunk]]] = {}
    for input_index, chunk in candidates:
        grouped.setdefault(_source_group_key(chunk), []).append((input_index, chunk))

    selected: list[tuple[int, RetrievalChunk]] = []
    for group in grouped.values():
        ordered = sorted(group, key=_deduplication_sort_key)
        canonical_chunks: list[tuple[int, RetrievalChunk]] = []
        duplicate_records: dict[int, list[dict[str, JsonValue]]] = {}
        for input_index, chunk in ordered:
            canonical_position = _find_covering_chunk(chunk, canonical_chunks)
            if canonical_position is None:
                canonical_chunks.append((input_index, chunk))
                continue
            duplicate_records.setdefault(canonical_position, []).append(
                _duplicate_provenance(chunk)
            )
            excluded_counts["duplicate_within_source"] += 1

        for canonical_position, (input_index, chunk) in enumerate(canonical_chunks):
            provenance = duplicate_records.get(canonical_position)
            if provenance:
                chunk = _with_duplicate_provenance(chunk, provenance)
            selected.append((input_index, chunk))

    return tuple(chunk for _input_index, chunk in sorted(selected, key=lambda item: item[0]))


def _source_group_key(chunk: RetrievalChunk) -> tuple[object, ...]:
    source_locator = chunk.metadata.get("source_locator")
    normalized_source_locator = source_locator if isinstance(source_locator, str) else None
    return (
        chunk.relative_path,
        chunk.parser_name,
        chunk.unit_type,
        chunk.source_unit_indices,
        normalized_source_locator,
    )


def _deduplication_sort_key(
    item: tuple[int, RetrievalChunk],
) -> tuple[int, int, int, str]:
    input_index, chunk = item
    character_range = _character_range(chunk)
    if character_range is None:
        return (1, input_index, 0, chunk.chunk_id)
    start, end = character_range
    # 同じ開始位置では広い範囲を先に選び、包含される断片を代表元へ集約する。
    return (0, start, -end, chunk.chunk_id)


def _find_covering_chunk(
    candidate: RetrievalChunk,
    canonical_chunks: list[tuple[int, RetrievalChunk]],
) -> int | None:
    for position, (_input_index, canonical) in enumerate(canonical_chunks):
        if _has_no_unique_content(candidate, canonical):
            return position
    return None


def _has_no_unique_content(candidate: RetrievalChunk, canonical: RetrievalChunk) -> bool:
    candidate_text = _normalized_text(candidate.text)
    canonical_text = _normalized_text(canonical.text)
    if candidate_text == "" or canonical_text == "":
        return False

    candidate_range = _character_range(candidate)
    canonical_range = _character_range(canonical)
    if candidate_range is None or canonical_range is None:
        # 位置を証明できない同文は、意図した反復見出しや表の値である可能性を残す。
        return False

    candidate_start, candidate_end = candidate_range
    canonical_start, canonical_end = canonical_range
    is_contained = canonical_start <= candidate_start and candidate_end <= canonical_end
    return is_contained and candidate_text in canonical_text


def _character_range(chunk: RetrievalChunk) -> tuple[int, int] | None:
    start = chunk.metadata.get("start_character")
    end = chunk.metadata.get("end_character")
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        return None
    return start, end


def _duplicate_provenance(chunk: RetrievalChunk) -> dict[str, JsonValue]:
    character_range = _character_range(chunk)
    return {
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "locator": chunk.locator,
        "start_character": None if character_range is None else character_range[0],
        "end_character": None if character_range is None else character_range[1],
    }


def _with_duplicate_provenance(
    chunk: RetrievalChunk,
    provenance: list[dict[str, JsonValue]],
) -> RetrievalChunk:
    metadata = dict(chunk.metadata)
    existing = metadata.get(DEDUPLICATED_CHUNKS_METADATA_KEY)
    combined: list[JsonValue] = []
    if isinstance(existing, list):
        combined.extend(existing)
    combined.extend(cast(list[JsonValue], provenance))
    metadata[DEDUPLICATED_CHUNKS_METADATA_KEY] = combined
    return RetrievalChunk(
        chunk_id=chunk.chunk_id,
        relative_path=chunk.relative_path,
        parser_name=chunk.parser_name,
        unit_type=chunk.unit_type,
        text=chunk.text,
        locator=chunk.locator,
        source_unit_indices=chunk.source_unit_indices,
        chunk_index=chunk.chunk_index,
        metadata=metadata,
    )


def _suffix(chunk: RetrievalChunk) -> str:
    metadata_suffix = chunk.metadata.get("suffix")
    if isinstance(metadata_suffix, str):
        return metadata_suffix.lower()
    return PurePosixPath(chunk.relative_path).suffix.lower()


def _is_standalone_locator_marker(chunk: RetrievalChunk) -> bool:
    if chunk.unit_type not in _STANDALONE_LOCATOR_UNIT_TYPES:
        return False
    normalized = unicodedata.normalize("NFKC", chunk.text).strip()
    match = _STANDALONE_NUMBER_PATTERN.fullmatch(normalized)
    if match is None:
        return False
    marker_number = int(match.group(1))
    location_key = "slide_number" if chunk.unit_type.startswith("pptx_") else "page_number"
    location_number = chunk.metadata.get(location_key)
    return type(location_number) is int and location_number == marker_number


def _normalized_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())
