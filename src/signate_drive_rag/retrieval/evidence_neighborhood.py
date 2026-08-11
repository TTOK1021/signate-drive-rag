"""検索候補と構造的に連続する前後チャンクを根拠候補へ追加する。"""

from collections import defaultdict

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.models import LexicalRecord, SearchResult

NEIGHBOR_CHANNEL = "neighbor"
NEIGHBOR_SEED_LIMIT = 10


class EvidenceNeighborhoodExpander:
    """同じ原本内の前後recordを構造条件付きで展開する。"""

    def __init__(self, records: tuple[LexicalRecord, ...]) -> None:
        records_by_path: dict[str, list[LexicalRecord]] = defaultdict(list)
        for record in records:
            records_by_path[record.relative_path].append(record)
        self._records_by_path = {
            path: tuple(sorted(path_records, key=lambda item: item.record_index))
            for path, path_records in records_by_path.items()
        }
        self._position_by_chunk_id = {
            record.chunk_id: position
            for records_in_path in self._records_by_path.values()
            for position, record in enumerate(records_in_path)
        }

    def expand(
        self,
        seeds: tuple[SearchResult, ...],
        *,
        top_k: int,
    ) -> tuple[SearchResult, ...]:
        """上位seedの直前・直後から重複しない根拠候補を返す。"""
        if top_k <= 0:
            raise ValueError("neighborのtop_kは1以上である必要があります。")
        ordered_seeds = _ordered_unique_seeds(seeds)
        seed_chunk_ids = frozenset(seed.chunk_id for seed in ordered_seeds)
        emitted_chunk_ids: set[str] = set()
        neighbors: list[tuple[LexicalRecord, SearchResult, int]] = []
        for seed in ordered_seeds:
            records = self._records_by_path.get(seed.relative_path)
            position = self._position_by_chunk_id.get(seed.chunk_id)
            if records is None or position is None:
                continue
            for offset in (-1, 1):
                neighbor_position = position + offset
                if not 0 <= neighbor_position < len(records):
                    continue
                neighbor = records[neighbor_position]
                if neighbor.chunk_id in seed_chunk_ids or neighbor.chunk_id in emitted_chunk_ids:
                    continue
                if not _has_compatible_scope(seed, neighbor):
                    continue
                emitted_chunk_ids.add(neighbor.chunk_id)
                neighbors.append((neighbor, seed, offset))
                if len(neighbors) >= top_k:
                    return _to_search_results(neighbors)
        return _to_search_results(neighbors)


def _ordered_unique_seeds(seeds: tuple[SearchResult, ...]) -> tuple[SearchResult, ...]:
    unique: dict[str, SearchResult] = {}
    for seed in sorted(
        seeds,
        key=lambda item: (
            item.rank,
            item.relative_path.casefold(),
            item.chunk_id,
        ),
    ):
        unique.setdefault(seed.chunk_id, seed)
    return tuple(unique.values())


def _has_compatible_scope(seed: SearchResult, neighbor: LexicalRecord) -> bool:
    seed_sheet = _metadata_string(seed.metadata.get("sheet_name"))
    neighbor_sheet = _metadata_string(neighbor.metadata.get("sheet_name"))
    if seed_sheet is not None and neighbor_sheet is not None and seed_sheet != neighbor_sheet:
        return False

    seed_heading = _heading_path(seed.metadata)
    neighbor_heading = _heading_path(neighbor.metadata)
    if seed_heading and neighbor_heading and seed_heading[0] != neighbor_heading[0]:
        return False

    seed_slide = _metadata_int(seed.metadata.get("slide_number"))
    neighbor_slide = _metadata_int(neighbor.metadata.get("slide_number"))
    return not (
        seed_slide is not None
        and neighbor_slide is not None
        and abs(seed_slide - neighbor_slide) > 1
    )


def _to_search_results(
    neighbors: list[tuple[LexicalRecord, SearchResult, int]],
) -> tuple[SearchResult, ...]:
    return tuple(
        _to_search_result(record, seed=seed, offset=offset, rank=rank)
        for rank, (record, seed, offset) in enumerate(neighbors, start=1)
    )


def _to_search_result(
    record: LexicalRecord,
    *,
    seed: SearchResult,
    offset: int,
    rank: int,
) -> SearchResult:
    metadata: dict[str, JsonValue] = dict(record.metadata)
    metadata.update(
        {
            "evidence_relation": "previous_chunk" if offset < 0 else "next_chunk",
            "neighbor_of_chunk_id": seed.chunk_id,
            "neighbor_distance": abs(offset),
        }
    )
    return SearchResult(
        rank=rank,
        chunk_id=record.chunk_id,
        relative_path=record.relative_path,
        locator=record.locator,
        parser_name=record.parser_name,
        unit_type=record.unit_type,
        score=1.0 / rank,
        channel_ranks={NEIGHBOR_CHANNEL: rank},
        text=record.text,
        metadata=metadata,
    )


def _heading_path(metadata: dict[str, JsonValue]) -> tuple[str, ...]:
    value = metadata.get("heading_path")
    if isinstance(value, list):
        return tuple(item for item in value if isinstance(item, str) and item.strip())
    heading = _metadata_string(metadata.get("heading"))
    return () if heading is None else (heading,)


def _metadata_string(value: JsonValue | None) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _metadata_int(value: JsonValue | None) -> int | None:
    return value if type(value) is int else None
