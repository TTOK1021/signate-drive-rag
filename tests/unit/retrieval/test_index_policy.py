"""検索インデックス共通選別規則のテスト。"""

from signate_drive_rag.chunking.models import RetrievalChunk
from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.index_policy import (
    DEDUPLICATED_CHUNKS_METADATA_KEY,
    select_search_index_chunks,
)


def chunk(
    chunk_id: str,
    text: str,
    *,
    relative_path: str = "資料/report.txt",
    unit_type: str = "text",
    locator: str | None = "item:1",
    source_unit_indices: tuple[int, ...] = (0,),
    chunk_index: int = 0,
    metadata: dict[str, JsonValue] | None = None,
) -> RetrievalChunk:
    """選別規則のテスト用チャンクを作成する。"""
    return RetrievalChunk(
        chunk_id=chunk_id,
        relative_path=relative_path,
        parser_name="test_parser",
        unit_type=unit_type,
        text=text,
        locator=locator,
        source_unit_indices=source_unit_indices,
        chunk_index=chunk_index,
        metadata={} if metadata is None else metadata,
    )


def test_select_search_index_chunks_excludes_lock_files_only_from_index() -> None:
    """lockファイルを索引対象外にし、通常文書は維持する。"""
    source_chunks = (
        chunk("lock", "package data", relative_path="project/UV.LOCK"),
        chunk("text", "本文", relative_path="project/readme.txt"),
    )

    selection = select_search_index_chunks(source_chunks)

    assert [item.chunk_id for item in selection.chunks] == ["text"]
    assert selection.input_chunk_count == 2
    assert selection.excluded_by_reason == {"excluded_suffix": 1}


def test_select_search_index_chunks_excludes_standalone_page_and_slide_markers() -> None:
    """現在位置と同じ単独番号だけを除外し、データ値の数値は残す。"""
    source_chunks = (
        chunk(
            "slide",
            "14",
            unit_type="pptx_slide_text",
            metadata={"slide_number": 14},
        ),
        chunk(
            "page",
            "Page 3",
            unit_type="pdf_page_text",
            metadata={"page_number": 3},
        ),
        chunk(
            "value",
            "14",
            unit_type="json_value",
            metadata={"page_number": 14},
        ),
        chunk(
            "year",
            "2024",
            unit_type="pptx_slide_text",
            metadata={"slide_number": 14},
        ),
    )

    selection = select_search_index_chunks(source_chunks)

    assert [item.chunk_id for item in selection.chunks] == ["value", "year"]
    assert selection.excluded_by_reason == {"standalone_locator_marker": 2}


def test_select_search_index_chunks_deduplicates_contained_chunks_with_provenance() -> None:
    """同一抽出単位で情報が包含されるチャンクを統合し、元位置を保持する。"""
    source_chunks = (
        chunk(
            "near",
            "契約内容",
            chunk_index=1,
            metadata={
                "source_locator": "item:1",
                "start_character": 0,
                "end_character": 4,
            },
        ),
        chunk(
            "canonical",
            "契約内容です",
            chunk_index=0,
            metadata={
                "source_locator": "item:1",
                "start_character": 0,
                "end_character": 6,
            },
        ),
        chunk(
            "exact",
            "契約内容です",
            chunk_index=2,
            metadata={
                "source_locator": "item:1",
                "start_character": 0,
                "end_character": 6,
            },
        ),
    )

    selection = select_search_index_chunks(source_chunks)

    assert [item.chunk_id for item in selection.chunks] == ["canonical"]
    assert selection.excluded_by_reason == {"duplicate_within_source": 2}
    provenance = selection.chunks[0].metadata[DEDUPLICATED_CHUNKS_METADATA_KEY]
    assert isinstance(provenance, list)
    assert {item["chunk_id"] for item in provenance if isinstance(item, dict)} == {
        "near",
        "exact",
    }


def test_select_search_index_chunks_preserves_same_text_at_different_sources() -> None:
    """同じ本文でも原本または抽出位置が異なるチャンクは統合しない。"""
    source_chunks = (
        chunk(
            "first",
            "同じ本文",
            metadata={"source_locator": "item:1"},
        ),
        chunk(
            "other-locator",
            "同じ本文",
            locator="item:2",
            source_unit_indices=(1,),
            metadata={"source_locator": "item:2"},
        ),
        chunk(
            "other-file",
            "同じ本文",
            relative_path="別資料/report.txt",
            metadata={"source_locator": "item:1"},
        ),
    )

    selection = select_search_index_chunks(source_chunks)

    assert [item.chunk_id for item in selection.chunks] == [
        "first",
        "other-locator",
        "other-file",
    ]
    assert selection.excluded_by_reason == {}


def test_search_index_selection_manifest_is_deterministic() -> None:
    """索引選別の設定と件数を決定的なmanifest形式で返す。"""
    selection = select_search_index_chunks(
        (
            chunk("lock", "package", relative_path="uv.lock"),
            chunk("text", "本文"),
        )
    )

    assert selection.to_manifest_record() == {
        "name": "search_index_v1",
        "input_chunk_count": 2,
        "indexed_chunk_count": 1,
        "excluded_suffixes": [".lock"],
        "excluded_by_reason": {"excluded_suffix": 1},
    }
