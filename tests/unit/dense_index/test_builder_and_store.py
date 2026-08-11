"""Dense index構築と保存のテスト。"""

from pathlib import Path

import numpy as np
import pytest

from signate_drive_rag.chunking.models import RetrievalChunk
from signate_drive_rag.dense_index import DenseIndexBuilder, DenseIndexError
from signate_drive_rag.dense_index.store import load_dense_index, save_dense_index
from signate_drive_rag.embedding.models import EMBEDDING_DIMENSION, ResolvedEmbeddingDevice


class FakeEmbeddingModel:
    """実モデルを使わず決定的なvectorを返す。"""

    def __init__(self, *, max_sequence_length: int = 8192) -> None:
        self.dimension = EMBEDDING_DIMENSION
        self.max_sequence_length = max_sequence_length

    def count_tokens(self, text: str) -> int:
        """文字数をtoken数として扱う。"""
        return len(text)

    def encode_documents(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        """本文に応じて正規化済みvectorを作る。"""
        return np.vstack([_vector(text) for text in texts])

    def encode_queries(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        """検索テスト用に同じ写像を使う。"""
        return np.vstack([_vector(text) for text in texts])


class ScaledEmbeddingModel(FakeEmbeddingModel):
    """FAISS登録前の再正規化を確認するため、長さ2のvectorを返す。"""

    def encode_documents(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        """方向を維持した非正規化vectorを返す。"""
        return np.vstack([_vector(text) * 2 for text in texts])


def _vector(text: str) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    vector[0 if "alpha" in text else 1] = 1.0
    return vector


def _chunk(chunk_id: str, text: str, relative_path: str) -> RetrievalChunk:
    suffix = "." + relative_path.rsplit(".", maxsplit=1)[-1].lower()
    return RetrievalChunk(
        chunk_id=chunk_id,
        relative_path=relative_path,
        parser_name="plain_text",
        unit_type="text",
        text=text,
        locator="line:1",
        source_unit_indices=(0,),
        chunk_index=0,
        metadata={"suffix": suffix},
    )


def _device() -> ResolvedEmbeddingDevice:
    return ResolvedEmbeddingDevice(
        requested_device="cpu",
        resolved_device="cpu",
        requested_dtype="float32",
        model_dtype="float32",
        output_dtype="float32",
    )


def test_dense_index_builder_creates_flat_ip_index_and_payloads() -> None:
    """FAISS IndexFlatIPとrow_id順のpayloadを構築する。"""
    chunks = (
        _chunk("b", "beta text", "資料/b.txt"),
        _chunk("a", "alpha text", "資料/a.txt"),
    )

    result = DenseIndexBuilder(FakeEmbeddingModel()).build(
        chunks,
        source_sha256="sha",
        model_manifest={"model_name": "BAAI/bge-m3", "license": "MIT"},
        embedding_profile="contextual_v1",
        batch_size=2,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
    )

    assert result.index.ntotal == 2
    assert [payload.row_id for payload in result.payloads] == [0, 1]
    assert [payload.chunk_id for payload in result.payloads] == ["b", "a"]
    assert result.validation.is_valid is True
    assert result.manifest["similarity"] == "cosine"


def test_dense_index_builder_rejects_too_long_input_without_truncation() -> None:
    """最大token数を超える入力は明示的なエラーにする。"""
    with pytest.raises(DenseIndexError, match="embedding_input_too_long"):
        DenseIndexBuilder(FakeEmbeddingModel(max_sequence_length=5)).build(
            (_chunk("a", "alpha text", "資料/a.txt"),),
            source_sha256="sha",
            model_manifest={},
            embedding_profile="content_only",
            batch_size=1,
            allow_truncation=False,
            strict=True,
            resolved_device=_device(),
        )


def test_dense_index_builder_normalizes_vectors_before_indexing() -> None:
    """半精度推論相当のL2 norm誤差をFAISS登録前に再正規化する。"""
    result = DenseIndexBuilder(ScaledEmbeddingModel()).build(
        (_chunk("a", "alpha text", "資料/a.txt"),),
        source_sha256="sha",
        model_manifest={},
        embedding_profile="content_only",
        batch_size=1,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
    )

    indexed_vector = result.index.reconstruct(0)

    assert np.linalg.norm(indexed_vector) == pytest.approx(1.0, abs=1e-6)


def test_dense_index_builder_applies_shared_search_index_policy() -> None:
    """BM25と同じ規則でlockファイルをvector登録対象外にする。"""
    result = DenseIndexBuilder(FakeEmbeddingModel()).build(
        (
            _chunk("lock", "package data", "project/uv.lock"),
            _chunk("text", "alpha text", "project/readme.txt"),
        ),
        source_sha256="sha",
        model_manifest={},
        embedding_profile="content_only",
        batch_size=2,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
    )

    assert result.summary.chunk_count == 2
    assert result.summary.indexed_vectors == 1
    assert [payload.chunk_id for payload in result.payloads] == ["text"]
    assert result.manifest["index_policy"] == {
        "name": "search_index_v1",
        "input_chunk_count": 2,
        "indexed_chunk_count": 1,
        "excluded_suffixes": [".lock"],
        "excluded_by_reason": {"excluded_suffix": 1},
    }


def test_dense_index_builder_accepts_tied_self_search_result() -> None:
    """同一vectorが複数ある場合は別rowが同点1位でも正常と判定する。"""
    result = DenseIndexBuilder(FakeEmbeddingModel()).build(
        (
            _chunk("a", "alpha text", "資料/a.txt"),
            _chunk("b", "alpha text", "資料/b.txt"),
        ),
        source_sha256="sha",
        model_manifest={},
        embedding_profile="content_only",
        batch_size=2,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
    )

    assert result.validation.is_valid is True
    assert result.validation.issues == ()


def test_dense_index_builder_reports_progress_for_long_running_stages() -> None:
    """入力準備からFAISS検証までの進捗を呼び出し元へ通知する。"""
    progress_events = []

    DenseIndexBuilder(FakeEmbeddingModel()).build(
        (
            _chunk("a", "alpha text", "資料/a.txt"),
            _chunk("b", "beta text", "資料/b.txt"),
        ),
        source_sha256="sha",
        model_manifest={},
        embedding_profile="content_only",
        batch_size=1,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
        progress_callback=progress_events.append,
    )

    stages = {event.stage for event in progress_events}
    assert stages == {
        "building_inputs",
        "encoding",
        "validating_vectors",
        "building_faiss_index",
        "building_payloads",
        "validating_index",
    }
    encoding_events = [event for event in progress_events if event.stage == "encoding"]
    assert [event.processed_items for event in encoding_events] == [0, 1, 2]


def test_save_and_load_dense_index_preserves_records_and_removes_tmp_files(tmp_path: Path) -> None:
    """保存済みDense indexを読み戻せ、正常終了後にtmpが残らない。"""
    result = DenseIndexBuilder(FakeEmbeddingModel()).build(
        (_chunk("a", "alpha text", "資料/a.txt"),),
        source_sha256="sha",
        model_manifest={},
        embedding_profile="content_only",
        batch_size=1,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
    )
    output_dir = tmp_path / "dense"

    save_dense_index(result, output_dir, overwrite=False)
    loaded = load_dense_index(output_dir)

    assert loaded.index.ntotal == 1
    assert loaded.payloads[0].relative_path == "資料/a.txt"
    assert sorted(path.name for path in output_dir.glob("*.tmp")) == []
    for file_name in (
        "manifest.json",
        "index.faiss",
        "payloads.jsonl",
        "summary.json",
        "validation.json",
        "report.md",
        "build_state.json",
    ):
        assert (output_dir / file_name).exists()
