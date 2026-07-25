"""DenseRetrieverのテスト。"""

import numpy as np
import pytest

from signate_drive_rag.chunking.models import RetrievalChunk
from signate_drive_rag.dense_index import DenseIndexBuilder
from signate_drive_rag.dense_retrieval import DenseRetriever
from signate_drive_rag.embedding.models import EMBEDDING_DIMENSION, ResolvedEmbeddingDevice
from signate_drive_rag.retrieval import SearchInputError


class FakeEmbeddingModel:
    """検索順位を決定的にする埋め込みモデル。"""

    dimension = EMBEDDING_DIMENSION
    max_sequence_length = 8192

    def count_tokens(self, text: str) -> int:
        """空白分割ではなく文字数で簡易計測する。"""
        return len(text)

    def encode_documents(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        """文書を単位vectorへ変換する。"""
        return np.vstack([_vector(text) for text in texts])

    def encode_queries(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        """queryも同じ空間へ変換する。"""
        return np.vstack([_vector(text) for text in texts])


def _vector(text: str) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    vector[0 if "alpha" in text else 1] = 1.0
    return vector


def _chunk(chunk_id: str, text: str, relative_path: str) -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        relative_path=relative_path,
        parser_name="plain_text",
        unit_type="text",
        text=text,
        locator=None,
        source_unit_indices=(0,),
        chunk_index=0,
        metadata={"suffix": ".txt"},
    )


def _device() -> ResolvedEmbeddingDevice:
    return ResolvedEmbeddingDevice("cpu", "cpu", "float32", "float32", "float32")


def test_dense_retriever_returns_ranked_search_results_with_timing() -> None:
    """Dense score順のSearchResultと検索時間を返す。"""
    built_index = DenseIndexBuilder(FakeEmbeddingModel()).build(
        (
            _chunk("beta", "beta text", "資料/b.txt"),
            _chunk("alpha", "alpha text", "資料/a.txt"),
        ),
        source_sha256="sha",
        model_manifest={},
        embedding_profile="content_only",
        batch_size=2,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
    )
    loaded_index = type(
        "Loaded",
        (),
        {
            "manifest": built_index.manifest,
            "index": built_index.index,
            "payloads": built_index.payloads,
            "summary": {},
            "validation": {},
        },
    )()

    results = DenseRetriever(loaded_index, FakeEmbeddingModel()).search("alpha", top_k=2)

    assert results[0].chunk_id == "alpha"
    assert results[0].channel_ranks == {"dense": 1}
    assert results[0].score == pytest.approx(1.0)


def test_dense_retriever_rejects_empty_query() -> None:
    """空のqueryは既存検索器と同じ入力エラーにする。"""
    built_index = DenseIndexBuilder(FakeEmbeddingModel()).build(
        (),
        source_sha256="sha",
        model_manifest={},
        embedding_profile="content_only",
        batch_size=1,
        allow_truncation=False,
        strict=True,
        resolved_device=_device(),
    )
    loaded_index = type(
        "Loaded",
        (),
        {
            "manifest": built_index.manifest,
            "index": built_index.index,
            "payloads": built_index.payloads,
            "summary": {},
            "validation": {},
        },
    )()

    with pytest.raises(SearchInputError):
        DenseRetriever(loaded_index, FakeEmbeddingModel()).search(" ", top_k=1)
