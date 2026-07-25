"""保存済みDense indexを用いた検索処理。"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from signate_drive_rag.dense_index.models import LoadedDenseIndex
from signate_drive_rag.embedding.model import DenseEmbeddingModel
from signate_drive_rag.retrieval import SearchInputError
from signate_drive_rag.retrieval.models import SearchResult


@dataclass(frozen=True, slots=True)
class DenseSearchTiming:
    """Dense検索1回分の処理時間。"""

    query_encoding_seconds: float
    faiss_search_seconds: float
    payload_resolution_seconds: float
    total_seconds: float

    def to_record(self) -> dict[str, float]:
        """JSON保存しやすい辞書へ変換する。"""
        return asdict(self)


class DenseRetriever:
    """BGE-M3のDense vectorとFAISS IndexFlatIPで検索する。"""

    def __init__(
        self,
        index: LoadedDenseIndex,
        embedding_model: DenseEmbeddingModel,
        *,
        batch_size: int = 1,
    ) -> None:
        """検索時はquery encodeだけを行い、payloadはrow_idで参照する。"""
        if batch_size <= 0:
            raise ValueError("batch_sizeは1以上である必要があります。")
        self._index = index
        self._embedding_model = embedding_model
        self._batch_size = batch_size
        self.last_timing: DenseSearchTiming | None = None

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """query用encode_queryで検索し、Dense score付きSearchResultを返す。"""
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        if query.strip() == "":
            raise SearchInputError("queryは空にできません。")

        started_at = time.perf_counter()
        if not self._index.payloads:
            self.last_timing = DenseSearchTiming(
                query_encoding_seconds=0.0,
                faiss_search_seconds=0.0,
                payload_resolution_seconds=0.0,
                total_seconds=time.perf_counter() - started_at,
            )
            return ()

        encode_started_at = time.perf_counter()
        query_vectors = self._embedding_model.encode_queries([query], batch_size=self._batch_size)
        query_vectors = np.asarray(query_vectors, dtype=np.float32)
        query_encoding_seconds = time.perf_counter() - encode_started_at

        search_started_at = time.perf_counter()
        requested_count = min(top_k, len(self._index.payloads))
        scores, row_ids = self._index.index.search(query_vectors, requested_count)
        faiss_search_seconds = time.perf_counter() - search_started_at

        payload_started_at = time.perf_counter()
        search_results: list[SearchResult] = []
        for rank, (score, row_id) in enumerate(zip(scores[0], row_ids[0], strict=True), start=1):
            if row_id < 0:
                continue
            payload = self._index.payloads[int(row_id)]
            search_results.append(
                SearchResult(
                    rank=rank,
                    chunk_id=payload.chunk_id,
                    relative_path=payload.relative_path,
                    locator=payload.locator,
                    parser_name=payload.parser_name,
                    unit_type=payload.unit_type,
                    score=float(score),
                    channel_ranks={"dense": rank},
                    text=payload.text,
                    metadata=payload.metadata,
                )
            )
        payload_resolution_seconds = time.perf_counter() - payload_started_at
        self.last_timing = DenseSearchTiming(
            query_encoding_seconds=query_encoding_seconds,
            faiss_search_seconds=faiss_search_seconds,
            payload_resolution_seconds=payload_resolution_seconds,
            total_seconds=time.perf_counter() - started_at,
        )
        return tuple(search_results)
