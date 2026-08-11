"""chunks.jsonl由来のチャンクからDense Retrievalインデックスを構築する。"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from signate_drive_rag.chunking.models import RetrievalChunk
from signate_drive_rag.dense_index.models import (
    DENSE_INDEX_SCHEMA_VERSION,
    DENSE_INDEX_TYPE,
    DENSE_SIMILARITY,
    DenseBuildProgress,
    DenseBuildSummary,
    DenseIndexBuildResult,
    DenseIndexError,
    DensePayload,
    DenseValidationResult,
)
from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.embedding.input_builder import build_embedding_inputs
from signate_drive_rag.embedding.model import DenseEmbeddingModel
from signate_drive_rag.embedding.models import (
    DEFAULT_EMBEDDING_MODEL_NAME,
    DEFAULT_EMBEDDING_MODEL_REVISION,
    EMBEDDING_DIMENSION,
    EMBEDDING_MAX_SEQUENCE_LENGTH,
    EmbeddingInput,
    ResolvedEmbeddingDevice,
)
from signate_drive_rag.retrieval.index_policy import select_search_index_chunks


class DenseIndexBuilder:
    """Dense embeddingとFAISS IndexFlatIPを使って検索インデックスを作る。"""

    def __init__(self, embedding_model: DenseEmbeddingModel) -> None:
        """実モデルとテスト用モデルを同じProtocolで受け取る。"""
        self._embedding_model = embedding_model

    def build(
        self,
        chunks: Sequence[RetrievalChunk],
        *,
        source_sha256: str,
        model_manifest: dict[str, Any],
        embedding_profile: str,
        batch_size: int,
        allow_truncation: bool,
        strict: bool,
        resolved_device: ResolvedEmbeddingDevice,
        progress_callback: Callable[[DenseBuildProgress], None] | None = None,
    ) -> DenseIndexBuildResult:
        """チャンクを埋め込み、検証済みのFAISS indexとpayloadを返す。"""
        if batch_size <= 0:
            raise ValueError("batch_sizeは1以上である必要があります。")

        selection = select_search_index_chunks(chunks)
        index_chunks = selection.chunks
        embedding_inputs = build_embedding_inputs(
            index_chunks,
            profile=embedding_profile,
            token_counter=self._embedding_model.count_tokens,
            progress_callback=lambda processed, total: _notify_progress(
                progress_callback,
                stage="building_inputs",
                processed_items=processed,
                total_items=total,
            ),
        )
        too_long_inputs = tuple(
            embedding_input
            for embedding_input in embedding_inputs
            if embedding_input.token_count > self._embedding_model.max_sequence_length
        )
        if too_long_inputs and not allow_truncation:
            first = too_long_inputs[0]
            raise DenseIndexError(
                "embedding_input_too_long: "
                f"{first.chunk_id} token_count={first.token_count} "
                f"max={self._embedding_model.max_sequence_length}"
            )

        vectors, minimum_batch_size, oom_retry_count = _encode_with_backoff(
            self._embedding_model,
            embedding_inputs,
            initial_batch_size=batch_size,
            device=resolved_device.resolved_device,
            progress_callback=progress_callback,
        )
        vectors = _normalize_vectors(vectors)
        _notify_progress(
            progress_callback,
            stage="validating_vectors",
            processed_items=0,
            total_items=len(vectors),
        )
        _validate_vectors(
            vectors,
            expected_dimension=self._embedding_model.dimension,
            strict=strict,
        )
        _notify_progress(
            progress_callback,
            stage="validating_vectors",
            processed_items=len(vectors),
            total_items=len(vectors),
        )

        _notify_progress(
            progress_callback,
            stage="building_faiss_index",
            processed_items=0,
            total_items=len(vectors),
        )
        index = _build_faiss_index(vectors, dimension=self._embedding_model.dimension)
        _notify_progress(
            progress_callback,
            stage="building_faiss_index",
            processed_items=len(vectors),
            total_items=len(vectors),
        )
        _notify_progress(
            progress_callback,
            stage="building_payloads",
            processed_items=0,
            total_items=len(index_chunks),
        )
        payloads = tuple(
            _payload_from_chunk(row_id=row_id, chunk=chunk, embedding_input=embedding_input)
            for row_id, (chunk, embedding_input) in enumerate(
                zip(index_chunks, embedding_inputs, strict=True)
            )
        )
        _notify_progress(
            progress_callback,
            stage="building_payloads",
            processed_items=len(payloads),
            total_items=len(index_chunks),
        )
        _notify_progress(
            progress_callback,
            stage="validating_index",
            processed_items=0,
            total_items=len(payloads),
        )
        validation = _validate_index_and_payloads(index=index, payloads=payloads, vectors=vectors)
        _notify_progress(
            progress_callback,
            stage="validating_index",
            processed_items=len(payloads),
            total_items=len(payloads),
        )
        if strict and not validation.is_valid:
            raise DenseIndexError("; ".join(validation.issues))

        summary = DenseBuildSummary(
            chunk_count=len(chunks),
            indexed_vectors=len(payloads),
            embedding_dimension=self._embedding_model.dimension,
            max_sequence_length=self._embedding_model.max_sequence_length,
            embedding_profile=embedding_profile,
            requested_device=resolved_device.requested_device,
            resolved_device=resolved_device.resolved_device,
            requested_dtype=resolved_device.requested_dtype,
            resolved_dtype=resolved_device.model_dtype,
            initial_batch_size=batch_size,
            minimum_effective_batch_size=minimum_batch_size,
            oom_retry_count=oom_retry_count,
            truncated_inputs=len(too_long_inputs) if allow_truncation else 0,
            too_long_inputs=len(too_long_inputs),
        )
        manifest = _build_manifest(
            model_manifest=model_manifest,
            source_sha256=source_sha256,
            summary=summary,
            index_policy=selection.to_manifest_record(),
        )
        build_state: dict[str, JsonValue] = {
            "schema_version": DENSE_INDEX_SCHEMA_VERSION,
            "source_sha256": source_sha256,
            "embedding_profile": embedding_profile,
            "completed": True,
            "processed_chunks": len(payloads),
            "index_policy": selection.to_manifest_record(),
            "truncated_chunk_ids": cast(
                JsonValue,
                [embedding_input.chunk_id for embedding_input in too_long_inputs[:100]],
            ),
        }
        return DenseIndexBuildResult(
            manifest=manifest,
            index=index,
            payloads=payloads,
            summary=summary,
            validation=validation,
            report_markdown=_build_report(summary, validation),
            build_state=build_state,
        )


def _encode_with_backoff(
    embedding_model: DenseEmbeddingModel,
    embedding_inputs: tuple[EmbeddingInput, ...],
    *,
    initial_batch_size: int,
    device: str,
    progress_callback: Callable[[DenseBuildProgress], None] | None,
) -> tuple[np.ndarray, int, int]:
    """CUDA OOMだけはbatch sizeを下げて同一batchを再試行する。"""
    if not embedding_inputs:
        return (
            np.empty((0, embedding_model.dimension), dtype=np.float32),
            initial_batch_size,
            0,
        )

    vectors: list[np.ndarray] = []
    index = 0
    batch_size = initial_batch_size
    minimum_batch_size = initial_batch_size
    oom_retry_count = 0
    texts = [embedding_input.text for embedding_input in embedding_inputs]
    _notify_progress(
        progress_callback,
        stage="encoding",
        processed_items=0,
        total_items=len(texts),
        batch_size=batch_size,
    )
    while index < len(texts):
        current_batch = texts[index : index + batch_size]
        try:
            batch_vectors = embedding_model.encode_documents(
                current_batch,
                batch_size=batch_size,
            )
        except RuntimeError as error:
            if not _is_cuda_oom(error) or device != "cuda" or batch_size == 1:
                raise
            oom_retry_count += 1
            batch_size = max(1, batch_size // 2)
            minimum_batch_size = min(minimum_batch_size, batch_size)
            _empty_cuda_cache()
            continue
        vectors.append(np.asarray(batch_vectors, dtype=np.float32))
        index += len(current_batch)
        _notify_progress(
            progress_callback,
            stage="encoding",
            processed_items=index,
            total_items=len(texts),
            batch_size=batch_size,
        )
    return np.vstack(vectors), minimum_batch_size, oom_retry_count


def _notify_progress(
    progress_callback: Callable[[DenseBuildProgress], None] | None,
    *,
    stage: str,
    processed_items: int,
    total_items: int,
    batch_size: int | None = None,
) -> None:
    if progress_callback is None:
        return
    progress_callback(
        DenseBuildProgress(
            stage=stage,
            processed_items=processed_items,
            total_items=total_items,
            batch_size=batch_size,
        )
    )


def _is_cuda_oom(error: RuntimeError) -> bool:
    """OOM以外のRuntimeErrorを隠さないため、メッセージを限定して判定する。"""
    message = str(error).lower()
    return "cuda" in message and "out of memory" in message


def _empty_cuda_cache() -> None:
    """再試行の前にPyTorch側の予約メモリを解放する。"""
    import torch

    torch.cuda.empty_cache()


def _validate_vectors(
    vectors: np.ndarray,
    *,
    expected_dimension: int,
    strict: bool,
) -> None:
    """不正なvectorを保存前に止め、検索時の不可解な結果を避ける。"""
    if vectors.ndim != 2 or vectors.shape[1] != expected_dimension:
        raise DenseIndexError(
            f"embedding_dimension_mismatch: expected={expected_dimension} actual={vectors.shape}"
        )
    if vectors.size == 0:
        return
    if not np.isfinite(vectors).all():
        raise DenseIndexError("invalid_embedding_vector: NaNまたはInfが含まれています。")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise DenseIndexError("invalid_embedding_vector: zero vectorが含まれています。")
    if strict and not np.allclose(norms, 1.0, atol=1e-4):
        raise DenseIndexError("invalid_embedding_vector: L2 normが1から外れています。")


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """半精度推論の丸め誤差を残さず、内積をcosine similarityとして扱えるようにする。"""
    normalized = np.asarray(vectors, dtype=np.float32).copy()
    if normalized.size == 0:
        return normalized
    norms = np.linalg.norm(normalized, axis=1, keepdims=True)
    valid_rows = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0)
    normalized[valid_rows] /= norms[valid_rows]
    return normalized


def _build_faiss_index(vectors: np.ndarray, *, dimension: int) -> Any:
    """正規化済みvectorなので内積がcosine similarityになる。"""
    import faiss

    index = faiss.IndexFlatIP(dimension)
    if len(vectors) > 0:
        index.add(vectors)
    return index


def _payload_from_chunk(
    *,
    row_id: int,
    chunk: RetrievalChunk,
    embedding_input: EmbeddingInput,
) -> DensePayload:
    suffix = ""
    metadata_suffix = chunk.metadata.get("suffix")
    if isinstance(metadata_suffix, str):
        suffix = metadata_suffix.lower()
    elif "." in chunk.relative_path:
        suffix = "." + chunk.relative_path.rsplit(".", 1)[1].lower()
    return DensePayload(
        row_id=row_id,
        chunk_id=chunk.chunk_id,
        relative_path=chunk.relative_path,
        locator=chunk.locator,
        unit_type=chunk.unit_type,
        parser_name=chunk.parser_name,
        suffix=suffix,
        text=chunk.text,
        metadata=chunk.metadata,
        embedding_text_sha256=embedding_input.text_sha256,
        token_count=embedding_input.token_count,
    )


def _validate_index_and_payloads(
    *,
    index: Any,
    payloads: tuple[DensePayload, ...],
    vectors: np.ndarray,
) -> DenseValidationResult:
    issues: list[str] = []
    ntotal = int(index.ntotal)
    if ntotal != len(payloads):
        issues.append("index.ntotalとpayload件数が一致しません。")
    if [payload.row_id for payload in payloads] != list(range(len(payloads))):
        issues.append("row_idが0から連続していません。")
    chunk_ids = [payload.chunk_id for payload in payloads]
    if len(set(chunk_ids)) != len(chunk_ids):
        issues.append("chunk_idが重複しています。")
    if any(_looks_absolute(payload.relative_path) for payload in payloads):
        issues.append("payloadに絶対パスが含まれています。")

    self_search_checked = 0
    if len(payloads) > 0:
        sample_indices = _sample_indices(len(payloads), limit=20)
        sample_vectors = vectors[sample_indices]
        searched_scores, searched_indices = index.search(sample_vectors, 1)
        for expected_row_id, found_row_id, top_score in zip(
            sample_indices,
            searched_indices[:, 0],
            searched_scores[:, 0],
            strict=True,
        ):
            self_search_checked += 1
            self_score = float(np.dot(vectors[expected_row_id], vectors[expected_row_id]))
            is_same_score = np.isclose(float(top_score), self_score, rtol=1e-5, atol=1e-6)
            if int(found_row_id) != int(expected_row_id) and not is_same_score:
                issues.append(
                    "self-searchで自己スコアを上回る別rowが返されました: "
                    f"expected={expected_row_id} found={found_row_id} "
                    f"self_score={self_score:.8f} top_score={float(top_score):.8f}"
                )
                break
    return DenseValidationResult(
        is_valid=not issues,
        checked_vectors=len(payloads),
        dimension=int(index.d),
        ntotal=ntotal,
        self_search_checked=self_search_checked,
        issues=tuple(issues),
    )


def _sample_indices(count: int, *, limit: int) -> np.ndarray:
    """巨大indexでも検証コストが一定になるよう代表点だけを見る。"""
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.linspace(0, count - 1, num=limit, dtype=np.int64)


def _looks_absolute(path_text: str) -> bool:
    """WindowsとPOSIXの絶対パスをJSON payloadへ混入させない。"""
    return path_text.startswith("/") or (
        len(path_text) >= 3 and path_text[1] == ":" and path_text[2] in ("\\", "/")
    )


def _build_manifest(
    *,
    model_manifest: dict[str, Any],
    source_sha256: str,
    summary: DenseBuildSummary,
    index_policy: dict[str, JsonValue],
) -> dict[str, JsonValue]:
    return {
        "schema_version": DENSE_INDEX_SCHEMA_VERSION,
        "index_type": DENSE_INDEX_TYPE,
        "similarity": DENSE_SIMILARITY,
        "source": {"chunks_sha256": source_sha256, "chunk_count": summary.chunk_count},
        "model": {
            "model_name": str(model_manifest.get("model_name", DEFAULT_EMBEDDING_MODEL_NAME)),
            "requested_revision": str(
                model_manifest.get("requested_revision", DEFAULT_EMBEDDING_MODEL_REVISION)
            ),
            "resolved_revision": str(
                model_manifest.get("resolved_revision", DEFAULT_EMBEDDING_MODEL_REVISION)
            ),
            "license": str(model_manifest.get("license", "MIT")),
            "trust_remote_code": False,
        },
        "embedding": {
            "dimension": EMBEDDING_DIMENSION,
            "max_sequence_length": EMBEDDING_MAX_SEQUENCE_LENGTH,
            "profile": summary.embedding_profile,
            "normalized": True,
        },
        "index": {"record_count": summary.indexed_vectors},
        "index_policy": index_policy,
        "dependencies": _dependency_versions(),
    }


def _dependency_versions() -> dict[str, JsonValue]:
    versions: dict[str, JsonValue] = {}
    for package_name in ("sentence-transformers", "faiss-cpu", "numpy", "torch"):
        try:
            versions[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return dict(sorted(versions.items()))


def _build_report(summary: DenseBuildSummary, validation: DenseValidationResult) -> str:
    lines = [
        "# Dense Retrieval Index Report",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| chunks | {summary.chunk_count} |",
        f"| vectors | {summary.indexed_vectors} |",
        f"| dimension | {summary.embedding_dimension} |",
        f"| max_sequence_length | {summary.max_sequence_length} |",
        f"| oom_retries | {summary.oom_retry_count} |",
        f"| truncated_inputs | {summary.truncated_inputs} |",
        f"| validation_ok | {validation.is_valid} |",
        "",
    ]
    if validation.issues:
        lines.append("## Issues")
        lines.extend(f"- {issue}" for issue in validation.issues)
        lines.append("")
    return "\n".join(lines)
