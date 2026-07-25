"""Dense Retrievalインデックスで使用するモデル。"""

from dataclasses import dataclass
from typing import Any

from signate_drive_rag.domain.extracted_document import JsonValue

DENSE_INDEX_SCHEMA_VERSION = 1
DENSE_INDEX_TYPE = "faiss.IndexFlatIP"
DENSE_SIMILARITY = "cosine"


class DenseIndexError(ValueError):
    """Dense Retrievalインデックスの入力や成果物が不正な場合の例外。"""


@dataclass(frozen=True, slots=True)
class DenseBuildProgress:
    """Dense Retrievalインデックス構築中の進捗。"""

    stage: str
    processed_items: int
    total_items: int
    batch_size: int | None = None


@dataclass(frozen=True, slots=True)
class DensePayload:
    """FAISSの行番号と検索用チャンクを対応付ける情報。"""

    row_id: int
    chunk_id: str
    relative_path: str
    locator: str | None
    unit_type: str
    parser_name: str
    suffix: str
    text: str
    metadata: dict[str, JsonValue]
    embedding_text_sha256: str
    token_count: int


@dataclass(frozen=True, slots=True)
class DenseBuildSummary:
    """Dense Retrievalインデックス構築結果の集計情報。"""

    chunk_count: int
    indexed_vectors: int
    embedding_dimension: int
    max_sequence_length: int
    embedding_profile: str
    requested_device: str
    resolved_device: str
    requested_dtype: str
    resolved_dtype: str
    initial_batch_size: int
    minimum_effective_batch_size: int
    oom_retry_count: int
    truncated_inputs: int
    too_long_inputs: int


@dataclass(frozen=True, slots=True)
class DenseValidationResult:
    """保存前後に確認したDense indexの検証結果。"""

    is_valid: bool
    checked_vectors: int
    dimension: int
    ntotal: int
    self_search_checked: int
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DenseIndexBuildResult:
    """構築済みDense Retrievalインデックス一式。"""

    manifest: dict[str, JsonValue]
    index: Any
    payloads: tuple[DensePayload, ...]
    summary: DenseBuildSummary
    validation: DenseValidationResult
    report_markdown: str
    build_state: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class LoadedDenseIndex:
    """保存済みDense Retrievalインデックスを読み込んだ結果。"""

    manifest: dict[str, JsonValue]
    index: Any
    payloads: tuple[DensePayload, ...]
    summary: dict[str, JsonValue]
    validation: dict[str, JsonValue]
