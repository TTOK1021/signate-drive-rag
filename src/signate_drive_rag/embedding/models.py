"""Dense埋め込みで共有するモデル。"""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_EMBEDDING_MODEL_REVISION = "57aacf8560157b7c1d4f771ce1a199877aeeec74"
DEFAULT_EMBEDDING_PROFILE = "contextual_v1"
DEFAULT_EMBEDDING_SEED = 42
EMBEDDING_DIMENSION = 1024
EMBEDDING_MAX_SEQUENCE_LENGTH = 8192


@dataclass(frozen=True, slots=True)
class EmbeddingInput:
    """1件のChunkから生成した埋め込み入力。"""

    row_id: int
    chunk_id: str
    text: str
    text_sha256: str
    token_count: int
    relative_path: str
    locator: str | None
    unit_type: str
    parser_name: str
    suffix: str


@dataclass(frozen=True, slots=True)
class ResolvedEmbeddingDevice:
    """埋め込み実行時に解決したデバイスとdtype。"""

    requested_device: str
    resolved_device: str
    requested_dtype: str
    model_dtype: str
    output_dtype: str


@dataclass(frozen=True, slots=True)
class EmbeddingModelOptions:
    """SentenceTransformer埋め込みモデルのロード設定。"""

    model_dir: Path
    requested_device: str = "auto"
    requested_dtype: str = "auto"
    local_files_only: bool = True
