"""Cross-Encoder再ランキングで共有するモデル。"""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANKER_MODEL_REVISION = "main"
DEFAULT_RERANKER_MAX_LENGTH = 1024
DEFAULT_RERANKER_BATCH_SIZE = 4
DEFAULT_RERANK_CANDIDATE_MULTIPLIER = 3
RERANKER_CHANNEL = "cross_encoder"


@dataclass(frozen=True, slots=True)
class RerankerModelOptions:
    """ローカルCross-Encoderのロード設定。"""

    model_dir: Path
    requested_device: str = "cpu"
    requested_dtype: str = "auto"
    max_length: int = DEFAULT_RERANKER_MAX_LENGTH
    local_files_only: bool = True


@dataclass(frozen=True, slots=True)
class RerankTiming:
    """1回の再ランキング処理時間。"""

    candidate_count: int
    elapsed_seconds: float

    def to_record(self) -> dict[str, float]:
        """検索評価へ保存できる数値辞書を返す。"""
        return {
            "rerank_candidate_count": float(self.candidate_count),
            "rerank_total_seconds": self.elapsed_seconds,
        }
