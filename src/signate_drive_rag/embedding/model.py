"""SentenceTransformerによるDense埋め込みモデル。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from signate_drive_rag.embedding.device import (
    resolve_embedding_device_and_dtype,
    torch_dtype_name_to_dtype,
)
from signate_drive_rag.embedding.models import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MAX_SEQUENCE_LENGTH,
    EmbeddingModelOptions,
    ResolvedEmbeddingDevice,
)
from signate_drive_rag.embedding.offline import temporary_huggingface_offline


class DenseEmbeddingModel(Protocol):
    """文書と質問をDenseベクトルへ変換する。"""

    @property
    def dimension(self) -> int:
        """埋め込みベクトル次元を返す。"""
        ...

    @property
    def max_sequence_length(self) -> int:
        """最大系列長を返す。"""
        ...

    def count_tokens(self, text: str) -> int:
        """モデルtokenizerでtoken数を数える。"""
        ...

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> np.ndarray:
        """文書用メソッドで埋め込む。"""
        ...

    def encode_queries(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> np.ndarray:
        """質問用メソッドで埋め込む。"""
        ...


class SentenceTransformerDenseEmbeddingModel:
    """BAAI/bge-m3をSentenceTransformer経由で使用する。"""

    def __init__(self, options: EmbeddingModelOptions) -> None:
        """1実行につきモデルを1回だけロードする。"""
        self.resolved = resolve_embedding_device_and_dtype(
            device=options.requested_device,
            model_dtype=options.requested_dtype,
        )
        model_path = options.model_dir / "model"
        if not model_path.is_dir():
            raise FileNotFoundError(f"埋め込みモデル本体が存在しません: {model_path}")
        self._configure_determinism()
        self._model = self._load_model(
            model_path,
            resolved=self.resolved,
            local_files_only=options.local_files_only,
        )
        self._model.eval()
        self._model.max_seq_length = EMBEDDING_MAX_SEQUENCE_LENGTH
        self._tokenizer = self._model.tokenizer

    @property
    def dimension(self) -> int:
        """BGE-M3 Dense embeddingの次元を返す。"""
        return EMBEDDING_DIMENSION

    @property
    def max_sequence_length(self) -> int:
        """BGE-M3の最大系列長を返す。"""
        return EMBEDDING_MAX_SEQUENCE_LENGTH

    def count_tokens(self, text: str) -> int:
        """special tokenを含めたtoken数を数える。"""
        token_ids = self._tokenizer.encode(text, add_special_tokens=True)
        return len(token_ids)

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> np.ndarray:
        """文書用のencode_documentでDenseベクトルへ変換する。"""
        return self._encode("encode_document", texts, batch_size=batch_size)

    def encode_queries(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> np.ndarray:
        """質問用のencode_queryでDenseベクトルへ変換する。"""
        return self._encode("encode_query", texts, batch_size=batch_size)

    def _load_model(
        self,
        model_path: Path,
        *,
        resolved: ResolvedEmbeddingDevice,
        local_files_only: bool,
    ) -> Any:
        from sentence_transformers import SentenceTransformer

        kwargs = {
            "device": resolved.resolved_device,
            "trust_remote_code": False,
            "local_files_only": local_files_only,
            "model_kwargs": {"torch_dtype": torch_dtype_name_to_dtype(resolved.model_dtype)},
        }
        if local_files_only:
            with temporary_huggingface_offline():
                return SentenceTransformer(str(model_path), **kwargs)
        return SentenceTransformer(str(model_path), **kwargs)

    def _encode(self, method_name: str, texts: Sequence[str], *, batch_size: int) -> np.ndarray:
        import torch

        encode_method = getattr(self._model, method_name)
        with torch.inference_mode():
            vectors = encode_method(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(cast(np.ndarray, vectors), dtype=np.float32)

    def _configure_determinism(self) -> None:
        import torch

        np.random.seed(42)
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True, warn_only=True)
