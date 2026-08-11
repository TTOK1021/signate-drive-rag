"""Sentence TransformersによるCross-Encoderモデル。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from signate_drive_rag.embedding.device import (
    resolve_embedding_device_and_dtype,
    torch_dtype_name_to_dtype,
)
from signate_drive_rag.embedding.offline import temporary_huggingface_offline
from signate_drive_rag.reranking.models import RerankerModelOptions


class RerankingError(RuntimeError):
    """再ランキングモデルのロードまたは推論に失敗した場合の例外。"""


class PairScoringModel(Protocol):
    """質問と候補本文の組を関連度へ変換するモデル。"""

    @property
    def name(self) -> str:
        """再現情報へ保存するモデル名を返す。"""
        ...

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int,
    ) -> np.ndarray:
        """入力順に対応する関連度を返す。"""
        ...


class SentenceTransformerCrossEncoderModel:
    """ローカル保存した多言語Cross-Encoderを使用する。"""

    def __init__(self, options: RerankerModelOptions) -> None:
        """モデルを1回だけロードし、推論専用状態で保持する。"""
        if options.max_length <= 0:
            raise ValueError("rerankerのmax_lengthは1以上である必要があります。")
        model_path = options.model_dir / "model"
        if not model_path.is_dir():
            raise FileNotFoundError(f"再ランキングモデル本体が存在しません: {model_path}")
        self.resolved = resolve_embedding_device_and_dtype(
            device=options.requested_device,
            model_dtype=options.requested_dtype,
        )
        self._configure_determinism()
        self._model = self._load_model(
            model_path,
            resolved_device=self.resolved.resolved_device,
            resolved_dtype=self.resolved.model_dtype,
            max_length=options.max_length,
            local_files_only=options.local_files_only,
        )
        model = getattr(self._model, "model", None)
        if model is not None:
            model.eval()
        self._name = _manifest_model_name(options.model_dir)

    @property
    def name(self) -> str:
        """manifestへ記録されたHugging Faceモデル名を返す。"""
        return self._name

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int,
    ) -> np.ndarray:
        """質問と候補の各組をCross-Encoderで再採点する。"""
        if batch_size <= 0:
            raise ValueError("rerankerのbatch_sizeは1以上である必要があります。")
        if not pairs:
            return np.empty((0,), dtype=np.float32)
        predictions = self._model.predict(
            list(pairs),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        scores = np.asarray(cast(np.ndarray, predictions), dtype=np.float32)
        if scores.ndim == 2 and scores.shape[1] == 1:
            scores = scores[:, 0]
        if scores.ndim != 1 or len(scores) != len(pairs):
            raise RerankingError("Cross-Encoderの出力件数または次元が入力候補と一致しません。")
        if not np.isfinite(scores).all():
            raise RerankingError("Cross-Encoderの出力に非有限値が含まれています。")
        return scores

    def _load_model(
        self,
        model_path: Path,
        *,
        resolved_device: str,
        resolved_dtype: str,
        max_length: int,
        local_files_only: bool,
    ) -> Any:
        from sentence_transformers import CrossEncoder

        kwargs = {
            "device": resolved_device,
            "trust_remote_code": False,
            "local_files_only": local_files_only,
            "max_length": max_length,
            "model_kwargs": {"torch_dtype": torch_dtype_name_to_dtype(resolved_dtype)},
        }
        if local_files_only:
            with temporary_huggingface_offline():
                return CrossEncoder(str(model_path), **kwargs)
        return CrossEncoder(str(model_path), **kwargs)

    def _configure_determinism(self) -> None:
        import torch

        np.random.seed(42)
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True, warn_only=True)


def _manifest_model_name(model_dir: Path) -> str:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        return model_dir.name
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return model_dir.name
    model_name = manifest.get("model_name")
    return model_name if isinstance(model_name, str) and model_name else model_dir.name
