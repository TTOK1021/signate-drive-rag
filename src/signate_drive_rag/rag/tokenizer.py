"""ローカルLLM tokenizerだけを読み込むtoken計数器。"""

from pathlib import Path
from typing import Any, Protocol

from signate_drive_rag.embedding.offline import temporary_huggingface_offline


class TokenCounter(Protocol):
    """文字列のtoken数を数える。"""

    def count_tokens(self, text: str) -> int:
        """LLM tokenizerによるtoken数を返す。"""
        ...


class LocalLlmTokenCounter:
    """モデル重みをロードせずローカルtokenizerだけを利用する。"""

    def __init__(self, model_dir: Path) -> None:
        """外部アクセスを禁止してtokenizerを読み込む。"""
        if not model_dir.is_dir():
            raise FileNotFoundError(f"LLM tokenizerディレクトリが存在しません: {model_dir}")
        from transformers import AutoTokenizer

        with temporary_huggingface_offline():
            self._tokenizer: Any = AutoTokenizer.from_pretrained(
                str(model_dir),
                local_files_only=True,
                trust_remote_code=False,
            )

    def count_tokens(self, text: str) -> int:
        """special tokenを付けずコンテキスト本文のtoken数を数える。"""
        token_ids = self._tokenizer.encode(text, add_special_tokens=False)
        return len(token_ids)
