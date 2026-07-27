"""回答生成クライアントの共通インターフェース。"""

from typing import Protocol

from signate_drive_rag.generation.models import (
    ChatMessage,
    GenerationConfig,
    GenerationHealth,
    GenerationResult,
)


class GenerationClient(Protocol):
    """検索コンテキストから回答を生成するLLMクライアント。"""

    def health_check(self) -> GenerationHealth:
        """LLMサーバーと指定モデルの状態を返す。"""
        ...

    def generate(
        self,
        messages: tuple[ChatMessage, ...],
        *,
        generation_config: GenerationConfig,
    ) -> GenerationResult:
        """Chat Completions APIで回答を生成する。"""
        ...
