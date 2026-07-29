"""複数層のRAGテストで共有する外部通信なしのfixture。"""

from dataclasses import dataclass
from typing import Any

import pytest

from signate_drive_rag.citation import CitationValidator
from signate_drive_rag.generation import (
    ChatMessage,
    GenerationConfig,
    GenerationHealth,
    GenerationResult,
    GenerationTimeoutError,
    TokenUsage,
)
from signate_drive_rag.rag import RagAnswerService, RagContextBuilder, RagPromptBuilder
from signate_drive_rag.retrieval import SearchResult


class _TokenCounter:
    def count_tokens(self, text: str) -> int:
        return len(text)


class _Retriever:
    def __init__(self, results: tuple[SearchResult, ...]) -> None:
        self.results = results

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        return self.results[:top_k]


class _GenerationClient:
    def __init__(self, *, should_fail: bool, fail_first: bool) -> None:
        self.should_fail = should_fail
        self.fail_first = fail_first
        self.generate_calls = 0

    def health_check(self) -> GenerationHealth:
        return GenerationHealth(
            is_healthy=True,
            model_found=True,
            available_models=("qwen3-8b-awq",),
            detail="ok",
        )

    def generate(
        self,
        messages: tuple[ChatMessage, ...],
        *,
        generation_config: GenerationConfig,
    ) -> GenerationResult:
        self.generate_calls += 1
        if self.should_fail or (self.fail_first and self.generate_calls == 1):
            raise GenerationTimeoutError("timeout")
        is_verification = "回答検証者" in messages[0].content
        return GenerationResult(
            content=(
                '{"verdict":"accept","answer":"契約金額は100万円です [S1]",'
                '"reason":"質問と根拠が一致"}'
                if is_verification
                else "契約金額は100万円です [S1]"
            ),
            model="qwen3-8b-awq",
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
            elapsed_seconds=0.25,
            request_id=f"request-{self.generate_calls}",
        )


@dataclass
class RagRuntimeFixture:
    """テストからサービスと呼び出し回数を確認する組。"""

    service: RagAnswerService
    client: _GenerationClient


def _search_result() -> SearchResult:
    return SearchResult(
        rank=1,
        chunk_id="chunk-1",
        relative_path="資料/契約.md",
        locator="line:1-2",
        parser_name="markdown",
        unit_type="markdown_section",
        score=0.9,
        channel_ranks={},
        text="契約金額は100万円です。",
        metadata={"heading": "契約"},
    )


@pytest.fixture
def rag_runtime_factory() -> Any:
    """指定した失敗条件でRAG実行環境を作るfactoryを返す。"""

    def factory(
        *,
        retriever_name: str = "bm25",
        should_fail: bool = False,
        fail_first: bool = False,
    ) -> RagRuntimeFixture:
        client = _GenerationClient(should_fail=should_fail, fail_first=fail_first)
        service = RagAnswerService(
            retriever=_Retriever((_search_result(),)),
            retriever_name=retriever_name,
            context_builder=RagContextBuilder(_TokenCounter()),
            prompt_builder=RagPromptBuilder(),
            generation_client=client,
            citation_validator=CitationValidator(),
            generation_model="qwen3-8b-awq",
        )
        return RagRuntimeFixture(service=service, client=client)

    return factory
