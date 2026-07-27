"""単発RAG回答サービスのテスト。"""

import json
from pathlib import Path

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
from signate_drive_rag.rag import (
    RagAnswerService,
    RagContextBuilder,
    RagContextConfig,
    RagPromptBuilder,
    save_rag_answer,
)
from signate_drive_rag.retrieval import SearchResult


class CharacterTokenCounter:
    """外部tokenizerを使わないテスト用token計数器。"""

    def count_tokens(self, text: str) -> int:
        """文字数をtoken数として返す。"""
        return len(text)


class FakeRetriever:
    """固定した検索結果を返すRetriever。"""

    def __init__(self, results: tuple[SearchResult, ...]) -> None:
        self.results = results
        self.queries: list[str] = []

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """受け取った質問を記録して固定結果を返す。"""
        self.queries.append(query)
        return self.results[:top_k]


class FakeGenerationClient:
    """成功またはtimeoutを再現する生成クライアント。"""

    def __init__(
        self,
        *,
        should_fail: bool = False,
        finish_reason: str = "stop",
    ) -> None:
        self.should_fail = should_fail
        self.finish_reason = finish_reason
        self.generate_calls = 0
        self.messages: tuple[ChatMessage, ...] = ()

    def health_check(self) -> GenerationHealth:
        """利用可能な固定モデルを返す。"""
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
        """設定に応じて引用付き回答またはtimeoutを返す。"""
        self.generate_calls += 1
        self.messages = messages
        if self.should_fail:
            raise GenerationTimeoutError("timeout")
        return GenerationResult(
            content="契約金額は100万円です [S1]",
            model="qwen3-8b-awq",
            finish_reason=self.finish_reason,
            usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
            elapsed_seconds=0.25,
            request_id="request-1",
        )


def make_search_result() -> SearchResult:
    """日本語パスを持つ検索結果を作る。"""
    return SearchResult(
        rank=1,
        chunk_id="chunk-1",
        relative_path="資料/契約.md",
        locator="line:1-2",
        parser_name="markdown",
        unit_type="markdown_section",
        score=0.9,
        channel_ranks={"content_word": 1},
        text="契約金額は100万円です。",
        metadata={"heading": "契約"},
    )


def make_service(
    retriever: FakeRetriever,
    client: FakeGenerationClient,
    *,
    retriever_name: str = "bm25",
) -> RagAnswerService:
    """テスト用依存関係を組み立てる。"""
    return RagAnswerService(
        retriever=retriever,
        retriever_name=retriever_name,
        context_builder=RagContextBuilder(CharacterTokenCounter()),
        prompt_builder=RagPromptBuilder(),
        generation_client=client,
        citation_validator=CitationValidator(),
        generation_model="qwen3-8b-awq",
    )


@pytest.mark.parametrize("retriever_name", ["bm25", "dense"])
def test_rag_answer_service_returns_grounded_answer(
    retriever_name: str,
    tmp_path: Path,
) -> None:
    """各Retriever名で検索、生成、引用、usage、JSON保存を一貫して扱う。"""
    retriever = FakeRetriever((make_search_result(),))
    client = FakeGenerationClient()
    service = make_service(retriever, client, retriever_name=retriever_name)

    answer = service.answer(
        "契約金額は?",
        top_k=10,
        context_config=RagContextConfig(context_token_budget=1000),
        generation_config=GenerationConfig(),
    )
    output_path = tmp_path / "answer.json"
    save_rag_answer(answer, output_path)
    record = json.loads(output_path.read_text(encoding="utf-8"))

    assert answer.retriever_name == retriever_name
    assert answer.answer.endswith("[S1]")
    assert answer.citations[0].relative_path == "資料/契約.md"
    assert answer.citations[0].locator == "line:1-2"
    assert answer.usage.total_tokens == 40
    assert answer.timing.total_seconds >= 0
    assert client.generate_calls == 1
    assert [message.role for message in client.messages] == ["system", "user"]
    assert "path" not in record
    assert "C:\\" not in output_path.read_text(encoding="utf-8")
    assert not (tmp_path / "answer.json.tmp").exists()


def test_rag_answer_service_does_not_generate_without_context() -> None:
    """検索結果0件ではLLMを呼ばず根拠不足回答を返す。"""
    client = FakeGenerationClient()
    service = make_service(FakeRetriever(()), client)

    answer = service.answer(
        "不明な質問",
        top_k=10,
        context_config=RagContextConfig(),
        generation_config=GenerationConfig(),
    )

    assert answer.answer == "提供された資料からは確認できません"
    assert answer.selected_context_count == 0
    assert client.generate_calls == 0
    assert [issue.issue_type for issue in answer.issues] == ["no_retrieval_result"]


def test_rag_answer_service_keeps_search_context_when_generation_fails() -> None:
    """LLM失敗を検索失敗と混同せず、選択済み根拠を保持する。"""
    client = FakeGenerationClient(should_fail=True)
    service = make_service(FakeRetriever((make_search_result(),)), client)

    answer = service.answer(
        "契約金額は?",
        top_k=10,
        context_config=RagContextConfig(context_token_budget=1000),
        generation_config=GenerationConfig(),
    )

    assert not answer.generation_succeeded
    assert answer.answer == ""
    assert answer.selected_context_count == 1
    assert answer.selected_contexts[0].relative_path == "資料/契約.md"
    assert [issue.issue_type for issue in answer.issues] == ["llm_request_timeout"]


def test_rag_answer_service_reports_answer_truncated_by_token_limit() -> None:
    """生成上限で終了した回答を、項目欠落の可能性がある状態として記録する。"""
    client = FakeGenerationClient(finish_reason="length")
    service = make_service(FakeRetriever((make_search_result(),)), client)

    answer = service.answer(
        "契約金額は?",
        top_k=10,
        context_config=RagContextConfig(context_token_budget=1000),
        generation_config=GenerationConfig(max_tokens=10),
    )

    assert answer.finish_reason == "length"
    assert [issue.issue_type for issue in answer.issues] == ["answer_truncated"]
