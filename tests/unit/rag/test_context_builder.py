"""RAGコンテキスト構築のテスト。"""

from dataclasses import dataclass

import pytest

from signate_drive_rag.rag import RagContextBuilder, RagContextConfig
from signate_drive_rag.retrieval import SearchResult


@dataclass
class ConstantTokenCounter:
    """テスト条件をtokenizer実装から分離する固定token計数器。"""

    token_count: int = 1

    def count_tokens(self, text: str) -> int:
        """指定した固定token数を返す。"""
        return self.token_count


def make_result(
    rank: int,
    *,
    chunk_id: str | None = None,
    relative_path: str | None = None,
    locator: str | None = None,
    text: str | None = None,
    metadata: dict[str, str | int | float | bool | None] | None = None,
) -> SearchResult:
    """差分だけ指定できる検索結果を作る。"""
    return SearchResult(
        rank=rank,
        chunk_id=chunk_id or f"chunk-{rank}",
        relative_path=relative_path or f"資料/{rank}.md",
        locator=locator or f"line:{rank}",
        parser_name="markdown",
        unit_type="markdown_section",
        score=1.0 / rank,
        channel_ranks={},
        text=text if text is not None else f"本文{rank}",
        metadata=metadata or {},
    )


def test_context_builder_preserves_ranking_sources_and_metadata() -> None:
    """検索順位、連番source_id、原本位置、OCR metadataを保持する。"""
    builder = RagContextBuilder(ConstantTokenCounter())
    results = (
        make_result(1, metadata={"ocr_used": True, "page": 3}),
        make_result(2),
    )

    first = builder.build(results, config=RagContextConfig())
    second = builder.build(results, config=RagContextConfig())

    assert first == second
    assert [context.source_id for context in first.contexts] == ["S1", "S2"]
    assert [context.rank for context in first.contexts] == [1, 2]
    assert first.contexts[0].relative_path == "資料/1.md"
    assert first.contexts[0].locator == "line:1"
    assert first.contexts[0].metadata == {"ocr_used": True, "page": 3}
    assert "[S1]" in first.context_text


def test_context_builder_excludes_empty_and_duplicate_candidates() -> None:
    """空本文と3種類の重複をそれぞれ除外する。"""
    results = (
        make_result(1),
        make_result(2, chunk_id="chunk-1"),
        make_result(3, relative_path="資料/1.md", locator="line:1"),
        make_result(4, relative_path="資料/別.md", text="本文1"),
        make_result(5, text=" "),
    )

    result = RagContextBuilder(ConstantTokenCounter()).build(
        results,
        config=RagContextConfig(),
    )

    assert len(result.contexts) == 1
    assert result.summary.excluded_duplicate_chunk_count == 1
    assert result.summary.excluded_duplicate_locator_count == 1
    assert result.summary.excluded_duplicate_content_count == 1
    assert result.summary.excluded_empty_count == 1


def test_context_builder_applies_document_context_and_token_limits() -> None:
    """文書別上限、全体件数、token budgetを決定的に適用する。"""
    same_document = (
        make_result(1, relative_path="資料/a.md"),
        make_result(2, relative_path="資料/a.md"),
        make_result(3, relative_path="資料/b.md"),
    )
    document_limited = RagContextBuilder(ConstantTokenCounter()).build(
        same_document,
        config=RagContextConfig(
            max_contexts=2,
            max_contexts_per_document=1,
            context_token_budget=10,
        ),
    )
    token_limited = RagContextBuilder(ConstantTokenCounter()).build(
        (make_result(1), make_result(2)),
        config=RagContextConfig(
            max_contexts=2,
            max_contexts_per_document=2,
            context_token_budget=1,
        ),
    )

    assert [context.relative_path for context in document_limited.contexts] == [
        "資料/a.md",
        "資料/b.md",
    ]
    assert document_limited.summary.excluded_document_limit_count == 1
    assert len(token_limited.contexts) == 1
    assert token_limited.summary.excluded_token_budget_count == 1


def test_context_builder_rejects_absolute_path() -> None:
    """LLM入力へ原本の絶対パスを流出させない。"""
    result = make_result(1, relative_path="C:/private/document.md")

    with pytest.raises(ValueError, match="絶対パス"):
        RagContextBuilder(ConstantTokenCounter()).build(
            (result,),
            config=RagContextConfig(),
        )
