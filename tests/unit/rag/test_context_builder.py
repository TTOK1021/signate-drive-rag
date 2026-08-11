"""RAGコンテキスト構築のテスト。"""

from dataclasses import dataclass

import pytest

from signate_drive_rag.domain.extracted_document import JsonValue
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
    metadata: dict[str, JsonValue] | None = None,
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


def test_context_builder_renders_structural_metadata_before_content() -> None:
    """見出し、スライド名、シート名を本文より前の構造文脈として表示する。"""
    result = make_result(
        1,
        text="対象データは次のとおり。",
        metadata={
            "heading_path": ["契約書", "3. 業務範囲"],
            "slide_title": "対象データ",
            "sheet_name": "集計",
        },
    )

    built = RagContextBuilder(ConstantTokenCounter()).build(
        (result,),
        config=RagContextConfig(),
    )

    assert "見出し: 契約書 > 3. 業務範囲" in built.context_text
    assert "スライド: 対象データ" in built.context_text
    assert "シート: 集計" in built.context_text
    assert built.context_text.index("見出し:") < built.context_text.index("内容:")


def test_context_builder_renders_deterministic_output_contract() -> None:
    """決定的処理が要求する回答項目と列挙条件を本文より前へ表示する。"""
    result = make_result(
        1,
        text="最終回答: A、B",
        metadata={
            "output_contract": {
                "requested_fields": ["record_id"],
                "response_shape": "list",
                "requires_complete_list": True,
                "include_intermediate_values": False,
            }
        },
    )

    built = RagContextBuilder(ConstantTokenCounter()).build(
        (result,),
        config=RagContextConfig(),
    )

    assert "回答出力契約:" in built.context_text
    assert "最終回答項目: record_id" in built.context_text
    assert "回答形式: list" in built.context_text
    assert "全件列挙: 必須" in built.context_text
    assert "中間計算値: 含めない" in built.context_text
    assert built.context_text.index("回答出力契約:") < built.context_text.index("内容:")


def test_context_builder_uses_previous_context_only_without_structure() -> None:
    """自身に見出しがない場合だけ、事前に紐付けた直前見出しを表示する。"""
    previous_context = {
        "chunk_id": "heading",
        "locator": "cell:4",
        "unit_type": "notebook_cell",
        "heading_path": [],
        "text": "## 1. データ概要",
    }
    without_structure = make_result(
        1,
        metadata={"previous_context": previous_context},
    )
    with_structure = make_result(
        2,
        metadata={
            "heading_path": ["既存見出し"],
            "previous_context": previous_context,
        },
    )

    first = RagContextBuilder(ConstantTokenCounter()).build(
        (without_structure,),
        config=RagContextConfig(),
    )
    second = RagContextBuilder(ConstantTokenCounter()).build(
        (with_structure,),
        config=RagContextConfig(),
    )

    assert "直前の構造文脈:" in first.context_text
    assert "## 1. データ概要" in first.context_text
    assert "直前の構造文脈:" not in second.context_text


def test_context_builder_renders_paired_code_before_notebook_output() -> None:
    """Notebook出力に紐付くコードを、出力本文より前へ表示する。"""
    result = make_result(
        1,
        locator="cell:17/output:0",
        text="Attr7\n0.25",
        metadata={
            "paired_context": {
                "chunk_ids": ["code-chunk"],
                "locator": "cell:17",
                "unit_type": "notebook_cell",
                "text": "selected = frame[['Attr7']]",
            }
        },
    )

    built = RagContextBuilder(ConstantTokenCounter()).build(
        (result,),
        config=RagContextConfig(),
    )

    assert "対応コードセル:" in built.context_text
    assert "位置: cell:17" in built.context_text
    assert built.context_text.index("selected =") < built.context_text.index("内容:")
    assert built.contexts[0].text == "Attr7\n0.25"


def test_context_builder_hides_paired_code_for_output_intent() -> None:
    """出力値を尋ねる質問では、回答を散らすNotebookコードを表示しない。"""
    result = make_result(
        1,
        text="相関 上位5\nAttr7 0.25",
        metadata={
            "paired_context": {
                "locator": "cell:17",
                "text": "selected = frame.corr()",
            }
        },
    )

    built = RagContextBuilder(ConstantTokenCounter()).build(
        (result,),
        config=RagContextConfig(),
        query="出力された相関 上位5の結果を答えてください",
    )

    assert "対応コードセル:" not in built.context_text
    assert "selected =" not in built.context_text


def test_context_builder_includes_paired_code_for_code_intent() -> None:
    """実装条件を尋ねる質問では、Notebook出力に対応するコードを表示する。"""
    result = make_result(
        1,
        text="処理完了",
        metadata={
            "paired_context": {
                "locator": "cell:8",
                "text": "is_cat = dtype == 'object' and nunique < 20",
            }
        },
    )

    built = RagContextBuilder(ConstantTokenCounter()).build(
        (result,),
        config=RagContextConfig(),
        query="CATをdtypeとユニーク数の条件でどう判定するコードですか",
    )

    assert "対応コードセル:" in built.context_text
    assert "is_cat =" in built.context_text


def test_context_builder_renders_office_style_metadata() -> None:
    """文字色とハイライトを本文の属性としてLLM文脈へ表示する。"""
    result = make_result(
        1,
        text="重要な評価指標",
        metadata={
            "styled_text": [
                {
                    "text": "重要な評価指標",
                    "font_color_name": "red",
                    "highlight_color_name": "yellow",
                }
            ]
        },
    )

    built = RagContextBuilder(ConstantTokenCounter()).build(
        (result,),
        config=RagContextConfig(),
        query="赤で強調された文字列を答えてください",
    )

    assert "書式付き文字列:" in built.context_text
    assert "重要な評価指標 [文字色=red、ハイライト=yellow]" in built.context_text
