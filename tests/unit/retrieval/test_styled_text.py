"""原本位置と文字装飾に基づく決定的抽出のテスト。"""

from types import MappingProxyType

from signate_drive_rag.retrieval.models import LexicalRecord
from signate_drive_rag.retrieval.source_catalog import SourceCatalog, SourceResolution
from signate_drive_rag.retrieval.styled_text import StyleExtractionQueryEngine

_HIGHLIGHTED_AMOUNT = "見込金額\uff08税込\uff09: 4,675,000 JPY"


def make_record(
    *,
    chunk_id: str,
    relative_path: str = "プロジェクト/架空分析株式会社/00.提案/提案書.pptx",
    slide_number: int,
    text: str,
    font_color: str = "white",
    highlight_color: str | None = None,
) -> LexicalRecord:
    """文字装飾を持つPowerPoint検索recordを作る。"""
    return LexicalRecord(
        record_index=slide_number,
        chunk_id=chunk_id,
        relative_path=relative_path,
        parser_name="docling_pptx",
        unit_type="pptx_slide_text",
        text=text,
        locator=f"slide:{slide_number}/item:{slide_number * 10}",
        metadata={
            "slide_number": slide_number,
            "styled_text": [
                {
                    "font_color_name": font_color,
                    "highlight_color_name": highlight_color,
                    "text": text,
                }
            ],
        },
    )


def test_style_engine_extracts_highlighted_text_at_explicit_slide() -> None:
    """明示されたスライドと色に一致する文字列だけを抽出する。"""
    records = (
        make_record(
            chunk_id="target",
            slide_number=7,
            text="1. データ理解・EDA",
            highlight_color="red",
        ),
        make_record(
            chunk_id="other-slide",
            slide_number=6,
            text="分析基盤の整備",
            highlight_color="red",
        ),
        make_record(
            chunk_id="other-color",
            slide_number=7,
            text="2. モデル構築",
            highlight_color="blue",
        ),
    )
    catalog = SourceCatalog(records)
    query = "架空分析株式会社の提案書P7で、赤で強調されている文字列を抜き出してください"

    results = StyleExtractionQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_answer"] == "1. データ理解・EDA"
    assert results[0].metadata["requested_location_number"] == 7
    assert results[0].metadata["source_locators"] == ["slide:7/item:70"]


def test_style_engine_distinguishes_font_color_from_highlight_color() -> None:
    """文字色の指定では背景ハイライトだけが一致する文字列を含めない。"""
    records = (
        make_record(
            chunk_id="font-red",
            slide_number=3,
            text="重要事項",
            font_color="red",
        ),
        make_record(
            chunk_id="highlight-red",
            slide_number=3,
            text="補足事項",
            highlight_color="red",
        ),
    )
    catalog = SourceCatalog(records)
    query = "架空分析株式会社の提案書スライド3で赤文字になっている箇所を教えてください"

    results = StyleExtractionQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_answer"] == "重要事項"


def test_style_engine_requires_an_explicit_location() -> None:
    """位置指定がない文書全体から色だけで推測しない。"""
    record = make_record(
        chunk_id="red",
        slide_number=7,
        text="重要事項",
        highlight_color="red",
    )
    catalog = SourceCatalog((record,))
    query = "提案書.pptxで赤く強調されている文字列を教えてください"

    results = StyleExtractionQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert results == ()


def test_style_engine_does_not_treat_organization_name_as_a_color() -> None:
    """組織名に含まれる色名を装飾指定として誤認しない。"""
    record = make_record(
        chunk_id="red",
        relative_path="プロジェクト/白峰分析株式会社/提案書.pptx",
        slide_number=7,
        text="重要事項",
        highlight_color="red",
    )
    catalog = SourceCatalog((record,))
    query = "白峰分析株式会社の提案書P7で赤く強調されている文字列を教えてください"

    results = StyleExtractionQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["requested_color"] == "red"


def test_style_engine_extracts_all_highlights_from_one_related_document() -> None:
    """全件指定では関連版も調べ、分割された装飾runを原文へ復元する。"""
    old_path = "プロジェクト/架空分析株式会社/報告資料_2025-01-01.docx"
    latest_path = "プロジェクト/架空分析株式会社/報告資料_2025-02-01.docx"
    old_record = LexicalRecord(
        record_index=0,
        chunk_id="old",
        relative_path=old_path,
        parser_name="docling_docx",
        unit_type="docx_paragraph",
        text="通常の本文",
        locator="item:10",
        metadata={},
    )
    latest_record = LexicalRecord(
        record_index=1,
        chunk_id="latest",
        relative_path=latest_path,
        parser_name="docling_docx",
        unit_type="docx_paragraph",
        text=_HIGHLIGHTED_AMOUNT,
        locator="item:20",
        metadata={
            "styled_text": [
                {"highlight_color_name": "yellow", "text": "見込金額\uff08税込\uff09"},
                {"highlight_color_name": "yellow", "text": ":"},
                {"highlight_color_name": "yellow", "text": " 4,675,000 JPY"},
            ]
        },
    )
    catalog = SourceCatalog((old_record, latest_record))
    resolution = SourceResolution(
        primary_paths=(old_path,),
        related_paths=(latest_path,),
        relation_by_path=MappingProxyType({old_path: "primary", latest_path: "version"}),
    )

    results = StyleExtractionQueryEngine(catalog).search(
        "資料\uff08docx\uff09で黄色にハイライトされた部分をすべて抜き出してください",
        resolution=resolution,
    )

    assert len(results) == 1
    assert results[0].relative_path == latest_path
    assert results[0].metadata["deterministic_operation"] == "styled_text_in_document"
    assert results[0].metadata["deterministic_answer"] == _HIGHLIGHTED_AMOUNT
    assert results[0].metadata["requested_location_kind"] == "document"
