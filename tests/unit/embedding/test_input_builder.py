"""埋め込み入力生成のテスト。"""

from signate_drive_rag.chunking.models import RetrievalChunk
from signate_drive_rag.embedding.input_builder import build_embedding_inputs


def chunk(text: str = "本文") -> RetrievalChunk:
    """テスト用チャンクを作る。"""
    return RetrievalChunk(
        chunk_id="chunk-1",
        relative_path="資料/報告.md",
        parser_name="markdown",
        unit_type="markdown_section",
        text=text,
        locator="line:1-2",
        source_unit_indices=(0,),
        chunk_index=0,
        metadata={"heading_path": ["概要", "詳細"], "suffix": ".md"},
    )


def test_build_embedding_inputs_creates_contextual_text_and_metadata() -> None:
    """相対パス、locator、文脈、本文を含む埋め込み入力を生成する。"""
    inputs = build_embedding_inputs(
        (chunk("Ａ\r\n\r\n\r\nB\x00  "),),  # noqa: RUF001
        profile="contextual_v1",
        token_counter=len,
    )

    assert len(inputs) == 1
    embedding_input = inputs[0]
    assert embedding_input.row_id == 0
    assert embedding_input.chunk_id == "chunk-1"
    assert "[PATH]\n資料/報告.md" in embedding_input.text
    assert "[LOCATOR]\nline:1-2" in embedding_input.text
    assert "heading_path: 概要 > 詳細" in embedding_input.text
    assert "[CONTENT]\nA\n\nB" in embedding_input.text
    assert embedding_input.suffix == ".md"
    assert embedding_input.token_count == len(embedding_input.text)


def test_build_embedding_inputs_supports_content_only_profile() -> None:
    """content_onlyでは本文だけを正規化して埋め込み入力にする。"""
    inputs = build_embedding_inputs(
        (chunk("abc\r\ndef"),), profile="content_only", token_counter=len
    )

    assert inputs[0].text == "abc\ndef"


def test_build_embedding_inputs_includes_searchable_style_metadata() -> None:
    """Officeの強調文字列と色をDense検索用文脈へ含める。"""
    styled_chunk = RetrievalChunk(
        chunk_id="styled",
        relative_path="資料/提案書.pptx",
        parser_name="docling_pptx",
        unit_type="pptx_slide_text",
        text="重要項目",
        locator="slide:7/item:2",
        source_unit_indices=(0,),
        chunk_index=0,
        metadata={
            "styled_text": [
                {
                    "text": "重要項目",
                    "font_color_name": "red",
                }
            ]
        },
    )

    inputs = build_embedding_inputs(
        (styled_chunk,),
        profile="contextual_v1",
        token_counter=len,
    )

    assert "styled_text: 重要項目 red" in inputs[0].text


def test_build_embedding_inputs_rejects_absolute_relative_path() -> None:
    """絶対パスが混入したチャンクは成果物へ進めない。"""
    bad_chunk = RetrievalChunk(
        chunk_id="chunk-1",
        relative_path="C:/secret/file.md",
        parser_name="markdown",
        unit_type="markdown_section",
        text="本文",
        locator=None,
        source_unit_indices=(0,),
        chunk_index=0,
        metadata={},
    )

    try:
        build_embedding_inputs((bad_chunk,), profile="contextual_v1", token_counter=len)
    except ValueError as error:
        assert "relative_path" in str(error)
    else:
        raise AssertionError("ValueErrorが発生する必要があります。")
