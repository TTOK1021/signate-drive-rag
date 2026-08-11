"""Office OOXML書式抽出の単体テスト。"""

import zipfile
from pathlib import Path

from signate_drive_rag.domain import ExtractedUnit
from signate_drive_rag.ingestion.parsers.office_styles import (
    attach_docx_text_styles,
    attach_pptx_text_styles,
    read_docx_text_styles,
    read_pptx_text_styles,
)


def test_docx_styles_preserve_font_color_and_highlight(tmp_path: Path) -> None:
    """DOCX runの文字色とハイライトを一致する抽出単位へ付加する。"""
    path = tmp_path / "document.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "word/document.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:rPr><w:color w:val="FF0000"/>
  <w:highlight w:val="yellow"/></w:rPr><w:t>重要箇所</w:t></w:r></w:p></w:body>
</w:document>""",
        )
    units = (
        ExtractedUnit(
            unit_type="docx_text",
            text="これは重要箇所です。",
            locator="item:1",
            metadata={},
        ),
    )

    enriched = attach_docx_text_styles(units, read_docx_text_styles(path))

    assert enriched[0].metadata["styled_text"] == [
        {
            "text": "重要箇所",
            "font_color": "FF0000",
            "font_color_name": "red",
            "highlight_color": "yellow",
            "highlight_color_name": "yellow",
        }
    ]


def test_pptx_styles_are_scoped_to_same_slide(tmp_path: Path) -> None:
    """PPTX runの文字色を別スライドの同名本文へ誤って付加しない。"""
    path = tmp_path / "slides.pptx"
    slide_xml = """<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree><p:sp>
  <p:spPr><a:solidFill><a:srgbClr val="A23B2C"/></a:solidFill></p:spPr>
  <p:txBody><a:p><a:r><a:rPr>
  <a:solidFill><a:srgbClr val="FF0000"/></a:solidFill>
  </a:rPr><a:t>強調箇所</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:sld>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ppt/slides/slide1.xml", slide_xml)
    units = (
        ExtractedUnit(
            unit_type="pptx_slide_text",
            text="強調箇所",
            locator="slide:1/item:1",
            metadata={"slide_number": 1},
        ),
        ExtractedUnit(
            unit_type="pptx_slide_text",
            text="強調箇所",
            locator="slide:2/item:1",
            metadata={"slide_number": 2},
        ),
    )

    enriched = attach_pptx_text_styles(units, read_pptx_text_styles(path))

    assert enriched[0].metadata["styled_text"] == [
        {
            "text": "強調箇所",
            "font_color": "srgbClr:FF0000",
            "font_color_name": "red",
            "highlight_color": "srgbClr:A23B2C",
            "highlight_color_name": "red",
        }
    ]
    assert "styled_text" not in enriched[1].metadata
