"""Office OOXMLから文字色とハイライトを抽出する。"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from colorsys import rgb_to_hsv
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from xml.etree import ElementTree

from signate_drive_rag.domain import ExtractedUnit, JsonValue

STYLED_TEXT_METADATA_KEY = "styled_text"

_WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_DRAWING_NAMESPACE = "http://schemas.openxmlformats.org/drawingml/2006/main"
_PRESENTATION_NAMESPACE = "http://schemas.openxmlformats.org/presentationml/2006/main"
_SLIDE_MEMBER_PATTERN = re.compile(r"ppt/slides/slide(\d+)\.xml$")
_COLOR_NAMES = {
    "FF0000": "red",
    "FFFF0000": "red",
    "FFFF00": "yellow",
    "FFFFFF00": "yellow",
    "00FF00": "green",
    "FF00FF00": "green",
    "0000FF": "blue",
    "FF0000FF": "blue",
}


@dataclass(frozen=True, slots=True)
class OfficeTextStyle:
    """Office文書内の装飾された文字列。"""

    text: str
    font_color: str | None
    highlight_color: str | None
    scope_number: int | None = None


def read_docx_text_styles(source_path: Path) -> tuple[OfficeTextStyle, ...]:
    """DOCX本文runから明示された文字色とハイライトを取得する。"""
    if not zipfile.is_zipfile(source_path):
        return ()
    with zipfile.ZipFile(source_path) as archive:
        try:
            content = archive.read("word/document.xml")
        except KeyError:
            return ()
    root = ElementTree.fromstring(content)
    styles: list[OfficeTextStyle] = []
    for run in root.iter(f"{{{_WORD_NAMESPACE}}}r"):
        text = "".join(node.text or "" for node in run.iter(f"{{{_WORD_NAMESPACE}}}t"))
        properties = run.find(f"{{{_WORD_NAMESPACE}}}rPr")
        if text.strip() == "" or properties is None:
            continue
        color_node = properties.find(f"{{{_WORD_NAMESPACE}}}color")
        highlight_node = properties.find(f"{{{_WORD_NAMESPACE}}}highlight")
        font_color = _word_attribute(color_node, "val")
        highlight_color = _word_attribute(highlight_node, "val")
        if font_color is not None or highlight_color is not None:
            styles.append(
                OfficeTextStyle(
                    text=text,
                    font_color=font_color,
                    highlight_color=highlight_color,
                )
            )
    return tuple(styles)


def read_pptx_text_styles(source_path: Path) -> dict[int, tuple[OfficeTextStyle, ...]]:
    """PPTX各スライドのrunから文字色とハイライトを取得する。"""
    if not zipfile.is_zipfile(source_path):
        return {}
    styles_by_slide: dict[int, tuple[OfficeTextStyle, ...]] = {}
    with zipfile.ZipFile(source_path) as archive:
        slide_members = sorted(
            (
                (int(match.group(1)), member)
                for member in archive.namelist()
                if (match := _SLIDE_MEMBER_PATTERN.fullmatch(member)) is not None
            ),
            key=lambda item: item[0],
        )
        for slide_number, member in slide_members:
            root = ElementTree.fromstring(archive.read(member))
            slide_styles: list[OfficeTextStyle] = []
            for shape in root.iter(f"{{{_PRESENTATION_NAMESPACE}}}sp"):
                shape_fill = _drawing_color(
                    shape.find(
                        f"{{{_PRESENTATION_NAMESPACE}}}spPr/{{{_DRAWING_NAMESPACE}}}solidFill"
                    )
                )
                shape_highlight = shape_fill if _is_emphasis_color(shape_fill) else None
                for run in shape.iter(f"{{{_DRAWING_NAMESPACE}}}r"):
                    text_node = run.find(f"{{{_DRAWING_NAMESPACE}}}t")
                    text = "" if text_node is None else text_node.text or ""
                    properties = run.find(f"{{{_DRAWING_NAMESPACE}}}rPr")
                    if text.strip() == "" or properties is None:
                        continue
                    font_color = _drawing_color(
                        properties.find(f"{{{_DRAWING_NAMESPACE}}}solidFill")
                    )
                    highlight_color = (
                        _drawing_color(properties.find(f"{{{_DRAWING_NAMESPACE}}}highlight"))
                        or shape_highlight
                    )
                    if font_color is not None or highlight_color is not None:
                        slide_styles.append(
                            OfficeTextStyle(
                                text=text,
                                font_color=font_color,
                                highlight_color=highlight_color,
                                scope_number=slide_number,
                            )
                        )
            if slide_styles:
                styles_by_slide[slide_number] = tuple(slide_styles)
    return styles_by_slide


def attach_docx_text_styles(
    units: tuple[ExtractedUnit, ...],
    styles: tuple[OfficeTextStyle, ...],
) -> tuple[ExtractedUnit, ...]:
    """DOCX装飾情報を本文が一致する抽出単位へ付加する。"""
    return tuple(_attach_matching_styles(unit, styles) for unit in units)


def attach_pptx_text_styles(
    units: tuple[ExtractedUnit, ...],
    styles_by_slide: dict[int, tuple[OfficeTextStyle, ...]],
) -> tuple[ExtractedUnit, ...]:
    """PPTX装飾情報を同じスライド内の抽出単位へ付加する。"""
    enriched: list[ExtractedUnit] = []
    for unit in units:
        slide_number = unit.metadata.get("slide_number")
        styles = styles_by_slide.get(slide_number, ()) if type(slide_number) is int else ()
        enriched.append(_attach_matching_styles(unit, styles))
    return tuple(enriched)


def _attach_matching_styles(
    unit: ExtractedUnit,
    styles: tuple[OfficeTextStyle, ...],
) -> ExtractedUnit:
    compact_unit_text = _compact_style_text(unit.text)
    matched = [
        _style_record(style)
        for style in styles
        if (compact_style := _compact_style_text(style.text)) != ""
        and (compact_style in compact_unit_text or compact_unit_text in compact_style)
    ]
    if not matched:
        return unit
    metadata = dict(unit.metadata)
    metadata[STYLED_TEXT_METADATA_KEY] = cast(JsonValue, matched)
    return ExtractedUnit(
        unit_type=unit.unit_type,
        text=unit.text,
        locator=unit.locator,
        metadata=metadata,
    )


def _style_record(style: OfficeTextStyle) -> dict[str, JsonValue]:
    return {
        "text": style.text,
        "font_color": style.font_color,
        "font_color_name": _color_name(style.font_color),
        "highlight_color": style.highlight_color,
        "highlight_color_name": _color_name(style.highlight_color),
    }


def _word_attribute(node: ElementTree.Element | None, name: str) -> str | None:
    if node is None:
        return None
    value = node.get(f"{{{_WORD_NAMESPACE}}}{name}")
    if value is None or value.casefold() in {"auto", "none"}:
        return None
    return value


def _drawing_color(container: ElementTree.Element | None) -> str | None:
    if container is None:
        return None
    for color_type in ("srgbClr", "schemeClr", "sysClr", "prstClr"):
        node = container.find(f"{{{_DRAWING_NAMESPACE}}}{color_type}")
        if node is not None and (value := node.get("val")):
            return f"{color_type}:{value}"
    return None


def _color_name(value: str | None) -> str | None:
    if value is None:
        return None
    raw_value = value.split(":", maxsplit=1)[-1].upper()
    if raw_value in _COLOR_NAMES:
        return _COLOR_NAMES[raw_value]
    if re.fullmatch(r"(?:[0-9A-F]{2}){3,4}", raw_value) is not None:
        return _rgb_color_name(raw_value[-6:])
    return raw_value.casefold()


def _rgb_color_name(rgb_hex: str) -> str:
    red, green, blue = (int(rgb_hex[index : index + 2], 16) / 255 for index in range(0, 6, 2))
    hue, saturation, value = rgb_to_hsv(red, green, blue)
    if value <= 0.12:
        return "black"
    if saturation <= 0.12:
        return "white" if value >= 0.9 else "gray"
    degrees = hue * 360
    if degrees < 15 or degrees >= 345:
        return "red"
    if degrees < 45:
        return "orange"
    if degrees < 75:
        return "yellow"
    if degrees < 165:
        return "green"
    if degrees < 195:
        return "cyan"
    if degrees < 255:
        return "blue"
    if degrees < 285:
        return "purple"
    return "magenta"


def _is_emphasis_color(value: str | None) -> bool:
    return _color_name(value) not in {None, "black", "white", "gray"}


def _compact_style_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if not character.isspace())
