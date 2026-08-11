"""検索用ChunkからDense埋め込み入力を生成する。"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Sequence

from signate_drive_rag.chunking.models import RetrievalChunk
from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.embedding.models import EmbeddingInput

CONTEXTUAL_PROFILE = "contextual_v1"
CONTENT_ONLY_PROFILE = "content_only"
EMBEDDING_PROFILES = (CONTEXTUAL_PROFILE, CONTENT_ONLY_PROFILE)
CONTEXT_KEYS = (
    "heading_path",
    "slide_title",
    "slide_number",
    "sheet_name",
    "range",
    "table_name",
    "header",
    "styled_text",
    "styled_cells",
    "unit_type",
    "parser_name",
    "suffix",
)
WINDOWS_ABSOLUTE_PATH_PATTERN = re.compile(r"[A-Za-z]:[\\/][^\s\"']+")
POSIX_ABSOLUTE_PATH_PATTERN = re.compile(r"(?<![\w:])/[^\s\"']+")


def build_embedding_inputs(
    chunks: Sequence[RetrievalChunk],
    *,
    profile: str,
    token_counter: Callable[[str], int],
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[EmbeddingInput, ...]:
    """chunks.jsonlの順序を維持して埋め込み入力を生成する。"""
    if profile not in EMBEDDING_PROFILES:
        raise ValueError(f"未対応のembedding profileです: {profile}")
    inputs = []
    total_items = len(chunks)
    if progress_callback is not None:
        progress_callback(0, total_items)
    for row_id, chunk in enumerate(chunks):
        text = _embedding_text(chunk, profile)
        if _contains_absolute_path(chunk.relative_path):
            raise ValueError(f"relative_pathに絶対パスが含まれています: {chunk.chunk_id}")
        inputs.append(
            EmbeddingInput(
                row_id=row_id,
                chunk_id=chunk.chunk_id,
                text=text,
                text_sha256=_sha256_text(text),
                token_count=token_counter(text),
                relative_path=chunk.relative_path,
                locator=chunk.locator,
                unit_type=chunk.unit_type,
                parser_name=chunk.parser_name,
                suffix=_suffix_from_path(chunk.relative_path),
            )
        )
        if progress_callback is not None:
            progress_callback(row_id + 1, total_items)
    return tuple(inputs)


def _embedding_text(chunk: RetrievalChunk, profile: str) -> str:
    if profile == CONTENT_ONLY_PROFILE:
        return _normalize_text(chunk.text)
    sections = [
        ("PATH", chunk.relative_path),
        ("LOCATOR", "" if chunk.locator is None else chunk.locator),
        ("CONTEXT", _context_text(chunk)),
        ("CONTENT", chunk.text),
    ]
    return _normalize_text(
        "\n\n".join(f"[{title}]\n{body}" for title, body in sections if body != "")
    )


def _context_text(chunk: RetrievalChunk) -> str:
    context_values: dict[str, str] = {
        "unit_type": chunk.unit_type,
        "parser_name": chunk.parser_name,
        "suffix": _suffix_from_path(chunk.relative_path),
    }
    for key in CONTEXT_KEYS:
        if key in {"unit_type", "parser_name", "suffix"}:
            continue
        value = _metadata_value(chunk.metadata.get(key))
        if value is not None:
            context_values[key] = value
    lines = []
    seen_values: set[str] = set()
    for key in CONTEXT_KEYS:
        value = context_values.get(key)
        if value is None or value == "" or value in seen_values:
            continue
        seen_values.add(value)
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _metadata_value(value: JsonValue | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, int | float | bool):
        return str(value)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return " > ".join(str(item) for item in value)
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return _style_metadata_value(value)
    return None


def _style_metadata_value(value: list[JsonValue]) -> str | None:
    keys = (
        "coordinate",
        "text",
        "value",
        "font_color",
        "font_color_name",
        "fill_color",
        "highlight_color",
        "highlight_color_name",
    )
    parts: list[str] = []
    for item in value[:20]:
        if not isinstance(item, dict):
            continue
        values = [str(item[key]) for key in keys if item.get(key) not in (None, "")]
        if values:
            parts.append(" ".join(values))
    return " ".join(parts) or None


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text.replace("\r\n", "\n").replace("\r", "\n"))
    normalized = normalized.replace("\x00", "")
    lines = [line.rstrip() for line in normalized.split("\n")]
    compacted: list[str] = []
    blank_count = 0
    for line in lines:
        if line == "":
            blank_count += 1
            if blank_count <= 1:
                compacted.append(line)
            continue
        blank_count = 0
        compacted.append(line)
    return "\n".join(compacted).strip()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _suffix_from_path(relative_path: str) -> str:
    name = relative_path.rsplit("/", maxsplit=1)[-1]
    if "." not in name:
        return ""
    return "." + name.rsplit(".", maxsplit=1)[-1].lower()


def _contains_absolute_path(value: str) -> bool:
    if WINDOWS_ABSOLUTE_PATH_PATTERN.search(value) is not None:
        return True
    return POSIX_ABSOLUTE_PATH_PATTERN.search(value) is not None
