"""検索結果を制限付きLLMコンテキストへ変換する。"""

import hashlib
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import PurePosixPath

from signate_drive_rag.rag.models import (
    RagContext,
    RagContextBuildResult,
    RagContextBuildSummary,
    RagContextConfig,
)
from signate_drive_rag.rag.tokenizer import TokenCounter
from signate_drive_rag.retrieval import SearchResult

WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_STRUCTURAL_METADATA_LABELS = (
    ("heading_path", "見出し"),
    ("heading", "見出し"),
    ("slide_title", "スライド"),
    ("sheet_name", "シート"),
    ("section_title", "セクション"),
)
_PREVIOUS_CONTEXT_METADATA_KEY = "previous_context"
_PAIRED_CONTEXT_METADATA_KEY = "paired_context"
_STYLED_TEXT_METADATA_KEY = "styled_text"
_CODE_INTENT_MARKERS = (
    "コード",
    "実装",
    "関数",
    "ロジック",
    "条件",
    "判定",
    "変数",
    "処理",
)
_OUTPUT_INTENT_MARKERS = (
    "出力",
    "結果",
    "サマリ",
    "図",
    "グラフ",
    "可視化",
    "ヒートマップ",
)


class RagContextBuilder:
    """検索順位を維持して重複とtoken量を制御する。"""

    def __init__(self, token_counter: TokenCounter) -> None:
        self._token_counter = token_counter

    def build(
        self,
        search_results: tuple[SearchResult, ...],
        *,
        config: RagContextConfig,
        query: str | None = None,
    ) -> RagContextBuildResult:
        """上位結果から決定的なRAGコンテキストを構築する。"""
        _validate_config(config)
        selected: list[RagContext] = []
        rendered_contexts: list[str] = []
        seen_chunk_ids: set[str] = set()
        seen_locators: set[tuple[str, str]] = set()
        seen_content_hashes: set[str] = set()
        document_counts: Counter[str] = Counter()
        excluded: Counter[str] = Counter()
        total_tokens = 0

        for result in search_results:
            if len(selected) >= config.max_contexts:
                break
            text = result.text
            if text.strip() == "":
                excluded["empty"] += 1
                continue
            if result.chunk_id in seen_chunk_ids:
                excluded["duplicate_chunk"] += 1
                continue
            locator = "" if result.locator is None else result.locator
            locator_key = (result.relative_path, locator)
            if locator_key in seen_locators:
                excluded["duplicate_locator"] += 1
                continue
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if content_hash in seen_content_hashes:
                excluded["duplicate_content"] += 1
                continue
            if document_counts[result.relative_path] >= config.max_contexts_per_document:
                excluded["document_limit"] += 1
                continue
            _validate_relative_path(result.relative_path)
            source_id = f"S{len(selected) + 1}"
            rendered = _render_context(
                source_id=source_id,
                relative_path=result.relative_path,
                locator=locator,
                unit_type=result.unit_type,
                metadata=result.metadata,
                text=text,
                query=query,
            )
            token_count = self._token_counter.count_tokens(rendered)
            if total_tokens + token_count > config.context_token_budget:
                excluded["token_budget"] += 1
                continue
            selected.append(
                RagContext(
                    source_id=source_id,
                    rank=result.rank,
                    chunk_id=result.chunk_id,
                    relative_path=result.relative_path,
                    locator=locator,
                    unit_type=result.unit_type,
                    parser_name=result.parser_name,
                    retrieval_score=result.score,
                    channel_ranks=result.channel_ranks,
                    text=text,
                    metadata=result.metadata,
                    token_count=token_count,
                )
            )
            rendered_contexts.append(rendered)
            total_tokens += token_count
            seen_chunk_ids.add(result.chunk_id)
            seen_locators.add(locator_key)
            seen_content_hashes.add(content_hash)
            document_counts[result.relative_path] += 1

        context_text = "\n\n".join(rendered_contexts)
        summary = RagContextBuildSummary(
            retrieved_result_count=len(search_results),
            selected_context_count=len(selected),
            selected_document_count=len(document_counts),
            excluded_empty_count=excluded["empty"],
            excluded_duplicate_chunk_count=excluded["duplicate_chunk"],
            excluded_duplicate_locator_count=excluded["duplicate_locator"],
            excluded_duplicate_content_count=excluded["duplicate_content"],
            excluded_document_limit_count=excluded["document_limit"],
            excluded_token_budget_count=excluded["token_budget"],
            context_tokens=total_tokens,
            context_characters=len(context_text),
        )
        return RagContextBuildResult(
            contexts=tuple(selected),
            context_text=context_text,
            summary=summary,
        )


def _render_context(
    *,
    source_id: str,
    relative_path: str,
    locator: str,
    unit_type: str,
    metadata: Mapping[str, object],
    text: str,
    query: str | None,
) -> str:
    lines = [
        f"[{source_id}]",
        f"ファイル: {relative_path}",
        f"位置: {locator or '(不明)'}",
        f"種類: {unit_type}",
    ]
    structure_lines = _structural_context_lines(metadata)
    lines.extend(structure_lines)
    lines.extend(_output_contract_lines(metadata))
    if not structure_lines:
        previous_context = _previous_context_text(metadata)
        if previous_context is not None:
            lines.extend(["直前の構造文脈:", previous_context])
    paired_context = _paired_context_text(metadata)
    if paired_context is not None and _should_include_paired_context(query):
        lines.extend(["対応コードセル:", paired_context])
    styled_text = _styled_text_lines(metadata)
    if styled_text:
        lines.append("書式付き文字列:")
        lines.extend(styled_text)
    lines.extend(["内容:", text])
    return "\n".join(lines)


def _structural_context_lines(metadata: Mapping[str, object]) -> list[str]:
    lines: list[str] = []
    seen_values: set[str] = set()
    for key, label in _STRUCTURAL_METADATA_LABELS:
        value = _structural_value(metadata.get(key))
        if value is None or value in seen_values:
            continue
        seen_values.add(value)
        lines.append(f"{label}: {value}")
    return lines


def _structural_value(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        joined = " > ".join(item.strip() for item in value if item.strip())
        return joined or None
    return None


def _output_contract_lines(metadata: Mapping[str, object]) -> list[str]:
    value = metadata.get("output_contract")
    if not isinstance(value, dict):
        return []
    requested_fields = value.get("requested_fields")
    response_shape = value.get("response_shape")
    requires_complete_list = value.get("requires_complete_list")
    include_intermediate_values = value.get("include_intermediate_values")
    if not (
        isinstance(requested_fields, list)
        and all(isinstance(item, str) for item in requested_fields)
        and response_shape in {"scalar", "list"}
        and isinstance(requires_complete_list, bool)
        and isinstance(include_intermediate_values, bool)
    ):
        return []
    return [
        "回答出力契約:",
        f"最終回答項目: {', '.join(requested_fields)}",
        f"回答形式: {response_shape}",
        f"全件列挙: {'必須' if requires_complete_list else '不要'}",
        f"中間計算値: {'含める' if include_intermediate_values else '含めない'}",
    ]


def _previous_context_text(metadata: Mapping[str, object]) -> str | None:
    value = metadata.get(_PREVIOUS_CONTEXT_METADATA_KEY)
    if not isinstance(value, dict):
        return None
    text = value.get("text")
    if not isinstance(text, str) or text.strip() == "":
        return None
    locator = value.get("locator")
    locator_label = locator if isinstance(locator, str) and locator else "(不明)"
    return f"位置: {locator_label}\n{text.strip()}"


def _paired_context_text(metadata: Mapping[str, object]) -> str | None:
    value = metadata.get(_PAIRED_CONTEXT_METADATA_KEY)
    if not isinstance(value, dict):
        return None
    text = value.get("text")
    if not isinstance(text, str) or text.strip() == "":
        return None
    locator = value.get("locator")
    locator_label = locator if isinstance(locator, str) and locator else "(不明)"
    return f"位置: {locator_label}\n{text.strip()}"


def _should_include_paired_context(query: str | None) -> bool:
    """直接呼出しとの互換性を保ち、質問がある場合だけ意図でコード表示を決める。"""
    if query is None:
        return True
    has_code_intent = any(marker in query for marker in _CODE_INTENT_MARKERS)
    has_output_intent = any(marker in query for marker in _OUTPUT_INTENT_MARKERS)
    return has_code_intent and not has_output_intent


def _styled_text_lines(metadata: Mapping[str, object]) -> list[str]:
    value = metadata.get(_STYLED_TEXT_METADATA_KEY)
    if not isinstance(value, list):
        return []
    lines: list[str] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or text.strip() == "":
            continue
        font_color = item.get("font_color_name") or item.get("font_color")
        highlight_color = item.get("highlight_color_name") or item.get("highlight_color")
        labels = []
        if isinstance(font_color, str) and font_color:
            labels.append(f"文字色={font_color}")
        if isinstance(highlight_color, str) and highlight_color:
            labels.append(f"ハイライト={highlight_color}")
        lines.append(f"{text.strip()} [{'、'.join(labels)}]")
    return lines


def _validate_config(config: RagContextConfig) -> None:
    if config.max_contexts <= 0:
        raise ValueError("max_contextsは1以上である必要があります。")
    if config.max_contexts_per_document <= 0:
        raise ValueError("max_contexts_per_documentは1以上である必要があります。")
    if config.context_token_budget <= 0:
        raise ValueError("context_token_budgetは1以上である必要があります。")


def _validate_relative_path(relative_path: str) -> None:
    if (
        PurePosixPath(relative_path).is_absolute()
        or WINDOWS_ABSOLUTE_PATH.match(relative_path) is not None
    ):
        raise ValueError("RAGコンテキストへ絶対パスを含めることはできません。")
