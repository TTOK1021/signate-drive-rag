"""検索結果を制限付きLLMコンテキストへ変換する。"""

import hashlib
import re
from collections import Counter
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


class RagContextBuilder:
    """検索順位を維持して重複とtoken量を制御する。"""

    def __init__(self, token_counter: TokenCounter) -> None:
        self._token_counter = token_counter

    def build(
        self,
        search_results: tuple[SearchResult, ...],
        *,
        config: RagContextConfig,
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
                text=text,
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
    text: str,
) -> str:
    return "\n".join(
        [
            f"[{source_id}]",
            f"ファイル: {relative_path}",
            f"位置: {locator or '(不明)'}",
            f"種類: {unit_type}",
            "内容:",
            text,
        ]
    )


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
