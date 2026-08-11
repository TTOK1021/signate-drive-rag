"""回答生成で選択されたチャンクと原本内の前後関係を診断する。"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from signate_drive_rag.answer_evaluation.loader import (
    AnswerEvaluationInputError,
    calculate_evaluation_file_sha256,
)
from signate_drive_rag.answer_evaluation.models import AuditContext, SubmissionAudit
from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.source_hints import (
    QuerySourceHints,
    extract_query_source_hints,
    match_source_path,
)


@dataclass(frozen=True, slots=True)
class NeighborChunkDiagnostic:
    """選択チャンクと同じ原本にある隣接チャンク。"""

    chunk_id: str
    chunk_index: int
    locator: str | None
    unit_type: str
    heading_path: tuple[str, ...]
    text_preview: str


@dataclass(frozen=True, slots=True)
class SelectedChunkDiagnostic:
    """回答生成で選択された1チャンクの診断情報。"""

    source_id: str | None
    rank: int | None
    chunk_id: str | None
    relative_path: str
    locator: str | None
    parser_name: str | None
    unit_type: str | None
    retrieval_score: float | None
    channel_ranks: tuple[tuple[str, int], ...]
    heading_path: tuple[str, ...]
    source_label_matches: bool
    filename_matches: bool
    extension_matches: bool
    path_match_score: int
    chunk_found: bool
    previous_chunk: NeighborChunkDiagnostic | None
    next_chunk: NeighborChunkDiagnostic | None
    text_preview: str


@dataclass(frozen=True, slots=True)
class QuestionChunkDiagnostic:
    """1質問で選択されたチャンクとpath手掛かりの診断。"""

    index: int
    question: str
    source_label_hint: str | None
    filename_hints: tuple[str, ...]
    extension_hints: tuple[str, ...]
    contexts: tuple[SelectedChunkDiagnostic, ...]


@dataclass(frozen=True, slots=True)
class ChunkDiagnosticSummary:
    """チャンク診断の集計情報。"""

    question_count: int
    selected_context_count: int
    chunks_found: int
    chunks_missing: int
    contexts_with_heading: int
    contexts_with_previous: int
    contexts_with_next: int
    source_label_match_count: int
    filename_match_count: int
    extension_match_count: int
    path_match_count: int
    chunks_file_sha256: str


@dataclass(frozen=True, slots=True)
class ChunkDiagnosticResult:
    """質問別チャンク診断と集計。"""

    questions: tuple[QuestionChunkDiagnostic, ...]
    summary: ChunkDiagnosticSummary


@dataclass(frozen=True, slots=True)
class _ChunkSnapshot:
    chunk_id: str
    relative_path: str
    chunk_index: int
    locator: str | None
    unit_type: str
    heading_path: tuple[str, ...]
    text: str


class ChunkDiagnosticService:
    """提出監査とchunks.jsonlを結合して選択チャンクを診断する。"""

    def diagnose(
        self,
        audits: tuple[SubmissionAudit, ...],
        chunks_path: Path,
    ) -> ChunkDiagnosticResult:
        """選択原本だけを読み、前後チャンクとpath一致状態を返す。"""
        selected_paths = {
            context.relative_path for audit in audits for context in audit.selected_contexts
        }
        chunks_by_path = _load_selected_chunks(chunks_path, selected_paths)
        questions = tuple(
            _diagnose_question(audit, chunks_by_path)
            for audit in sorted(audits, key=lambda item: item.index)
        )
        contexts = tuple(context for question in questions for context in question.contexts)
        return ChunkDiagnosticResult(
            questions=questions,
            summary=ChunkDiagnosticSummary(
                question_count=len(questions),
                selected_context_count=len(contexts),
                chunks_found=sum(context.chunk_found for context in contexts),
                chunks_missing=sum(not context.chunk_found for context in contexts),
                contexts_with_heading=sum(bool(context.heading_path) for context in contexts),
                contexts_with_previous=sum(
                    context.previous_chunk is not None for context in contexts
                ),
                contexts_with_next=sum(context.next_chunk is not None for context in contexts),
                source_label_match_count=sum(context.source_label_matches for context in contexts),
                filename_match_count=sum(context.filename_matches for context in contexts),
                extension_match_count=sum(context.extension_matches for context in contexts),
                path_match_count=sum(context.path_match_score > 0 for context in contexts),
                chunks_file_sha256=calculate_evaluation_file_sha256(chunks_path),
            ),
        )


def chunk_diagnostic_to_record(
    diagnostic: QuestionChunkDiagnostic,
) -> dict[str, JsonValue]:
    """質問別診断をJSON互換の辞書へ変換する。"""
    return cast(dict[str, JsonValue], asdict(diagnostic))


def _diagnose_question(
    audit: SubmissionAudit,
    chunks_by_path: dict[str, tuple[_ChunkSnapshot, ...]],
) -> QuestionChunkDiagnostic:
    hints = extract_query_source_hints(audit.question)
    return QuestionChunkDiagnostic(
        index=audit.index,
        question=audit.question,
        source_label_hint=hints.source_label,
        filename_hints=tuple(sorted(hints.filenames)),
        extension_hints=tuple(sorted(hints.extensions)),
        contexts=tuple(
            _diagnose_context(context, hints, chunks_by_path.get(context.relative_path, ()))
            for context in audit.selected_contexts
        ),
    )


def _diagnose_context(
    context: AuditContext,
    hints: QuerySourceHints,
    source_chunks: tuple[_ChunkSnapshot, ...],
) -> SelectedChunkDiagnostic:
    path_match = match_source_path(hints, context.relative_path)
    selected_position = next(
        (
            index
            for index, chunk in enumerate(source_chunks)
            if context.chunk_id is not None and chunk.chunk_id == context.chunk_id
        ),
        None,
    )
    selected_chunk = None if selected_position is None else source_chunks[selected_position]
    previous_chunk = (
        None
        if selected_position is None or selected_position == 0
        else _neighbor(source_chunks[selected_position - 1])
    )
    next_chunk = (
        None
        if selected_position is None or selected_position + 1 >= len(source_chunks)
        else _neighbor(source_chunks[selected_position + 1])
    )
    heading_path = (
        context.heading_path
        if context.heading_path
        else (() if selected_chunk is None else selected_chunk.heading_path)
    )
    return SelectedChunkDiagnostic(
        source_id=context.source_id,
        rank=context.rank,
        chunk_id=context.chunk_id,
        relative_path=context.relative_path,
        locator=context.locator,
        parser_name=context.parser_name,
        unit_type=context.unit_type,
        retrieval_score=context.retrieval_score,
        channel_ranks=context.channel_ranks,
        heading_path=heading_path,
        source_label_matches=path_match.source_label_matches,
        filename_matches=path_match.filename_matches,
        extension_matches=path_match.extension_matches,
        path_match_score=path_match.score,
        chunk_found=selected_chunk is not None,
        previous_chunk=previous_chunk,
        next_chunk=next_chunk,
        text_preview=_preview(context.text),
    )


def _neighbor(chunk: _ChunkSnapshot) -> NeighborChunkDiagnostic:
    return NeighborChunkDiagnostic(
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        locator=chunk.locator,
        unit_type=chunk.unit_type,
        heading_path=chunk.heading_path,
        text_preview=_preview(chunk.text),
    )


def _load_selected_chunks(
    chunks_path: Path,
    selected_paths: set[str],
) -> dict[str, tuple[_ChunkSnapshot, ...]]:
    if not chunks_path.exists():
        raise AnswerEvaluationInputError(f"chunks.jsonlが存在しません: {chunks_path}")
    if not chunks_path.is_file():
        raise AnswerEvaluationInputError(f"chunks入力がファイルではありません: {chunks_path}")

    grouped: dict[str, list[_ChunkSnapshot]] = defaultdict(list)
    selected_chunk_ids: set[str] = set()
    try:
        with chunks_path.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if line.strip() == "":
                    raise AnswerEvaluationInputError(
                        f"{chunks_path}:{line_number}: 空行は使用できません。"
                    )
                record = _json_record(line, chunks_path, line_number)
                relative_path = _required_string(
                    record,
                    "relative_path",
                    chunks_path,
                    line_number,
                )
                if relative_path not in selected_paths:
                    continue
                chunk = _chunk_snapshot(record, chunks_path, line_number)
                if chunk.chunk_id in selected_chunk_ids:
                    raise AnswerEvaluationInputError(
                        f"{chunks_path}:{line_number}: chunk_idが重複しています: {chunk.chunk_id}"
                    )
                selected_chunk_ids.add(chunk.chunk_id)
                grouped[relative_path].append(chunk)
    except UnicodeDecodeError as error:
        raise AnswerEvaluationInputError(
            f"chunks.jsonlをUTF-8として読み込めません: {chunks_path}"
        ) from error

    return {
        relative_path: tuple(sorted(chunks, key=lambda chunk: (chunk.chunk_index, chunk.chunk_id)))
        for relative_path, chunks in grouped.items()
    }


def _chunk_snapshot(
    record: dict[str, Any],
    path: Path,
    line_number: int,
) -> _ChunkSnapshot:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: metadataはオブジェクトである必要があります。"
        )
    locator = record.get("locator")
    if locator is not None and not isinstance(locator, str):
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: locatorは文字列またはnullである必要があります。"
        )
    chunk_index = record.get("chunk_index")
    if isinstance(chunk_index, bool) or not isinstance(chunk_index, int):
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: chunk_indexは整数である必要があります。"
        )
    return _ChunkSnapshot(
        chunk_id=_required_string(record, "chunk_id", path, line_number),
        relative_path=_required_string(record, "relative_path", path, line_number),
        chunk_index=chunk_index,
        locator=locator,
        unit_type=_required_string(record, "unit_type", path, line_number),
        heading_path=_metadata_heading_path(metadata, path, line_number),
        text=_required_string(record, "text", path, line_number),
    )


def _metadata_heading_path(
    metadata: dict[str, Any],
    path: Path,
    line_number: int,
) -> tuple[str, ...]:
    value = metadata.get("heading_path", [])
    if not isinstance(value, list) or any(not isinstance(heading, str) for heading in value):
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: metadata.heading_pathは文字列配列である必要があります。"
        )
    return tuple(value)


def _json_record(line: str, path: Path, line_number: int) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: 有効なJSONではありません。"
        ) from error
    if not isinstance(value, dict):
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: JSONオブジェクトである必要があります。"
        )
    return value


def _required_string(
    record: dict[str, Any],
    field_name: str,
    path: Path,
    line_number: int,
) -> str:
    value = record.get(field_name)
    if not isinstance(value, str) or value == "":
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: {field_name}は空でない文字列である必要があります。"
        )
    return value


def _preview(text: str, maximum_characters: int = 500) -> str:
    normalized = " ".join(text.replace("\r", "\n").splitlines())
    return normalized[:maximum_characters]
