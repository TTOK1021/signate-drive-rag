"""正解根拠がdocuments.jsonlとchunks.jsonlへ保存された範囲を監査する。"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast

from signate_drive_rag.answer_evaluation.coverage_models import (
    CorpusCoverageHit,
    CorpusCoverageItem,
    CorpusCoverageResult,
    CorpusCoverageSummary,
    CoverageStatus,
)
from signate_drive_rag.answer_evaluation.loader import (
    AnswerEvaluationInputError,
    calculate_evaluation_file_sha256,
)
from signate_drive_rag.answer_evaluation.matcher import (
    normalize_answer,
    question_tags,
    split_enumeration,
)
from signate_drive_rag.answer_evaluation.models import ReferenceAnswer
from signate_drive_rag.retrieval.source_hints import (
    QuerySourceHints,
    extract_query_source_hints,
    match_source_path,
)

_NUMBER_PATTERN = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_NUMERIC_ANSWER_PATTERN = re.compile(
    r"^\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?:円|日|歳|年|年間|時間|ページ|章|件|人|%)?\s*[。.]?\s*$"
)
_METADATA_SIGNAL_KEYS = frozenset(
    {
        "auto_filter",
        "font_color_name",
        "heading_path",
        "highlight_color_name",
        "ocr_applied",
        "ocr_regions",
        "pivot_tables",
        "shape_fill_color_name",
        "sheet_name",
        "slide_number",
    }
)
_MAX_HITS = 5
_PREVIEW_CHARS = 240


@dataclass(frozen=True, slots=True)
class _Probe:
    reference: ReferenceAnswer
    tags: tuple[str, ...]
    elements: tuple[str, ...]
    numeric_value: Decimal | None
    source_hints: QuerySourceHints


@dataclass(slots=True)
class _ProbeState:
    probe: _Probe
    maximum_document_coverage: float = 0.0
    maximum_chunk_coverage: float = 0.0
    corpus_matches: set[str] = field(default_factory=set)
    document_hits: list[CorpusCoverageHit] = field(default_factory=list)
    chunk_hits: list[CorpusCoverageHit] = field(default_factory=list)
    metadata_signals: set[str] = field(default_factory=set)
    matched_metadata_signals: set[str] = field(default_factory=set)
    visual_relation_matches: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _DocumentProbeState:
    matches: set[str] = field(default_factory=set)
    best_coverage: float = 0.0
    best_locator: str | None = None
    best_unit_type: str = "document"
    best_preview: str = ""


class CorpusCoverageService:
    """valid正解を評価専用に使い、コーパスへの保存状況を監査する。"""

    def audit(
        self,
        references: tuple[ReferenceAnswer, ...],
        *,
        documents_path: Path,
        chunks_path: Path,
        references_path: Path,
    ) -> CorpusCoverageResult:
        """抽出単位と検索チャンクを逐次走査し、質問別の保存範囲を返す。"""
        _validate_jsonl_file(documents_path)
        _validate_jsonl_file(chunks_path)
        states = [_ProbeState(_build_probe(reference)) for reference in references]
        _scan_documents(documents_path, states)
        _scan_chunks(chunks_path, states)
        items = tuple(_build_item(state) for state in states)
        status_counts = Counter(item.status for item in items)
        capability_counts = Counter(
            item.recommended_capability for item in items if item.recommended_capability is not None
        )
        metadata_counts = Counter(signal for item in items for signal in item.metadata_signals)
        return CorpusCoverageResult(
            items=items,
            summary=CorpusCoverageSummary(
                question_count=len(items),
                direct_chunk_count=status_counts["direct_chunk"],
                same_document_count=status_counts["same_document"],
                distributed_documents_count=status_counts["distributed_documents"],
                partial_evidence_count=status_counts["partial_evidence"],
                derivation_required_count=status_counts["derivation_required"],
                visual_relation_required_count=status_counts["visual_relation_required"],
                not_found_count=status_counts["not_found"],
                source_aligned_direct_count=sum(item.source_aligned_direct_hit for item in items),
                by_status=dict(sorted(status_counts.items())),
                by_recommended_capability=dict(sorted(capability_counts.items())),
                references_sha256=calculate_evaluation_file_sha256(references_path),
                documents_sha256=calculate_evaluation_file_sha256(documents_path),
                chunks_sha256=calculate_evaluation_file_sha256(chunks_path),
                metadata_signal_counts=dict(sorted(metadata_counts.items())),
            ),
            settings={
                "schema_version": 1,
                "maximum_hits_per_stage": _MAX_HITS,
                "text_preview_characters": _PREVIEW_CHARS,
            },
        )


def _build_probe(reference: ReferenceAnswer) -> _Probe:
    elements = split_enumeration(reference.answer)
    numeric_value = _single_numeric_value(reference.answer)
    if numeric_value is not None:
        elements = (str(numeric_value),)
    elif len(elements) <= 1:
        elements = (normalize_answer(reference.answer),)
    return _Probe(
        reference=reference,
        tags=question_tags(reference.question, reference.answer),
        elements=elements,
        numeric_value=numeric_value,
        source_hints=extract_query_source_hints(reference.question),
    )


def _scan_documents(path: Path, states: list[_ProbeState]) -> None:
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            record = _json_object(line, path, line_number)
            source = _mapping_field(record, "source", path, line_number)
            relative_path = _string_field(source, "relative_path", path, line_number)
            parser_name = _string_field(record, "parser_name", path, line_number)
            units = _list_field(record, "units", path, line_number)
            document_states = [_DocumentProbeState() for _state in states]
            path_scores = [
                match_source_path(state.probe.source_hints, relative_path).score for state in states
            ]
            for unit_index, unit_value in enumerate(units):
                unit = _mapping_value(unit_value, path, line_number, f"units[{unit_index}]")
                text = _string_field(unit, "text", path, line_number)
                locator = _optional_string_field(unit, "locator", path, line_number)
                unit_type = _string_field(unit, "unit_type", path, line_number)
                metadata = _mapping_field(unit, "metadata", path, line_number)
                normalized_text = normalize_answer(text)
                numbers = (
                    _numbers(text)
                    if any(state.probe.numeric_value is not None for state in states)
                    else set()
                )
                for state_index, state in enumerate(states):
                    document_state = document_states[state_index]
                    matches = _matches(state.probe, normalized_text, numbers)
                    document_state.matches.update(matches)
                    if matches:
                        state.matched_metadata_signals.update(_metadata_signals(metadata))
                        state.visual_relation_matches.update(_styled_matches(state.probe, metadata))
                    coverage = len(matches) / len(state.probe.elements)
                    if coverage > document_state.best_coverage:
                        document_state.best_coverage = coverage
                        document_state.best_locator = locator
                        document_state.best_unit_type = unit_type
                        document_state.best_preview = _preview(text, state.probe, matches)
                    if path_scores[state_index] > 0:
                        state.metadata_signals.update(_metadata_signals(metadata))
            for state_index, state in enumerate(states):
                document_state = document_states[state_index]
                coverage = len(document_state.matches) / len(state.probe.elements)
                state.maximum_document_coverage = max(
                    state.maximum_document_coverage,
                    coverage,
                )
                state.corpus_matches.update(document_state.matches)
                if coverage > 0:
                    _add_hit(
                        state.document_hits,
                        CorpusCoverageHit(
                            relative_path=relative_path,
                            locator=document_state.best_locator,
                            parser_name=parser_name,
                            unit_type=document_state.best_unit_type,
                            coverage=coverage,
                            path_match_score=path_scores[state_index],
                            matched_elements=tuple(sorted(document_state.matches)),
                            text_preview=document_state.best_preview,
                        ),
                    )


def _scan_chunks(path: Path, states: list[_ProbeState]) -> None:
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            record = _json_object(line, path, line_number)
            text = _string_field(record, "text", path, line_number)
            relative_path = _string_field(record, "relative_path", path, line_number)
            normalized_text = normalize_answer(text)
            numbers = (
                _numbers(text)
                if any(state.probe.numeric_value is not None for state in states)
                else set()
            )
            for state in states:
                matches = _matches(state.probe, normalized_text, numbers)
                coverage = len(matches) / len(state.probe.elements)
                state.maximum_chunk_coverage = max(state.maximum_chunk_coverage, coverage)
                if coverage == 0:
                    continue
                _add_hit(
                    state.chunk_hits,
                    CorpusCoverageHit(
                        relative_path=relative_path,
                        locator=_optional_string_field(record, "locator", path, line_number),
                        parser_name=_string_field(record, "parser_name", path, line_number),
                        unit_type=_string_field(record, "unit_type", path, line_number),
                        coverage=coverage,
                        path_match_score=match_source_path(
                            state.probe.source_hints,
                            relative_path,
                        ).score,
                        matched_elements=tuple(sorted(matches)),
                        text_preview=_preview(text, state.probe, matches),
                    ),
                )


def _build_item(state: _ProbeState) -> CorpusCoverageItem:
    corpus_coverage = len(state.corpus_matches) / len(state.probe.elements)
    status = _coverage_status(state, corpus_coverage)
    capability = _recommended_capability(state.probe, status)
    source_aligned = any(
        hit.coverage == 1.0 and hit.path_match_score > 0
        for hit in (*state.chunk_hits, *state.document_hits)
    )
    return CorpusCoverageItem(
        index=state.probe.reference.index,
        question=state.probe.reference.question,
        reference_answer=state.probe.reference.answer,
        question_tags=state.probe.tags,
        status=status,
        recommended_capability=capability,
        maximum_document_coverage=state.maximum_document_coverage,
        maximum_chunk_coverage=state.maximum_chunk_coverage,
        corpus_coverage=corpus_coverage,
        source_aligned_direct_hit=source_aligned,
        metadata_signals=tuple(sorted(state.metadata_signals | state.matched_metadata_signals)),
        document_hits=tuple(state.document_hits),
        chunk_hits=tuple(state.chunk_hits),
    )


def _coverage_status(state: _ProbeState, corpus_coverage: float) -> CoverageStatus:
    if "visual" in state.probe.tags and not _has_visual_relation_metadata(state):
        return "visual_relation_required"
    if "calculation" in state.probe.tags or "multi_source" in state.probe.tags:
        return "derivation_required"
    if _requires_absence_derivation(state.probe):
        return "derivation_required"
    if state.maximum_chunk_coverage == 1.0:
        return "direct_chunk"
    if state.maximum_document_coverage == 1.0:
        return "same_document"
    if corpus_coverage == 1.0 and len(state.probe.elements) > 1:
        return "distributed_documents"
    if corpus_coverage > 0:
        return "partial_evidence"
    return "not_found"


def _has_visual_relation_metadata(state: _ProbeState) -> bool:
    question = state.probe.reference.question
    style_question = any(
        marker in question for marker in ("マーカー", "ハイライト", "赤で", "黄色")
    )
    style_signals = {
        "font_color_name",
        "highlight_color_name",
        "shape_fill_color_name",
    }
    if not style_question or not state.matched_metadata_signals.intersection(style_signals):
        return False
    return len(state.visual_relation_matches) == len(state.probe.elements)


def _recommended_capability(
    probe: _Probe,
    status: CoverageStatus,
) -> str | None:
    tags = probe.tags
    if status in {"direct_chunk", "same_document"}:
        return None
    if status == "visual_relation_required":
        return "visual_relation_extraction"
    if "multi_source" in tags:
        return "cross_document_operation"
    if _requires_absence_derivation(probe):
        return "set_membership_operation"
    if status == "derivation_required":
        return "deterministic_calculation"
    if status == "distributed_documents":
        return "cross_document_join"
    if status == "partial_evidence":
        return "relation_preserving_extraction"
    return "parser_coverage_review"


def _matches(probe: _Probe, normalized_text: str, numbers: set[Decimal]) -> set[str]:
    if probe.numeric_value is not None:
        return {probe.elements[0]} if probe.numeric_value in numbers else set()
    return {element for element in probe.elements if element in normalized_text}


def _numbers(text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for raw_number in _NUMBER_PATTERN.findall(unicodedata.normalize("NFKC", text)):
        try:
            values.add(Decimal(raw_number.replace(",", "")))
        except InvalidOperation:
            continue
    return values


def _single_numeric_value(answer: str) -> Decimal | None:
    match = _NUMERIC_ANSWER_PATTERN.fullmatch(unicodedata.normalize("NFKC", answer))
    if match is None:
        return None
    try:
        return Decimal(match.group(1).replace(",", ""))
    except InvalidOperation:
        return None


def _metadata_signals(metadata: dict[str, Any]) -> set[str]:
    signals: set[str] = set()
    pending: list[object] = [metadata]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            for key, nested_value in value.items():
                if key in _METADATA_SIGNAL_KEYS and nested_value not in (None, "", [], {}):
                    signals.add(key)
                if isinstance(nested_value, (dict, list)):
                    pending.append(nested_value)
        elif isinstance(value, list):
            pending.extend(value)
    return signals


def _styled_matches(probe: _Probe, metadata: dict[str, Any]) -> set[str]:
    value = metadata.get("styled_text")
    if not isinstance(value, list):
        return set()
    matches: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        has_style = any(
            item.get(key) not in (None, "")
            for key in (
                "font_color_name",
                "font_color",
                "highlight_color_name",
                "highlight_color",
            )
        )
        if isinstance(text, str) and has_style:
            matches.update(_matches(probe, normalize_answer(text), _numbers(text)))
    return matches


def _requires_absence_derivation(probe: _Probe) -> bool:
    return any(marker in probe.reference.question for marker in ("アサイン", "割り当て")) and any(
        marker in probe.reference.answer for marker in ("されていない", "なし", "該当なし")
    )


def _add_hit(hits: list[CorpusCoverageHit], hit: CorpusCoverageHit) -> None:
    hits.append(hit)
    hits.sort(
        key=lambda item: (
            -item.coverage,
            -item.path_match_score,
            item.relative_path.casefold(),
            item.locator or "",
        )
    )
    del hits[_MAX_HITS:]


def _preview(text: str, probe: _Probe, matches: set[str]) -> str:
    normalized_lines = " ".join(line.strip() for line in text.splitlines() if line.strip())
    if len(normalized_lines) <= _PREVIEW_CHARS:
        return normalized_lines
    normalized_text = normalize_answer(normalized_lines)
    first_match = next(iter(sorted(matches)), "")
    position = normalized_text.find(first_match) if first_match else 0
    approximate_position = max(0, min(len(normalized_lines), position))
    start = max(0, approximate_position - (_PREVIEW_CHARS // 3))
    return normalized_lines[start : start + _PREVIEW_CHARS]


def _validate_jsonl_file(path: Path) -> None:
    if not path.exists():
        raise AnswerEvaluationInputError(f"入力ファイルが存在しません: {path}")
    if not path.is_file():
        raise AnswerEvaluationInputError(f"入力パスがファイルではありません: {path}")


def _json_object(line: str, path: Path, line_number: int) -> dict[str, Any]:
    if line.strip() == "":
        raise AnswerEvaluationInputError(f"{path}:{line_number}: 空行は使用できません。")
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: JSONとして不正です: {error.msg}"
        ) from error
    return _mapping_value(value, path, line_number, "<root>")


def _mapping_field(
    record: dict[str, Any],
    key: str,
    path: Path,
    line_number: int,
) -> dict[str, Any]:
    return _mapping_value(record.get(key), path, line_number, key)


def _mapping_value(value: object, path: Path, line_number: int, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AnswerEvaluationInputError(f"{path}:{line_number}: {key}はobjectが必要です。")
    return cast(dict[str, Any], value)


def _list_field(
    record: dict[str, Any],
    key: str,
    path: Path,
    line_number: int,
) -> list[Any]:
    value = record.get(key)
    if not isinstance(value, list):
        raise AnswerEvaluationInputError(f"{path}:{line_number}: {key}はarrayが必要です。")
    return value


def _string_field(
    record: dict[str, Any],
    key: str,
    path: Path,
    line_number: int,
) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise AnswerEvaluationInputError(f"{path}:{line_number}: {key}は文字列が必要です。")
    return value


def _optional_string_field(
    record: dict[str, Any],
    key: str,
    path: Path,
    line_number: int,
) -> str | None:
    value = record.get(key)
    if value is not None and not isinstance(value, str):
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: {key}は文字列またはnullが必要です。"
        )
    return value
