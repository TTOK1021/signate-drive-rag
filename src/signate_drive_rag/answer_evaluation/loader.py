"""提出回答評価の入力ファイルを読み込む。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from signate_drive_rag.answer_evaluation.models import (
    AuditContext,
    PredictionAnswer,
    ReferenceAnswer,
    SubmissionAudit,
)
from signate_drive_rag.domain.extracted_document import JsonValue


class AnswerEvaluationInputError(ValueError):
    """提出回答評価の入力が不正な場合の例外。"""


def calculate_evaluation_file_sha256(path: Path) -> str:
    """評価入力ファイルのSHA-256を返す。"""
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_reference_answers(path: Path) -> tuple[ReferenceAnswer, ...]:
    """index・question・answer列を持つvalid正解CSVを読み込む。"""
    _validate_file(path)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            _validate_reference_headers(reader.fieldnames, path)
            references = _read_reference_rows(reader, path)
    except UnicodeDecodeError as error:
        raise AnswerEvaluationInputError(f"正解CSVをUTF-8として読み込めません: {path}") from error
    except csv.Error as error:
        raise AnswerEvaluationInputError(f"正解CSVの形式が不正です: {path}: {error}") from error
    if not references:
        raise AnswerEvaluationInputError(f"正解CSVに回答がありません: {path}")
    return tuple(sorted(references, key=lambda item: item.index))


def load_prediction_answers(path: Path) -> tuple[PredictionAnswer, ...]:
    """ヘッダーなし2列の提出CSVを読み込む。"""
    _validate_file(path)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            predictions = _read_prediction_rows(csv.reader(input_file), path)
    except UnicodeDecodeError as error:
        raise AnswerEvaluationInputError(f"提出CSVをUTF-8として読み込めません: {path}") from error
    except csv.Error as error:
        raise AnswerEvaluationInputError(f"提出CSVの形式が不正です: {path}: {error}") from error
    if not predictions:
        raise AnswerEvaluationInputError(f"提出CSVに回答がありません: {path}")
    return tuple(sorted(predictions, key=lambda item: item.index))


def load_submission_audits(path: Path) -> tuple[SubmissionAudit, ...]:
    """submitが生成したanswers.jsonlを読み込む。"""
    _validate_file(path)
    audits: list[SubmissionAudit] = []
    seen_indexes: set[int] = set()
    try:
        with path.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if line.strip() == "":
                    continue
                record = _json_object(line, path, line_number)
                audit = _submission_audit(record, path, line_number)
                if audit.index in seen_indexes:
                    raise AnswerEvaluationInputError(
                        f"{path}:{line_number}: indexが重複しています: {audit.index}"
                    )
                seen_indexes.add(audit.index)
                audits.append(audit)
    except UnicodeDecodeError as error:
        raise AnswerEvaluationInputError(f"監査JSONLをUTF-8として読み込めません: {path}") from error
    if not audits:
        raise AnswerEvaluationInputError(f"監査JSONLに回答がありません: {path}")
    return tuple(sorted(audits, key=lambda item: item.index))


def _read_reference_rows(
    reader: csv.DictReader[str],
    path: Path,
) -> list[ReferenceAnswer]:
    references: list[ReferenceAnswer] = []
    seen_indexes: set[int] = set()
    for line_number, row in enumerate(reader, start=2):
        if None in row:
            raise AnswerEvaluationInputError(f"{path}:{line_number}: 列数が一致しません。")
        index = _parse_index(row.get("index"), path, line_number)
        if index in seen_indexes:
            raise AnswerEvaluationInputError(
                f"{path}:{line_number}: indexが重複しています: {index}"
            )
        question = _non_blank_text(row.get("question"), path, line_number, "question")
        answer = _non_blank_text(row.get("answer"), path, line_number, "answer")
        seen_indexes.add(index)
        references.append(ReferenceAnswer(index=index, question=question, answer=answer))
    return references


def _read_prediction_rows(
    reader: Iterable[list[str]],
    path: Path,
) -> list[PredictionAnswer]:
    predictions: list[PredictionAnswer] = []
    seen_indexes: set[int] = set()
    for line_number, row in enumerate(reader, start=1):
        if len(row) != 2:
            raise AnswerEvaluationInputError(
                f"{path}:{line_number}: 提出CSVはindexとanswerの2列である必要があります。"
            )
        index = _parse_index(row[0], path, line_number)
        if index in seen_indexes:
            raise AnswerEvaluationInputError(
                f"{path}:{line_number}: indexが重複しています: {index}"
            )
        answer = _non_blank_text(row[1], path, line_number, "answer")
        seen_indexes.add(index)
        predictions.append(PredictionAnswer(index=index, answer=answer))
    return predictions


def _submission_audit(
    record: Mapping[str, Any],
    path: Path,
    line_number: int,
) -> SubmissionAudit:
    index = _integer_field(record, "index", path, line_number)
    question = _string_field(record, "question", path, line_number)
    answer = _string_field(record, "answer", path, line_number)
    used_fallback = _boolean_field(record, "used_fallback", path, line_number)
    evidence = _optional_mapping(record.get("evidence_assessment"), path, line_number)
    verification = _optional_mapping(record.get("answer_verification"), path, line_number)
    generation = _optional_mapping(record.get("generation"), path, line_number)
    contexts_value = record.get("selected_contexts", [])
    if not isinstance(contexts_value, list):
        raise _audit_field_error(path, line_number, "selected_contexts", "配列")
    contexts = tuple(
        _audit_context(context, path, line_number, index_in_record)
        for index_in_record, context in enumerate(contexts_value)
    )
    issues_value = generation.get("issues", []) if generation is not None else []
    if not isinstance(issues_value, list):
        raise _audit_field_error(path, line_number, "generation.issues", "配列")
    issue_types = tuple(
        _issue_type(issue, path, line_number, issue_index)
        for issue_index, issue in enumerate(issues_value)
    )
    return SubmissionAudit(
        index=index,
        question=question,
        answer=answer,
        used_fallback=used_fallback,
        confidence_level=_optional_string(evidence, "confidence_level", path, line_number),
        evidence_stage=_optional_string(evidence, "stage", path, line_number),
        candidate_answer=_optional_string(evidence, "candidate_answer", path, line_number),
        verification_verdict=_optional_string(
            verification,
            "verdict",
            path,
            line_number,
        ),
        verification_succeeded=_optional_boolean(
            verification,
            "succeeded",
            path,
            line_number,
        ),
        verification_reason=_optional_string(
            verification,
            "reason",
            path,
            line_number,
        ),
        selected_contexts=contexts,
        issue_types=issue_types,
        evidence_completeness_score=_optional_number(
            evidence,
            "completeness_score",
            path,
            line_number,
        ),
        evidence_completeness_signals=_optional_string_tuple(
            evidence,
            "completeness_signals",
            path,
            line_number,
        ),
    )


def _audit_context(
    value: object,
    path: Path,
    line_number: int,
    context_index: int,
) -> AuditContext:
    if not isinstance(value, Mapping):
        raise _audit_field_error(
            path,
            line_number,
            f"selected_contexts[{context_index}]",
            "オブジェクト",
        )
    locator = value.get("locator")
    if locator is not None and not isinstance(locator, str):
        raise _audit_field_error(
            path,
            line_number,
            f"selected_contexts[{context_index}].locator",
            "文字列またはnull",
        )
    return AuditContext(
        source_id=_optional_string(value, "source_id", path, line_number),
        rank=_optional_integer(value, "rank", path, line_number),
        chunk_id=_optional_string(value, "chunk_id", path, line_number),
        relative_path=_string_field(
            value,
            "relative_path",
            path,
            line_number,
        ),
        locator=locator,
        parser_name=_optional_string(value, "parser_name", path, line_number),
        unit_type=_optional_string(value, "unit_type", path, line_number),
        retrieval_score=_optional_number(value, "retrieval_score", path, line_number),
        channel_ranks=_channel_ranks(value, path, line_number, context_index),
        heading_path=_heading_path(value, path, line_number, context_index),
        text=_string_field(value, "text", path, line_number),
        metadata=_context_metadata(value, path, line_number, context_index),
    )


def _issue_type(
    value: object,
    path: Path,
    line_number: int,
    issue_index: int,
) -> str:
    if not isinstance(value, Mapping):
        raise _audit_field_error(
            path,
            line_number,
            f"generation.issues[{issue_index}]",
            "オブジェクト",
        )
    return _string_field(value, "issue_type", path, line_number)


def _validate_reference_headers(fieldnames: Sequence[str] | None, path: Path) -> None:
    if fieldnames is None:
        raise AnswerEvaluationInputError(f"正解CSVにヘッダーがありません: {path}")
    for required in ("index", "question", "answer"):
        if fieldnames.count(required) != 1:
            raise AnswerEvaluationInputError(f"正解CSVには{required}列が1つ必要です: {path}")


def _validate_file(path: Path) -> None:
    if not path.exists():
        raise AnswerEvaluationInputError(f"評価入力が存在しません: {path}")
    if not path.is_file():
        raise AnswerEvaluationInputError(f"評価入力がファイルではありません: {path}")


def _parse_index(
    value: str | None,
    path: Path,
    line_number: int,
) -> int:
    if value is None or value.strip() == "":
        raise AnswerEvaluationInputError(f"{path}:{line_number}: indexが空です。")
    try:
        index = int(value)
    except ValueError as error:
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: indexは整数である必要があります: {value}"
        ) from error
    if index < 0:
        raise AnswerEvaluationInputError(f"{path}:{line_number}: indexは0以上が必要です。")
    return index


def _non_blank_text(
    value: str | None,
    path: Path,
    line_number: int,
    field_name: str,
) -> str:
    if value is None or value.strip() == "":
        raise AnswerEvaluationInputError(f"{path}:{line_number}: {field_name}が空です。")
    return value.strip()


def _json_object(line: str, path: Path, line_number: int) -> Mapping[str, Any]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: 有効なJSONではありません。"
        ) from error
    if not isinstance(value, Mapping):
        raise AnswerEvaluationInputError(
            f"{path}:{line_number}: JSONオブジェクトである必要があります。"
        )
    return value


def _integer_field(
    record: Mapping[str, Any],
    field_name: str,
    path: Path,
    line_number: int,
) -> int:
    value = record.get(field_name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise _audit_field_error(path, line_number, field_name, "0以上の整数")
    return value


def _string_field(
    record: Mapping[str, Any],
    field_name: str,
    path: Path,
    line_number: int,
) -> str:
    value = record.get(field_name)
    if not isinstance(value, str):
        raise _audit_field_error(path, line_number, field_name, "文字列")
    return value


def _boolean_field(
    record: Mapping[str, Any],
    field_name: str,
    path: Path,
    line_number: int,
) -> bool:
    value = record.get(field_name)
    if not isinstance(value, bool):
        raise _audit_field_error(path, line_number, field_name, "真偽値")
    return value


def _optional_mapping(
    value: object,
    path: Path,
    line_number: int,
) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise _audit_field_error(path, line_number, "監査情報", "オブジェクトまたはnull")
    return value


def _optional_string(
    record: Mapping[str, Any] | None,
    field_name: str,
    path: Path,
    line_number: int,
) -> str | None:
    if record is None:
        return None
    value = record.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _audit_field_error(path, line_number, field_name, "文字列またはnull")
    return value


def _optional_boolean(
    record: Mapping[str, Any] | None,
    field_name: str,
    path: Path,
    line_number: int,
) -> bool | None:
    if record is None:
        return None
    value = record.get(field_name)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise _audit_field_error(path, line_number, field_name, "真偽値またはnull")
    return value


def _optional_integer(
    record: Mapping[str, Any] | None,
    field_name: str,
    path: Path,
    line_number: int,
) -> int | None:
    if record is None:
        return None
    value = record.get(field_name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _audit_field_error(path, line_number, field_name, "整数またはnull")
    return value


def _optional_number(
    record: Mapping[str, Any] | None,
    field_name: str,
    path: Path,
    line_number: int,
) -> float | None:
    if record is None:
        return None
    value = record.get(field_name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _audit_field_error(path, line_number, field_name, "数値またはnull")
    return float(value)


def _optional_string_tuple(
    record: Mapping[str, Any] | None,
    field_name: str,
    path: Path,
    line_number: int,
) -> tuple[str, ...]:
    if record is None:
        return ()
    value = record.get(field_name, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise _audit_field_error(path, line_number, field_name, "文字列配列")
    return tuple(value)


def _channel_ranks(
    context: Mapping[str, Any],
    path: Path,
    line_number: int,
    context_index: int,
) -> tuple[tuple[str, int], ...]:
    value = context.get("channel_ranks", {})
    if not isinstance(value, Mapping):
        raise _audit_field_error(
            path,
            line_number,
            f"selected_contexts[{context_index}].channel_ranks",
            "オブジェクト",
        )
    ranks: list[tuple[str, int]] = []
    for channel, rank in value.items():
        if not isinstance(channel, str) or isinstance(rank, bool) or not isinstance(rank, int):
            raise _audit_field_error(
                path,
                line_number,
                f"selected_contexts[{context_index}].channel_ranks",
                "文字列キーと整数値のオブジェクト",
            )
        ranks.append((channel, rank))
    return tuple(sorted(ranks))


def _heading_path(
    context: Mapping[str, Any],
    path: Path,
    line_number: int,
    context_index: int,
) -> tuple[str, ...]:
    metadata = context.get("metadata")
    if metadata is None:
        return ()
    if not isinstance(metadata, Mapping):
        raise _audit_field_error(
            path,
            line_number,
            f"selected_contexts[{context_index}].metadata",
            "オブジェクト",
        )
    value = metadata.get("heading_path", [])
    if not isinstance(value, list) or any(not isinstance(heading, str) for heading in value):
        raise _audit_field_error(
            path,
            line_number,
            f"selected_contexts[{context_index}].metadata.heading_path",
            "文字列配列",
        )
    return tuple(value)


def _context_metadata(
    context: Mapping[str, Any],
    path: Path,
    line_number: int,
    context_index: int,
) -> dict[str, JsonValue]:
    value = context.get("metadata", {})
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise _audit_field_error(
            path,
            line_number,
            f"selected_contexts[{context_index}].metadata",
            "文字列キーのオブジェクト",
        )
    return cast(dict[str, JsonValue], dict(value))


def _audit_field_error(
    path: Path,
    line_number: int,
    field_name: str,
    expected: str,
) -> AnswerEvaluationInputError:
    return AnswerEvaluationInputError(
        f"{path}:{line_number}: {field_name}は{expected}である必要があります。"
    )
