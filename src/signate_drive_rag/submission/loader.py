"""コンペ質問CSVを読み込む処理。"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from pathlib import Path

from signate_drive_rag.submission.models import CompetitionQuestion


class SubmissionInputError(ValueError):
    """コンペ質問CSVが不正な場合の例外。"""


def calculate_questions_sha256(path: Path) -> str:
    """質問CSV全体のSHA-256を計算する。"""
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_competition_questions(path: Path) -> tuple[CompetitionQuestion, ...]:
    """質問CSVのindexとquestionだけを読み込む。"""
    if not path.exists():
        raise SubmissionInputError(f"質問CSVが存在しません: {path}")
    if not path.is_file():
        raise SubmissionInputError(f"質問CSVへのパスがファイルではありません: {path}")

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            _validate_headers(reader.fieldnames, path)
            questions = _read_rows(reader, path)
    except UnicodeDecodeError as error:
        raise SubmissionInputError(f"質問CSVをUTF-8として読み込めません: {path}") from error
    except csv.Error as error:
        raise SubmissionInputError(f"質問CSVの形式が不正です: {path}: {error}") from error

    if not questions:
        raise SubmissionInputError(f"質問CSVに質問がありません: {path}")
    return tuple(sorted(questions, key=lambda question: question.index))


def _validate_headers(fieldnames: Sequence[str] | None, path: Path) -> None:
    if fieldnames is None:
        raise SubmissionInputError(f"質問CSVにヘッダーがありません: {path}")
    for required_name in ("index", "question"):
        if fieldnames.count(required_name) != 1:
            raise SubmissionInputError(f"質問CSVには{required_name}列が1つ必要です: {path}")


def _read_rows(
    reader: csv.DictReader[str],
    path: Path,
) -> list[CompetitionQuestion]:
    questions: list[CompetitionQuestion] = []
    seen_indexes: set[int] = set()
    for line_number, row in enumerate(reader, start=2):
        if None in row:
            raise SubmissionInputError(f"{path}:{line_number}: 列数がヘッダーと一致しません。")
        index = _parse_index(row.get("index"), path, line_number)
        if index in seen_indexes:
            raise SubmissionInputError(f"{path}:{line_number}: indexが重複しています: {index}")
        question = row.get("question")
        if question is None or question.strip() == "":
            raise SubmissionInputError(f"{path}:{line_number}: questionが空です。")
        seen_indexes.add(index)
        questions.append(CompetitionQuestion(index=index, question=question.strip()))
    return questions


def _parse_index(value: str | None, path: Path, line_number: int) -> int:
    if value is None or value.strip() == "":
        raise SubmissionInputError(f"{path}:{line_number}: indexが空です。")
    try:
        index = int(value)
    except ValueError as error:
        raise SubmissionInputError(
            f"{path}:{line_number}: indexは整数である必要があります: {value}"
        ) from error
    if index < 0:
        raise SubmissionInputError(f"{path}:{line_number}: indexは0以上である必要があります。")
    return index
