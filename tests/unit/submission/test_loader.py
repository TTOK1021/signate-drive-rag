"""コンペ質問CSV読込のテスト。"""

from pathlib import Path

import pytest

from signate_drive_rag.submission import (
    SubmissionInputError,
    load_competition_questions,
)


def test_load_competition_questions_uses_only_index_and_question_columns(
    tmp_path: Path,
) -> None:
    """正解列を回答生成入力へ取り込まず、index順に質問を返す。"""
    questions_path = tmp_path / "questions_valid.csv"
    questions_path.write_text(
        "index,question,answer\n2,三つ目の質問,秘密の正解3\n0,最初の質問,秘密の正解1\n",
        encoding="utf-8",
    )

    questions = load_competition_questions(questions_path)

    assert [(question.index, question.question) for question in questions] == [
        (0, "最初の質問"),
        (2, "三つ目の質問"),
    ]
    assert all(not hasattr(question, "answer") for question in questions)


def test_load_competition_questions_rejects_duplicate_indexes(tmp_path: Path) -> None:
    """提出行を一意に対応付けられない重複indexを拒否する。"""
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text(
        "index,question\n0,質問1\n0,質問2\n",
        encoding="utf-8",
    )

    with pytest.raises(SubmissionInputError, match="indexが重複"):
        load_competition_questions(questions_path)


def test_load_competition_questions_rejects_missing_required_columns(
    tmp_path: Path,
) -> None:
    """コンペ質問形式に必要な列がないCSVを拒否する。"""
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text("id,text\n0,質問\n", encoding="utf-8")

    with pytest.raises(SubmissionInputError, match="index列"):
        load_competition_questions(questions_path)
