"""提出回答の決定的な比較テスト。"""

import pytest

from signate_drive_rag.answer_evaluation import (
    compare_answers,
    is_missing_answer,
    question_tags,
    reference_coverage,
)


def test_compare_answers_accepts_normalized_text_and_numeric_suffix() -> None:
    """空白・末尾句点・数値接尾辞だけの差を完全一致として扱う。"""
    assert compare_answers("渡辺 遥", "渡辺遥。").status == "exact"
    assert compare_answers("5", "5ページ").status == "exact"
    assert compare_answers("-1", "1").status == "mismatch"


def test_compare_answers_requires_all_enumeration_elements() -> None:
    """列挙は順序に依存せず、全要素が揃った場合だけ完全一致とする。"""
    assert compare_answers("hr、weekday、temp", "temp、hr、weekday").status == "exact"
    partial = compare_answers("hr、weekday、temp", "hr、temp")

    assert partial.status == "partial"
    assert partial.matched_elements == ("hr", "temp")


@pytest.mark.parametrize(
    "answer",
    ["", "わかりません。", "提供された資料からは確認できません"],
)
def test_is_missing_answer_detects_abstention(answer: str) -> None:
    """空回答と代表的な棄権表現をMissingとして検出する。"""
    assert is_missing_answer(answer)
    assert compare_answers("正解", answer).status == "missing"


def test_reference_coverage_measures_enumeration_elements() -> None:
    """正解列挙のうち選択根拠へ現れた要素割合を返す。"""
    coverage = reference_coverage(
        "hr、weekday、weathersit、temp",
        "時間帯(hr)、曜日(weekday)、気温(temp)",
    )

    assert coverage == 0.75


def test_question_tags_do_not_treat_enumeration_as_multi_source() -> None:
    """列挙は複数原本の参照を意味しないため別の改善単位として分類する。"""
    tags = question_tags(
        "グラフで平均が最も低い項目をすべて挙げてください。",
        "A、B",
    )

    assert tags == ("calculation", "enumeration", "visual")
