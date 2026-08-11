"""質問タイプ分類のテスト。"""

import pytest

from signate_drive_rag.rag.question_analysis import classify_question


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("売上の平均を計算してください", "structured_calculation"),
        ("条件に一致するタスクIDをすべて挙げてください", "structured_lookup"),
        ("対象事項の章番号を答えてください", "structural_location"),
        ("黄色のハイライトを抜き出してください", "visual_style"),
        ("関数の条件を教えてください", "code_analysis"),
        ("全案件を比較してください", "multi_document"),
        ("担当者をすべて挙げてください", "enumeration"),
        ("契約開始日を答えてください", "direct_extraction"),
    ],
)
def test_classify_question_returns_processing_capability(
    query: str,
    expected: str,
) -> None:
    """質問の固有名詞ではなく必要な処理能力で分類する。"""
    assert classify_question(query) == expected
