"""根拠完全性スコアのテスト。"""

from signate_drive_rag.rag.evidence_completeness import (
    EvidenceCompletenessEvaluator,
    EvidenceSource,
)


def test_evidence_completeness_returns_one_for_deterministic_result() -> None:
    """決定的処理の回答は根拠完全性を最大として扱う。"""
    result = EvidenceCompletenessEvaluator().assess(
        query="条件に一致するIDを答えてください",
        answer="T01",
        sources=(
            EvidenceSource(
                relative_path="資料/計画.xlsx",
                text="最終回答: T01",
                metadata={"deterministic_operation": "categorical_table_lookup"},
            ),
        ),
        verification_verdict=None,
    )

    assert result.score == 1.0
    assert result.signal_names() == (
        "deterministic",
        "source_alignment",
        "answer_support",
        "question_evidence",
        "relation_co_location",
        "verification",
    )


def test_evidence_completeness_rewards_answer_and_question_in_same_source() -> None:
    """質問対象と回答が同じ根拠に含まれる場合は高いスコアにする。"""
    result = EvidenceCompletenessEvaluator().assess(
        query="契約書.mdの契約金額を答えてください",
        answer="100万円 [S1]",
        sources=(
            EvidenceSource(
                relative_path="資料/契約書.md",
                text="契約金額は100万円です。",
                metadata={},
            ),
        ),
        verification_verdict="accept",
    )

    assert result.score >= 0.8
    assert "source_alignment" in result.signal_names()
    assert "answer_support" in result.signal_names()


def test_evidence_completeness_penalizes_unrelated_answer() -> None:
    """回答値だけが根拠にあり質問対象との関係がない場合は低くする。"""
    result = EvidenceCompletenessEvaluator().assess(
        query="支払期限を答えてください",
        answer="100万円 [S1]",
        sources=(
            EvidenceSource(
                relative_path="資料/契約書.md",
                text="契約金額は100万円です。",
                metadata={},
            ),
        ),
        verification_verdict="accept",
    )

    assert result.score < 0.8
    assert "relation_co_location" not in result.signal_names()
