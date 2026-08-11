"""根拠信頼度の決定的な検証規則テスト。"""

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.rag import (
    EvidenceConfidenceEvaluator,
    RagContext,
    RagEvidenceAssessment,
)


def make_context(
    text: str,
    *,
    relative_path: str = "資料/契約書.md",
    metadata: dict[str, JsonValue] | None = None,
) -> RagContext:
    """根拠信頼度テスト用のRAG文脈を作る。"""
    return RagContext(
        source_id="S1",
        rank=1,
        chunk_id="chunk-1",
        relative_path=relative_path,
        locator="page:14",
        unit_type="markdown_section",
        parser_name="markdown",
        retrieval_score=1.0,
        channel_ranks={},
        text=text,
        metadata=metadata or {},
        token_count=10,
    )


def previous_assessment() -> RagEvidenceAssessment:
    """回答検証前の中信頼状態を作る。"""
    return RagEvidenceAssessment(
        is_sufficient=False,
        confidence_level="medium",
        stage="answer_support",
        reason="検証待ち",
        required_hints=(),
        matched_hints=(),
        candidate_answer="候補",
    )


def test_evidence_confidence_allows_deterministic_table_calculation() -> None:
    """決定的集計結果がある計算質問は生成前に棄権しない。"""
    context = make_context(
        "Ageの平均: 35",
        metadata={"deterministic_operation": "filtered_average"},
    )

    assessment = EvidenceConfidenceEvaluator().assess_before_generation(
        "Ageの平均を計算してください",
        (context,),
    )

    assert assessment.is_sufficient


def test_evidence_confidence_allows_linked_version_comparison() -> None:
    """最新版とリンク済み旧版が揃う場合は変更前後の比較を許可する。"""
    latest = make_context("最新版", relative_path="案件/提案書.docx")
    old = make_context(
        "旧版",
        relative_path="案件/old/提案書.docx",
        metadata={"source_relation": "version_variant"},
    )

    assessment = EvidenceConfidenceEvaluator().assess_before_generation(
        "変更前と変更後を比較してください",
        (latest, old),
    )

    assert assessment.is_sufficient


def test_evidence_confidence_accepts_chapter_number_from_heading_hierarchy() -> None:
    """章番号が見出し階層に結び付く場合だけ短い数値回答を採用する。"""
    context = make_context(
        "本業務の対象データ、前提および制約",
        metadata={"heading_path": ["契約書", "3. 業務範囲"]},
    )

    assessment = EvidenceConfidenceEvaluator().assess_verified_answer(
        query="対象データが記載されている章番号を数字で答えてください",
        verdict="accept",
        answer="3",
        reason="見出しで確認",
        contexts=(context,),
        previous=previous_assessment(),
    )

    assert assessment.is_sufficient


def test_evidence_confidence_rejects_page_or_isolated_number_as_chapter() -> None:
    """本文の総章数やページ番号だけでは対象の章番号として採用しない。"""
    context = make_context(
        "契約書は全14章です。本業務の対象データ、前提および制約を定めます。",
        metadata={"page_number": 14, "heading_path": ["3. 業務範囲"]},
    )

    assessment = EvidenceConfidenceEvaluator().assess_verified_answer(
        query="対象データが記載されている章番号を数字で答えてください",
        verdict="accept",
        answer="14",
        reason="数値が本文にある",
        contexts=(context,),
        previous=previous_assessment(),
    )

    assert not assessment.is_sufficient
    assert assessment.reason == "章番号を見出し階層から確認できません。"
