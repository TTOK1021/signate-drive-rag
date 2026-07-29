"""コンペ提出回答サービスのテスト。"""

from typing import Any

from signate_drive_rag.generation import GenerationConfig
from signate_drive_rag.rag import RagContextConfig
from signate_drive_rag.submission import (
    CompetitionAnswerFormatter,
    CompetitionQuestion,
    SubmissionService,
)


def test_submission_service_continues_after_one_generation_failure(
    rag_runtime_factory: Any,
) -> None:
    """1問の生成失敗を記録し、残りの質問処理を継続する。"""
    runtime = rag_runtime_factory(fail_first=True)
    service = SubmissionService(
        runtime.service,
        CompetitionAnswerFormatter(max_tokens=1000),
    )

    result = service.generate(
        (
            CompetitionQuestion(index=1, question="最初の質問"),
            CompetitionQuestion(index=2, question="次の質問"),
        ),
        top_k=10,
        context_config=RagContextConfig(context_token_budget=1000),
        generation_config=GenerationConfig(max_tokens=100),
    )

    assert [item.index for item in result.items] == [1, 2]
    assert result.items[0].answer == "わかりません。"
    assert result.items[0].error_type == "GenerationFailed"
    assert result.items[1].answer == "契約金額は100万円です"
    assert result.items[1].error_type is None
    assert result.summary.question_count == 2
    assert result.summary.generation_succeeded_count == 1
    assert result.summary.generation_failed_count == 1
    assert result.summary.fallback_answer_count == 1
    assert result.summary.low_confidence_abstention_count == 0
    assert result.summary.answer_verification_attempt_count == 1
    assert result.summary.answer_verification_revised_count == 0
