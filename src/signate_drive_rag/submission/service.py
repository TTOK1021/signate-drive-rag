"""既存RAGを使用してコンペ質問へ一括回答する。"""

import logging
import time
from collections.abc import Callable

from signate_drive_rag.generation import GenerationConfig
from signate_drive_rag.rag import RagAnswerService, RagContextConfig
from signate_drive_rag.submission.formatter import CompetitionAnswerFormatter
from signate_drive_rag.submission.models import (
    CompetitionQuestion,
    SubmissionItem,
    SubmissionResult,
    SubmissionSummary,
)

SubmissionProgressCallback = Callable[[int, int, SubmissionItem], None]
logger = logging.getLogger(__name__)


class SubmissionService:
    """質問ごとの失敗を隔離してコンペ提出回答を生成する。"""

    def __init__(
        self,
        answer_service: RagAnswerService,
        answer_formatter: CompetitionAnswerFormatter,
    ) -> None:
        self._answer_service = answer_service
        self._answer_formatter = answer_formatter

    def generate(
        self,
        questions: tuple[CompetitionQuestion, ...],
        *,
        top_k: int,
        context_config: RagContextConfig,
        generation_config: GenerationConfig,
        progress_callback: SubmissionProgressCallback | None = None,
    ) -> SubmissionResult:
        """質問順を維持し、提出可能な非空回答を全件分作成する。"""
        started_at = time.perf_counter()
        items: list[SubmissionItem] = []
        total = len(questions)
        for position, question in enumerate(questions, start=1):
            item = self._generate_item(
                question,
                top_k=top_k,
                context_config=context_config,
                generation_config=generation_config,
            )
            items.append(item)
            if progress_callback is not None:
                progress_callback(position, total, item)
        immutable_items = tuple(sorted(items, key=lambda item: item.index))
        return SubmissionResult(
            items=immutable_items,
            summary=_summarize(
                immutable_items,
                elapsed_seconds=time.perf_counter() - started_at,
            ),
        )

    def _generate_item(
        self,
        question: CompetitionQuestion,
        *,
        top_k: int,
        context_config: RagContextConfig,
        generation_config: GenerationConfig,
    ) -> SubmissionItem:
        try:
            rag_answer = self._answer_service.answer(
                question.question,
                top_k=top_k,
                context_config=context_config,
                generation_config=generation_config,
            )
        except Exception as error:
            # 3時間の一括処理を1件の不正データで失わないため、通常例外だけを記録して継続する。
            logger.exception(
                "コンペ質問の回答生成に失敗しました。",
                extra={"question_index": question.index},
            )
            formatted = self._answer_formatter.format("")
            return SubmissionItem(
                index=question.index,
                question=question.question,
                answer=formatted.text,
                answer_token_upper_bound=formatted.token_count_upper_bound,
                was_truncated=formatted.was_truncated,
                used_fallback=True,
                rag_answer=None,
                error_type=type(error).__name__,
                error_message=str(error),
            )

        raw_answer = rag_answer.answer if rag_answer.generation_succeeded else ""
        formatted = self._answer_formatter.format(raw_answer)
        error_type = None
        error_message = None
        if not rag_answer.generation_succeeded:
            error_type = "GenerationFailed"
            error_message = "; ".join(issue.message for issue in rag_answer.issues)
        return SubmissionItem(
            index=question.index,
            question=question.question,
            answer=formatted.text,
            answer_token_upper_bound=formatted.token_count_upper_bound,
            was_truncated=formatted.was_truncated,
            used_fallback=formatted.used_fallback,
            rag_answer=rag_answer,
            error_type=error_type,
            error_message=error_message,
        )


def _summarize(
    items: tuple[SubmissionItem, ...],
    *,
    elapsed_seconds: float,
) -> SubmissionSummary:
    return SubmissionSummary(
        question_count=len(items),
        generation_succeeded_count=sum(
            item.rag_answer is not None and item.rag_answer.generation_succeeded for item in items
        ),
        generation_failed_count=sum(item.error_type is not None for item in items),
        fallback_answer_count=sum(item.used_fallback for item in items),
        low_confidence_abstention_count=sum(
            item.rag_answer is not None and not item.rag_answer.evidence_assessment.is_sufficient
            for item in items
        ),
        answer_verification_attempt_count=sum(
            item.rag_answer is not None and item.rag_answer.answer_verification is not None
            for item in items
        ),
        answer_verification_revised_count=sum(
            item.rag_answer is not None
            and item.rag_answer.answer_verification is not None
            and item.rag_answer.answer_verification.verdict == "revise"
            and item.rag_answer.evidence_assessment.is_sufficient
            for item in items
        ),
        truncated_answer_count=sum(item.was_truncated for item in items),
        answers_with_citations=sum(
            item.rag_answer is not None and bool(item.rag_answer.citations) for item in items
        ),
        maximum_answer_token_upper_bound=max(
            (item.answer_token_upper_bound for item in items),
            default=0,
        ),
        elapsed_seconds=elapsed_seconds,
    )
