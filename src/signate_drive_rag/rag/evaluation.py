"""複数質問によるRAG回答評価を実行する。"""

from __future__ import annotations

import logging
import math
import statistics

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.generation import GenerationConfig
from signate_drive_rag.rag.models import (
    RagContextConfig,
    RagEvaluationItem,
    RagEvaluationResult,
    RagEvaluationSummary,
)
from signate_drive_rag.rag.service import RagAnswerService
from signate_drive_rag.search_evaluation.models import SearchEvaluationQuery

logger = logging.getLogger(__name__)


class RagEvaluationService:
    """質問順を維持してRAG回答を生成し機械的な指標を集計する。"""

    def __init__(self, answer_service: RagAnswerService) -> None:
        self._answer_service = answer_service

    def evaluate(
        self,
        queries: tuple[SearchEvaluationQuery, ...],
        *,
        top_k: int,
        context_config: RagContextConfig,
        generation_config: GenerationConfig,
        manifest: dict[str, JsonValue],
    ) -> RagEvaluationResult:
        """1質問の生成失敗を回答issueとして保持し、後続質問を継続する。"""
        items = []
        for query in queries:
            logger.info(
                "RAG評価質問を開始します。",
                extra={"query_id": query.query_id},
            )
            answer = self._answer_service.answer(
                query.query,
                top_k=top_k,
                context_config=context_config,
                generation_config=generation_config,
            )
            logger.info(
                "RAG評価質問を完了しました。",
                extra={
                    "query_id": query.query_id,
                    "retriever": answer.retriever_name,
                    "retrieved_result_count": answer.retrieved_result_count,
                    "selected_context_count": answer.selected_context_count,
                    "context_tokens": answer.context_tokens,
                    "generation_seconds": answer.timing.generation_seconds,
                    "citation_count": len(answer.citations),
                    "citation_valid": answer.citation_validation.valid,
                },
            )
            items.append(
                RagEvaluationItem(
                    query_id=query.query_id,
                    query_type=query.query_type,
                    answer=answer,
                )
            )
        immutable_items = tuple(items)
        return RagEvaluationResult(
            items=immutable_items,
            summary=_summarize(immutable_items),
            manifest=manifest,
        )


def _summarize(items: tuple[RagEvaluationItem, ...]) -> RagEvaluationSummary:
    answers = [item.answer for item in items]
    generation_seconds = [answer.timing.generation_seconds for answer in answers]
    return RagEvaluationSummary(
        query_count=len(answers),
        generation_success_count=sum(answer.generation_succeeded for answer in answers),
        generation_failed_count=sum(not answer.generation_succeeded for answer in answers),
        no_context_count=sum(answer.selected_context_count == 0 for answer in answers),
        answers_with_citations=sum(bool(answer.citations) for answer in answers),
        answers_without_citations=sum(not answer.citations for answer in answers),
        answers_with_unknown_citations=sum(
            bool(answer.citation_validation.unknown_source_ids) for answer in answers
        ),
        insufficient_evidence_answers=sum(
            answer.citation_validation.is_insufficient_evidence for answer in answers
        ),
        low_confidence_abstention_count=sum(
            not answer.evidence_assessment.is_sufficient for answer in answers
        ),
        answer_verification_attempt_count=sum(
            answer.answer_verification is not None for answer in answers
        ),
        answer_verification_succeeded_count=sum(
            answer.answer_verification is not None and answer.answer_verification.succeeded
            for answer in answers
        ),
        answer_verification_revised_count=sum(
            answer.answer_verification is not None
            and answer.answer_verification.verdict == "revise"
            and answer.evidence_assessment.is_sufficient
            for answer in answers
        ),
        mean_retrieval_seconds=_mean([answer.timing.retrieval_seconds for answer in answers]),
        mean_context_build_seconds=_mean(
            [answer.timing.context_build_seconds for answer in answers]
        ),
        mean_generation_seconds=_mean(generation_seconds),
        p95_generation_seconds=_percentile(generation_seconds, 0.95),
        mean_total_seconds=_mean([answer.timing.total_seconds for answer in answers]),
        mean_prompt_tokens=_mean([float(answer.usage.prompt_tokens) for answer in answers]),
        mean_completion_tokens=_mean([float(answer.usage.completion_tokens) for answer in answers]),
        total_tokens=sum(answer.usage.total_tokens for answer in answers),
    )


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * percentile) - 1)
    return ordered[index]
