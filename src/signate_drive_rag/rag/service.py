"""検索から根拠付き回答生成までを実行する。"""

from __future__ import annotations

import time

from signate_drive_rag.citation import CitationValidation, CitationValidator
from signate_drive_rag.generation import (
    GenerationClient,
    GenerationClientError,
    GenerationConfig,
    TokenUsage,
)
from signate_drive_rag.rag.context_builder import RagContextBuilder
from signate_drive_rag.rag.models import (
    RagAnswer,
    RagCitation,
    RagContextBuildResult,
    RagContextConfig,
    RagIssue,
    RagTiming,
)
from signate_drive_rag.rag.prompt_builder import RagPromptBuilder
from signate_drive_rag.retrieval import Retriever

NO_EVIDENCE_ANSWER = "提供された資料からは確認できません"


class RagAnswerService:
    """Retrieverに依存せず検索から引用検証までを一括実行する。"""

    def __init__(
        self,
        *,
        retriever: Retriever,
        retriever_name: str,
        context_builder: RagContextBuilder,
        prompt_builder: RagPromptBuilder,
        generation_client: GenerationClient,
        citation_validator: CitationValidator,
        generation_model: str,
    ) -> None:
        self._retriever = retriever
        self._retriever_name = retriever_name
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._generation_client = generation_client
        self._citation_validator = citation_validator
        self._generation_model = generation_model

    def answer(
        self,
        query: str,
        *,
        top_k: int,
        context_config: RagContextConfig,
        generation_config: GenerationConfig,
    ) -> RagAnswer:
        """質問を検索し、選択根拠だけをLLMへ渡して回答する。"""
        if query.strip() == "":
            raise ValueError("queryは空にできません。")
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        started_at = time.perf_counter()
        retrieval_started_at = time.perf_counter()
        search_results = self._retriever.search(query, top_k=top_k)
        retrieval_seconds = time.perf_counter() - retrieval_started_at

        context_started_at = time.perf_counter()
        context_result = self._context_builder.build(
            search_results,
            config=context_config,
        )
        context_build_seconds = time.perf_counter() - context_started_at
        prompt = self._prompt_builder.build(
            query=query,
            context_text=context_result.context_text,
        )
        if not context_result.contexts:
            issues = []
            if not search_results:
                issues.append(
                    RagIssue(
                        issue_type="no_retrieval_result",
                        message="検索結果が0件でした。",
                    )
                )
            elif context_result.summary.excluded_token_budget_count:
                issues.append(
                    RagIssue(
                        issue_type="context_token_budget_exceeded",
                        message="全候補がコンテキストtoken上限を超えました。",
                    )
                )
            validation = self._citation_validator.validate(
                NO_EVIDENCE_ANSWER,
                available_source_ids=(),
            )
            return self._answer_result(
                query=query,
                answer=NO_EVIDENCE_ANSWER,
                context_result=context_result,
                validation=validation,
                retrieval_seconds=retrieval_seconds,
                context_build_seconds=context_build_seconds,
                generation_seconds=0.0,
                started_at=started_at,
                generation_succeeded=True,
                prompt_id=prompt.prompt_id,
                prompt_sha256=prompt.prompt_sha256,
                issues=tuple(issues),
            )

        health = self._generation_client.health_check()
        if not health.is_healthy:
            issue_type = (
                "llm_model_not_found"
                if not health.model_found and health.detail.startswith("指定モデル")
                else "llm_server_unavailable"
            )
            return self._answer_result(
                query=query,
                answer="",
                context_result=context_result,
                validation=_empty_validation(),
                retrieval_seconds=retrieval_seconds,
                context_build_seconds=context_build_seconds,
                generation_seconds=0.0,
                started_at=started_at,
                generation_succeeded=False,
                prompt_id=prompt.prompt_id,
                prompt_sha256=prompt.prompt_sha256,
                issues=(RagIssue(issue_type=issue_type, message=health.detail),),
            )

        generation_started_at = time.perf_counter()
        try:
            generation_result = self._generation_client.generate(
                self._prompt_builder.messages(prompt),
                generation_config=generation_config,
            )
        except GenerationClientError as error:
            return self._answer_result(
                query=query,
                answer="",
                context_result=context_result,
                validation=_empty_validation(),
                retrieval_seconds=retrieval_seconds,
                context_build_seconds=context_build_seconds,
                generation_seconds=time.perf_counter() - generation_started_at,
                started_at=started_at,
                generation_succeeded=False,
                prompt_id=prompt.prompt_id,
                prompt_sha256=prompt.prompt_sha256,
                issues=(
                    RagIssue(
                        issue_type=_generation_issue_type(error),
                        message=str(error),
                    ),
                ),
            )

        validation = self._citation_validator.validate(
            generation_result.content,
            available_source_ids={context.source_id for context in context_result.contexts},
        )
        issues = [
            RagIssue(issue_type=issue, message="回答の引用検証で問題を検出しました。")
            for issue in validation.issues
        ]
        if "<think>" in generation_result.content.lower():
            issues.append(
                RagIssue(
                    issue_type="answer_contains_thinking",
                    message="回答本文に内部思考タグが含まれています。",
                )
            )
        if generation_result.finish_reason == "length":
            issues.append(
                RagIssue(
                    issue_type="answer_truncated",
                    message="回答が生成token上限に到達したため、末尾が欠けた可能性があります。",
                )
            )
        return self._answer_result(
            query=query,
            answer=generation_result.content,
            context_result=context_result,
            validation=validation,
            retrieval_seconds=retrieval_seconds,
            context_build_seconds=context_build_seconds,
            generation_seconds=generation_result.elapsed_seconds,
            started_at=started_at,
            generation_succeeded=True,
            prompt_id=prompt.prompt_id,
            prompt_sha256=prompt.prompt_sha256,
            usage=generation_result.usage,
            issues=tuple(issues),
            generation_model=generation_result.model or self._generation_model,
            finish_reason=generation_result.finish_reason,
            request_id=generation_result.request_id,
        )

    def _answer_result(
        self,
        *,
        query: str,
        answer: str,
        context_result: RagContextBuildResult,
        validation: CitationValidation,
        retrieval_seconds: float,
        context_build_seconds: float,
        generation_seconds: float,
        started_at: float,
        generation_succeeded: bool,
        prompt_id: str,
        prompt_sha256: str,
        usage: TokenUsage | None = None,
        issues: tuple[RagIssue, ...] = (),
        generation_model: str = "",
        finish_reason: str | None = None,
        request_id: str | None = None,
    ) -> RagAnswer:
        context_by_id = {context.source_id: context for context in context_result.contexts}
        citations = tuple(
            RagCitation(
                source_id=source_id,
                relative_path=context_by_id[source_id].relative_path,
                locator=context_by_id[source_id].locator,
                rank=context_by_id[source_id].rank,
                retrieval_score=context_by_id[source_id].retrieval_score,
                unit_type=context_by_id[source_id].unit_type,
            )
            for source_id in validation.cited_source_ids
            if source_id in context_by_id
        )
        return RagAnswer(
            query=query,
            retriever_name=self._retriever_name,
            answer=answer,
            citations=citations,
            citation_validation=validation,
            retrieved_result_count=context_result.summary.retrieved_result_count,
            selected_context_count=context_result.summary.selected_context_count,
            context_tokens=context_result.summary.context_tokens,
            generation_model=generation_model or self._generation_model,
            prompt_id=prompt_id,
            prompt_sha256=prompt_sha256,
            timing=RagTiming(
                retrieval_seconds=retrieval_seconds,
                context_build_seconds=context_build_seconds,
                generation_seconds=generation_seconds,
                total_seconds=time.perf_counter() - started_at,
            ),
            usage=usage or TokenUsage(0, 0, 0),
            issues=issues,
            selected_contexts=context_result.contexts,
            context_summary=context_result.summary,
            generation_succeeded=generation_succeeded,
            finish_reason=finish_reason,
            request_id=request_id,
        )


def _empty_validation() -> CitationValidation:
    return CitationValidation(
        valid=False,
        cited_source_ids=(),
        unknown_source_ids=(),
        issues=(),
        is_insufficient_evidence=False,
    )


def _generation_issue_type(error: GenerationClientError) -> str:
    name = type(error).__name__.lower()
    if "timeout" in name:
        return "llm_request_timeout"
    if "unavailable" in name:
        return "llm_server_unavailable"
    if "empty" in name:
        return "llm_empty_response"
    return "llm_request_failed"
