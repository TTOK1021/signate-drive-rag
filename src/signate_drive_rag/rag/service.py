"""検索から根拠付き回答生成までを実行する。"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

from signate_drive_rag.citation import CitationValidation, CitationValidator
from signate_drive_rag.generation import (
    GenerationClient,
    GenerationClientError,
    GenerationConfig,
    TokenUsage,
)
from signate_drive_rag.rag.answer_contract import (
    ANSWER_CONTRACT_POLICY_ID,
    AnswerContract,
    AnswerContractPlanner,
    AnswerContractValidator,
)
from signate_drive_rag.rag.answer_verifier import (
    AnswerVerificationParseError,
    RagAnswerVerifier,
)
from signate_drive_rag.rag.context_builder import RagContextBuilder
from signate_drive_rag.rag.evidence_completeness import (
    EvidenceCompletenessEvaluator,
    EvidenceSource,
)
from signate_drive_rag.rag.evidence_confidence import EvidenceConfidenceEvaluator
from signate_drive_rag.rag.models import (
    RagAnswer,
    RagAnswerVerification,
    RagCitation,
    RagContext,
    RagContextBuildResult,
    RagContextConfig,
    RagEvidenceAssessment,
    RagIssue,
    RagTiming,
)
from signate_drive_rag.rag.prompt_builder import RagPromptBuilder
from signate_drive_rag.retrieval import Retriever

NO_EVIDENCE_ANSWER = "提供された資料からは確認できません"


@dataclass(frozen=True, slots=True)
class _VerificationOutcome:
    answer: str
    assessment: RagEvidenceAssessment
    verification: RagAnswerVerification
    usage: TokenUsage
    elapsed_seconds: float
    issues: tuple[RagIssue, ...]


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
        evidence_confidence_evaluator: EvidenceConfidenceEvaluator | None = None,
        evidence_completeness_evaluator: EvidenceCompletenessEvaluator | None = None,
        evidence_completeness_threshold: float = 0.0,
        answer_verifier: RagAnswerVerifier | None = None,
        answer_contract_planner: AnswerContractPlanner | None = None,
        answer_contract_validator: AnswerContractValidator | None = None,
    ) -> None:
        if not 0.0 <= evidence_completeness_threshold <= 1.0:
            raise ValueError("evidence_completeness_thresholdは0以上1以下が必要です。")
        self._retriever = retriever
        self._retriever_name = retriever_name
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._generation_client = generation_client
        self._citation_validator = citation_validator
        self._generation_model = generation_model
        self._evidence_confidence_evaluator = (
            evidence_confidence_evaluator or EvidenceConfidenceEvaluator()
        )
        self._evidence_completeness_evaluator = (
            evidence_completeness_evaluator or EvidenceCompletenessEvaluator()
        )
        self._evidence_completeness_threshold = evidence_completeness_threshold
        self._answer_verifier = answer_verifier or RagAnswerVerifier()
        self._answer_contract_planner = answer_contract_planner or AnswerContractPlanner()
        self._answer_contract_validator = answer_contract_validator or AnswerContractValidator()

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
            query=query,
        )
        context_build_seconds = time.perf_counter() - context_started_at
        answer_contract = self._answer_contract_planner.plan(query)
        prompt = self._prompt_builder.build(
            query=query,
            context_text=context_result.context_text,
            answer_contract=answer_contract.to_prompt(),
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
                answer_contract=answer_contract,
                issues=tuple(issues),
                evidence_assessment=_no_context_assessment(),
                answer_verification=None,
            )

        evidence_assessment = self._evidence_confidence_evaluator.assess_before_generation(
            query,
            context_result.contexts,
        )
        if not evidence_assessment.is_sufficient:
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
                answer_contract=answer_contract,
                issues=(
                    RagIssue(
                        issue_type=_confidence_issue_type(evidence_assessment),
                        message=evidence_assessment.reason,
                    ),
                ),
                evidence_assessment=evidence_assessment,
                answer_verification=None,
            )

        deterministic = _deterministic_answer(context_result.contexts)
        if deterministic is not None:
            answer_value, source_id = deterministic
            answer = f"{answer_value} [{source_id}]"
            validation = self._citation_validator.validate(
                answer,
                available_source_ids={context.source_id for context in context_result.contexts},
            )
            deterministic_assessment = RagEvidenceAssessment(
                is_sufficient=True,
                confidence_level="high",
                stage="deterministic_operation",
                reason="原本位置を保持した決定的処理から回答を確定しました。",
                required_hints=evidence_assessment.required_hints,
                matched_hints=evidence_assessment.matched_hints,
                candidate_answer=answer_value,
                completeness_score=1.0,
                completeness_signals=("deterministic",),
            )
            return self._answer_result(
                query=query,
                answer=answer,
                context_result=context_result,
                validation=validation,
                retrieval_seconds=retrieval_seconds,
                context_build_seconds=context_build_seconds,
                generation_seconds=0.0,
                started_at=started_at,
                generation_succeeded=True,
                prompt_id=prompt.prompt_id,
                prompt_sha256=prompt.prompt_sha256,
                answer_contract=answer_contract,
                generation_model="deterministic",
                evidence_assessment=deterministic_assessment,
                answer_verification=None,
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
                answer_contract=answer_contract,
                issues=(RagIssue(issue_type=issue_type, message=health.detail),),
                evidence_assessment=evidence_assessment,
                answer_verification=None,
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
                answer_contract=answer_contract,
                issues=(
                    RagIssue(
                        issue_type=_generation_issue_type(error),
                        message=str(error),
                    ),
                ),
                evidence_assessment=evidence_assessment,
                answer_verification=None,
            )

        generated_evidence_assessment = self._evidence_confidence_evaluator.assess_generated_answer(
            generation_result.content,
            context_result.contexts,
            previous=evidence_assessment,
        )
        accepted_answer = generation_result.content
        answer_verification = None
        total_usage = generation_result.usage
        total_generation_seconds = generation_result.elapsed_seconds
        verification_issues: tuple[RagIssue, ...] = ()
        if generated_evidence_assessment.confidence_level == "medium":
            verification_outcome = self._verify_medium_answer(
                query=query,
                context_text=context_result.context_text,
                contexts=context_result.contexts,
                candidate_answer=generation_result.content,
                previous_assessment=generated_evidence_assessment,
                generation_config=generation_config,
                answer_contract=answer_contract,
            )
            accepted_answer = verification_outcome.answer
            generated_evidence_assessment = verification_outcome.assessment
            answer_verification = verification_outcome.verification
            total_usage = _sum_usage(total_usage, verification_outcome.usage)
            total_generation_seconds += verification_outcome.elapsed_seconds
            verification_issues = verification_outcome.issues
        elif generated_evidence_assessment.confidence_level == "low":
            accepted_answer = NO_EVIDENCE_ANSWER

        if generated_evidence_assessment.is_sufficient:
            completeness = self._evidence_completeness_evaluator.assess(
                query=query,
                answer=accepted_answer,
                sources=tuple(
                    EvidenceSource(
                        relative_path=context.relative_path,
                        text=context.text,
                        metadata=context.metadata,
                    )
                    for context in context_result.contexts
                ),
                verification_verdict=(
                    None if answer_verification is None else answer_verification.verdict
                ),
            )
            generated_evidence_assessment = replace(
                generated_evidence_assessment,
                completeness_score=completeness.score,
                completeness_signals=completeness.signal_names(),
            )
            if completeness.score < self._evidence_completeness_threshold:
                generated_evidence_assessment = replace(
                    generated_evidence_assessment,
                    is_sufficient=False,
                    confidence_level="low",
                    stage="evidence_completeness",
                    reason=(
                        "質問・回答・根拠の完全性スコアが採用閾値を下回りました: "
                        f"{completeness.score:.3f} < "
                        f"{self._evidence_completeness_threshold:.3f}"
                    ),
                )

        if generated_evidence_assessment.is_sufficient:
            validation = self._citation_validator.validate(
                accepted_answer,
                available_source_ids={context.source_id for context in context_result.contexts},
            )
        else:
            accepted_answer = NO_EVIDENCE_ANSWER
            validation = self._citation_validator.validate(
                accepted_answer,
                available_source_ids=(),
            )
        issues = [
            RagIssue(issue_type=issue, message="回答の引用検証で問題を検出しました。")
            for issue in validation.issues
        ]
        issues.extend(verification_issues)
        if generated_evidence_assessment.stage == "evidence_completeness":
            issues.append(
                RagIssue(
                    issue_type="incomplete_evidence",
                    message=generated_evidence_assessment.reason,
                )
            )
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
            answer=accepted_answer,
            context_result=context_result,
            validation=validation,
            retrieval_seconds=retrieval_seconds,
            context_build_seconds=context_build_seconds,
            generation_seconds=total_generation_seconds,
            started_at=started_at,
            generation_succeeded=True,
            prompt_id=prompt.prompt_id,
            prompt_sha256=prompt.prompt_sha256,
            answer_contract=answer_contract,
            usage=total_usage,
            issues=tuple(issues),
            generation_model=generation_result.model or self._generation_model,
            finish_reason=generation_result.finish_reason,
            request_id=generation_result.request_id,
            evidence_assessment=generated_evidence_assessment,
            answer_verification=answer_verification,
        )

    def _verify_medium_answer(
        self,
        *,
        query: str,
        context_text: str,
        contexts: tuple[RagContext, ...],
        candidate_answer: str,
        previous_assessment: RagEvidenceAssessment,
        generation_config: GenerationConfig,
        answer_contract: AnswerContract,
    ) -> _VerificationOutcome:
        """中信頼候補だけを追加検証し、失敗時は安全側へ棄権する。"""
        verification_started_at = time.perf_counter()
        verification_config = GenerationConfig(
            temperature=generation_config.temperature,
            top_p=generation_config.top_p,
            max_tokens=min(generation_config.max_tokens, 512),
            seed=generation_config.seed,
        )
        try:
            generation_result = self._generation_client.generate(
                self._answer_verifier.messages(
                    query=query,
                    context_text=context_text,
                    candidate_answer=candidate_answer,
                    answer_contract=answer_contract.to_prompt(),
                ),
                generation_config=verification_config,
            )
        except GenerationClientError as error:
            reason = f"回答の追加検証に失敗しました: {error}"
            assessment = self._evidence_confidence_evaluator.assess_verification_failure(
                previous_assessment,
                reason=reason,
            )
            return _VerificationOutcome(
                answer=NO_EVIDENCE_ANSWER,
                assessment=assessment,
                verification=_failed_verification(
                    reason=reason,
                    elapsed_seconds=time.perf_counter() - verification_started_at,
                ),
                usage=TokenUsage(0, 0, 0),
                elapsed_seconds=time.perf_counter() - verification_started_at,
                issues=(
                    RagIssue(
                        issue_type="answer_verification_failed",
                        message=reason,
                    ),
                ),
            )

        try:
            parsed = self._answer_verifier.parse(
                generation_result.content,
                candidate_answer=candidate_answer,
            )
        except AnswerVerificationParseError as error:
            reason = str(error)
            assessment = self._evidence_confidence_evaluator.assess_verification_failure(
                previous_assessment,
                reason=reason,
            )
            return _VerificationOutcome(
                answer=NO_EVIDENCE_ANSWER,
                assessment=assessment,
                verification=RagAnswerVerification(
                    succeeded=False,
                    verdict=None,
                    answer=None,
                    reason=reason,
                    model=generation_result.model or self._generation_model,
                    finish_reason=generation_result.finish_reason,
                    request_id=generation_result.request_id,
                    usage=generation_result.usage,
                    elapsed_seconds=generation_result.elapsed_seconds,
                ),
                usage=generation_result.usage,
                elapsed_seconds=generation_result.elapsed_seconds,
                issues=(
                    RagIssue(
                        issue_type="answer_verification_invalid",
                        message=reason,
                    ),
                ),
            )

        contract_validation = self._answer_contract_validator.validate(
            parsed.answer,
            answer_contract,
        )
        if not contract_validation.is_valid:
            reason = f"回答契約違反: {' '.join(contract_validation.issues)}"
            assessment = self._evidence_confidence_evaluator.assess_verification_failure(
                previous_assessment,
                reason=reason,
            )
            return _VerificationOutcome(
                answer=NO_EVIDENCE_ANSWER,
                assessment=assessment,
                verification=RagAnswerVerification(
                    succeeded=True,
                    verdict=parsed.verdict,
                    answer=parsed.answer,
                    reason=reason,
                    model=generation_result.model or self._generation_model,
                    finish_reason=generation_result.finish_reason,
                    request_id=generation_result.request_id,
                    usage=generation_result.usage,
                    elapsed_seconds=generation_result.elapsed_seconds,
                ),
                usage=generation_result.usage,
                elapsed_seconds=generation_result.elapsed_seconds,
                issues=(
                    RagIssue(
                        issue_type="answer_contract_violation",
                        message=reason,
                    ),
                ),
            )

        assessment = self._evidence_confidence_evaluator.assess_verified_answer(
            query=query,
            verdict=parsed.verdict,
            answer=parsed.answer,
            reason=parsed.reason,
            contexts=contexts,
            previous=previous_assessment,
        )
        accepted_answer = parsed.answer if assessment.is_sufficient else NO_EVIDENCE_ANSWER
        issue_type = (
            "answer_revised_by_verifier"
            if parsed.verdict == "revise" and assessment.is_sufficient
            else "answer_verification_rejected"
        )
        issues = (
            ()
            if parsed.verdict == "accept" and assessment.is_sufficient
            else (RagIssue(issue_type=issue_type, message=assessment.reason),)
        )
        return _VerificationOutcome(
            answer=accepted_answer,
            assessment=assessment,
            verification=RagAnswerVerification(
                succeeded=True,
                verdict=parsed.verdict,
                answer=parsed.answer or None,
                reason=parsed.reason,
                model=generation_result.model or self._generation_model,
                finish_reason=generation_result.finish_reason,
                request_id=generation_result.request_id,
                usage=generation_result.usage,
                elapsed_seconds=generation_result.elapsed_seconds,
            ),
            usage=generation_result.usage,
            elapsed_seconds=generation_result.elapsed_seconds,
            issues=issues,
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
        answer_contract: AnswerContract,
        usage: TokenUsage | None = None,
        issues: tuple[RagIssue, ...] = (),
        generation_model: str = "",
        finish_reason: str | None = None,
        request_id: str | None = None,
        evidence_assessment: RagEvidenceAssessment,
        answer_verification: RagAnswerVerification | None,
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
            answer_contract_policy_id=ANSWER_CONTRACT_POLICY_ID,
            answer_contract=answer_contract.to_metadata(),
            timing=RagTiming(
                retrieval_seconds=retrieval_seconds,
                context_build_seconds=context_build_seconds,
                generation_seconds=generation_seconds,
                total_seconds=time.perf_counter() - started_at,
            ),
            usage=usage or TokenUsage(0, 0, 0),
            issues=issues,
            evidence_assessment=evidence_assessment,
            answer_verification=answer_verification,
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


def _deterministic_answer(contexts: tuple[RagContext, ...]) -> tuple[str, str] | None:
    for context in contexts:
        operation = context.metadata.get("deterministic_operation")
        answer = context.metadata.get("deterministic_answer")
        if isinstance(operation, str) and isinstance(answer, str) and answer.strip() != "":
            return answer.strip(), context.source_id
    return None


def _generation_issue_type(error: GenerationClientError) -> str:
    name = type(error).__name__.lower()
    if "timeout" in name:
        return "llm_request_timeout"
    if "unavailable" in name:
        return "llm_server_unavailable"
    if "empty" in name:
        return "llm_empty_response"
    return "llm_request_failed"


def _no_context_assessment() -> RagEvidenceAssessment:
    return RagEvidenceAssessment(
        is_sufficient=False,
        confidence_level="low",
        stage="source_alignment",
        reason="LLMへ渡せる検索根拠がありません。",
        required_hints=(),
        matched_hints=(),
        candidate_answer=None,
    )


def _confidence_issue_type(assessment: RagEvidenceAssessment) -> str:
    if assessment.stage == "reasoning_requirement":
        return "unverified_reasoning"
    if assessment.stage == "evidence_completeness":
        return "incomplete_evidence"
    return "low_source_confidence"


def _sum_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
    )


def _failed_verification(
    *,
    reason: str,
    elapsed_seconds: float,
) -> RagAnswerVerification:
    return RagAnswerVerification(
        succeeded=False,
        verdict=None,
        answer=None,
        reason=reason,
        model="",
        finish_reason=None,
        request_id=None,
        usage=TokenUsage(0, 0, 0),
        elapsed_seconds=elapsed_seconds,
    )
