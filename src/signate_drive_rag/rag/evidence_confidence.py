"""根拠が弱い回答を提出前に棄権させる決定的な判定。"""

import re

from signate_drive_rag.rag.models import RagContext, RagEvidenceAssessment
from signate_drive_rag.retrieval.source_hints import (
    compact_text,
    extract_query_source_hints,
    match_source_path,
)

_CITATION_PATTERN = re.compile(r"\s*\[S\d+\]", flags=re.IGNORECASE)
_NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
_COMPUTATION_MARKERS = (
    "計算",
    "算出",
    "平均",
    "合計",
    "総額",
    "改善幅",
    "差額",
    "いくら少なく",
    "四捨五入",
    "日数",
)
_MULTI_SOURCE_MARKERS = (
    "比較し",
    "変更前と変更後",
    "全案件",
)
_NO_EVIDENCE_ANSWER = "提供された資料からは確認できません"
EVIDENCE_CONFIDENCE_POLICY_ID = "source_alignment_and_semantic_verification_v2"


class EvidenceConfidenceEvaluator:
    """ソース整合性と回答本文の根拠包含を保守的に評価する。"""

    def assess_before_generation(
        self,
        query: str,
        contexts: tuple[RagContext, ...],
    ) -> RagEvidenceAssessment:
        """原本の不一致と未検証の計算・横断処理を生成前に検出する。"""
        hints = extract_query_source_hints(query)
        required_hints: list[str] = []
        matched_hints: list[str] = []
        path_matches = tuple(
            match_source_path(hints, context.relative_path) for context in contexts
        )

        if hints.requires_source_label_match:
            required_hints.append("source_label")
            if any(match.source_label_matches for match in path_matches):
                matched_hints.append("source_label")
        if hints.filenames:
            required_hints.append("filename")
            if any(match.filename_matches for match in path_matches):
                matched_hints.append("filename")

        missing_hints = sorted(set(required_hints) - set(matched_hints))
        if missing_hints:
            return RagEvidenceAssessment(
                is_sufficient=False,
                confidence_level="low",
                stage="source_alignment",
                reason=(
                    f"明示された原本手掛かりと選択根拠が一致しません: {', '.join(missing_hints)}"
                ),
                required_hints=tuple(required_hints),
                matched_hints=tuple(matched_hints),
                candidate_answer=None,
            )
        if any(marker in query for marker in _COMPUTATION_MARKERS):
            return RagEvidenceAssessment(
                is_sufficient=False,
                confidence_level="low",
                stage="reasoning_requirement",
                reason="計算結果を検証する決定的な処理が未適用です。",
                required_hints=tuple(required_hints),
                matched_hints=tuple(matched_hints),
                candidate_answer=None,
            )
        if any(marker in query for marker in _MULTI_SOURCE_MARKERS):
            return RagEvidenceAssessment(
                is_sufficient=False,
                confidence_level="low",
                stage="reasoning_requirement",
                reason="複数原本の網羅性を検証する決定的な処理が未適用です。",
                required_hints=tuple(required_hints),
                matched_hints=tuple(matched_hints),
                candidate_answer=None,
            )
        return RagEvidenceAssessment(
            is_sufficient=True,
            confidence_level="high",
            stage="source_alignment",
            reason="明示された原本手掛かりと選択根拠が整合しています。",
            required_hints=tuple(required_hints),
            matched_hints=tuple(matched_hints),
            candidate_answer=None,
        )

    def assess_generated_answer(
        self,
        answer: str,
        contexts: tuple[RagContext, ...],
        *,
        previous: RagEvidenceAssessment,
    ) -> RagEvidenceAssessment:
        """具体回答を意味関係未検証の中信頼として再検証対象へ送る。"""
        candidate = _CITATION_PATTERN.sub("", answer).strip()
        if _NO_EVIDENCE_ANSWER in candidate:
            return RagEvidenceAssessment(
                is_sufficient=False,
                confidence_level="low",
                stage="model_abstention",
                reason="生成モデルが根拠不足として棄権しました。",
                required_hints=previous.required_hints,
                matched_hints=previous.matched_hints,
                candidate_answer=None,
            )
        is_directly_supported = _is_directly_supported(candidate, contexts)
        return RagEvidenceAssessment(
            is_sufficient=False,
            confidence_level="medium",
            stage="answer_support",
            reason=(
                "候補回答は根拠本文に直接含まれますが、質問との意味関係は未検証です。"
                if is_directly_supported
                else "候補回答は根拠本文の言い換えを含む可能性があり、再検証が必要です。"
            ),
            required_hints=previous.required_hints,
            matched_hints=previous.matched_hints,
            candidate_answer=answer,
        )

    def assess_verified_answer(
        self,
        *,
        verdict: str,
        answer: str,
        reason: str,
        contexts: tuple[RagContext, ...],
        previous: RagEvidenceAssessment,
    ) -> RagEvidenceAssessment:
        """検証器の採否と数値根拠を組み合わせて最終信頼度を決める。"""
        if verdict == "reject":
            return RagEvidenceAssessment(
                is_sufficient=False,
                confidence_level="low",
                stage="answer_verification",
                reason=reason or "回答検証器が候補回答を棄却しました。",
                required_hints=previous.required_hints,
                matched_hints=previous.matched_hints,
                candidate_answer=previous.candidate_answer,
            )
        if _has_unsupported_number(answer, contexts):
            return RagEvidenceAssessment(
                is_sufficient=False,
                confidence_level="low",
                stage="answer_verification",
                reason="検証後回答の数値を選択根拠から確認できません。",
                required_hints=previous.required_hints,
                matched_hints=previous.matched_hints,
                candidate_answer=previous.candidate_answer,
            )
        return RagEvidenceAssessment(
            is_sufficient=True,
            confidence_level="high",
            stage="answer_verification",
            reason=reason or "回答検証器が質問と根拠の意味関係を確認しました。",
            required_hints=previous.required_hints,
            matched_hints=previous.matched_hints,
            candidate_answer=previous.candidate_answer,
        )

    def assess_verification_failure(
        self,
        previous: RagEvidenceAssessment,
        *,
        reason: str,
    ) -> RagEvidenceAssessment:
        """検証不能時は中信頼候補を推測で採用せず低信頼へ下げる。"""
        return RagEvidenceAssessment(
            is_sufficient=False,
            confidence_level="low",
            stage="answer_verification",
            reason=reason,
            required_hints=previous.required_hints,
            matched_hints=previous.matched_hints,
            candidate_answer=previous.candidate_answer,
        )


def _is_directly_supported(
    answer: str,
    contexts: tuple[RagContext, ...],
) -> bool:
    compact_answer = compact_text(answer)
    if compact_answer == "":
        return False
    compact_contexts = tuple(compact_text(context.text) for context in contexts)
    if any(compact_answer in context for context in compact_contexts):
        return True

    answer_numbers = tuple(number.replace(",", "") for number in _NUMBER_PATTERN.findall(answer))
    combined_context = "".join(compact_contexts)
    if answer_numbers and any(number not in combined_context for number in answer_numbers):
        return False
    answer_ngrams = _character_ngrams(compact_answer, size=3)
    if not answer_ngrams:
        return False
    context_ngrams = _character_ngrams(combined_context, size=3)
    coverage = len(answer_ngrams & context_ngrams) / len(answer_ngrams)
    return coverage >= 0.8


def _has_unsupported_number(
    answer: str,
    contexts: tuple[RagContext, ...],
) -> bool:
    answer_without_citations = _CITATION_PATTERN.sub("", answer)
    answer_numbers = tuple(
        number.replace(",", "") for number in _NUMBER_PATTERN.findall(answer_without_citations)
    )
    if not answer_numbers:
        return False
    combined_context = compact_text("".join(context.text for context in contexts))
    return any(number not in combined_context for number in answer_numbers)


def _character_ngrams(text: str, *, size: int) -> set[str]:
    if len(text) < size:
        return {text} if text else set()
    return {text[index : index + size] for index in range(len(text) - size + 1)}
