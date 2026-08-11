"""質問・回答・根拠の関係を参照正解なしで数値化する。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from signate_drive_rag.domain.extracted_document import JsonValue
from signate_drive_rag.retrieval.source_hints import (
    compact_text,
    extract_query_source_hints,
    match_source_path,
)

EVIDENCE_COMPLETENESS_POLICY_ID = "source_answer_relation_v1"

_CITATION_PATTERN = re.compile(r"\s*\[S\d+\]", flags=re.IGNORECASE)
_NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
_QUOTED_TEXT_PATTERN = re.compile(r"[「『\"](?P<text>[^」』\"]+)[」』\"]")
_INSTRUCTION_PHRASES = (
    "教えてください",
    "答えてください",
    "挙げてください",
    "抜き出してください",
    "確認してください",
    "何ですか",
    "どのような",
    "において",
    "について",
    "すべて",
    "全て",
)


@dataclass(frozen=True, slots=True)
class EvidenceSource:
    """根拠完全性の判定に必要な最小限の原本情報。"""

    relative_path: str
    text: str
    metadata: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class EvidenceCompleteness:
    """根拠完全性の総合スコアと内訳。"""

    score: float
    source_alignment: float
    answer_support: float
    question_evidence: float
    relation_co_location: float
    verification: float
    deterministic: bool

    def signal_names(self) -> tuple[str, ...]:
        """十分に成立した判定要素を監査用の名前で返す。"""
        signals = []
        if self.deterministic:
            signals.append("deterministic")
        if self.source_alignment >= 1.0:
            signals.append("source_alignment")
        if self.answer_support >= 0.8:
            signals.append("answer_support")
        if self.question_evidence >= 0.6:
            signals.append("question_evidence")
        if self.relation_co_location >= 0.6:
            signals.append("relation_co_location")
        if self.verification >= 0.9:
            signals.append("verification")
        return tuple(signals)


class EvidenceCompletenessEvaluator:
    """原本整合性と質問・回答の共起から根拠完全性を評価する。"""

    def assess(
        self,
        *,
        query: str,
        answer: str,
        sources: tuple[EvidenceSource, ...],
        verification_verdict: str | None,
    ) -> EvidenceCompleteness:
        """参照正解を使用せず、0から1の完全性スコアを返す。"""
        deterministic = any(
            isinstance(source.metadata.get("deterministic_operation"), str) for source in sources
        )
        if deterministic:
            return EvidenceCompleteness(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, True)
        if not sources or _is_abstention(answer):
            return EvidenceCompleteness(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

        source_alignment = _source_alignment(query, sources)
        answer_scores = tuple(_answer_support(answer, source.text) for source in sources)
        question_scores = tuple(_question_evidence(query, source.text) for source in sources)
        answer_support = max(answer_scores, default=0.0)
        question_evidence = max(question_scores, default=0.0)
        relation_co_location = max(
            (
                min(answer_score, question_score)
                for answer_score, question_score in zip(
                    answer_scores,
                    question_scores,
                    strict=True,
                )
            ),
            default=0.0,
        )
        verification = _verification_score(verification_verdict)
        score = (
            source_alignment * 0.25
            + answer_support * 0.35
            + question_evidence * 0.15
            + relation_co_location * 0.15
            + verification * 0.10
        )
        return EvidenceCompleteness(
            score=round(min(max(score, 0.0), 1.0), 6),
            source_alignment=round(source_alignment, 6),
            answer_support=round(answer_support, 6),
            question_evidence=round(question_evidence, 6),
            relation_co_location=round(relation_co_location, 6),
            verification=round(verification, 6),
            deterministic=False,
        )


def _source_alignment(query: str, sources: tuple[EvidenceSource, ...]) -> float:
    hints = extract_query_source_hints(query)
    matches = tuple(match_source_path(hints, source.relative_path) for source in sources)
    required: list[bool] = []
    if hints.filenames:
        required.append(any(match.filename_matches for match in matches))
    if hints.source_label is not None:
        source_label_matches = any(match.source_label_matches for match in matches)
        if hints.requires_source_label_match:
            required.append(source_label_matches)
        elif source_label_matches:
            required.append(True)
    if not required:
        return 1.0
    return sum(required) / len(required)


def _answer_support(answer: str, context: str) -> float:
    compact_answer = compact_text(_CITATION_PATTERN.sub("", answer))
    compact_context = compact_text(context)
    if compact_answer == "" or compact_context == "":
        return 0.0
    if compact_answer in compact_context:
        return 1.0
    answer_numbers = tuple(number.replace(",", "") for number in _NUMBER_PATTERN.findall(answer))
    if answer_numbers and all(number in compact_context for number in answer_numbers):
        return 0.8
    return _ngram_coverage(compact_answer, compact_context, size=3)


def _question_evidence(query: str, context: str) -> float:
    compact_context = compact_text(context)
    quoted = tuple(match.group("text") for match in _QUOTED_TEXT_PATTERN.finditer(query))
    if quoted:
        return sum(compact_text(value) in compact_context for value in quoted) / len(quoted)
    query_core = query
    hints = extract_query_source_hints(query)
    for phrase in (*_INSTRUCTION_PHRASES, *(hints.filenames), hints.source_label or ""):
        if phrase:
            query_core = query_core.replace(phrase, " ")
    compact_query = compact_text(query_core)
    return _ngram_coverage(compact_query, compact_context, size=3)


def _ngram_coverage(value: str, context: str, *, size: int) -> float:
    if value == "":
        return 0.0
    grams = _character_ngrams(value, size=size)
    context_grams = _character_ngrams(context, size=size)
    return len(grams & context_grams) / len(grams)


def _character_ngrams(value: str, *, size: int) -> frozenset[str]:
    if len(value) < size:
        return frozenset({value})
    return frozenset(value[index : index + size] for index in range(len(value) - size + 1))


def _verification_score(verdict: str | None) -> float:
    if verdict == "accept":
        return 1.0
    if verdict == "revise":
        return 0.9
    if verdict == "reject":
        return 0.0
    return 0.5


def _is_abstention(answer: str) -> bool:
    compact_answer = compact_text(answer)
    return compact_answer == "" or any(
        compact_text(marker) in compact_answer
        for marker in ("わかりません", "確認できません", "回答できません")
    )
