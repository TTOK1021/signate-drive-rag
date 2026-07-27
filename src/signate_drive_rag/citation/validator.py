"""RAG回答からsource_id引用を抽出して検証する。"""

import re
from collections.abc import Collection

from signate_drive_rag.citation.models import CitationValidation

CITATION_PATTERN = re.compile(r"(?<!\[)\[S([1-9]\d*)\](?!\])")
INSUFFICIENT_EVIDENCE_TEXT = "提供された資料からは確認できません"


class CitationValidator:
    """回答内の引用が選択済みコンテキストだけを参照するか検証する。"""

    def validate(
        self,
        answer: str,
        *,
        available_source_ids: Collection[str],
    ) -> CitationValidation:
        """重複引用を出現順に整理し、架空引用と引用不足を検出する。"""
        cited_source_ids = tuple(
            dict.fromkeys(f"S{match.group(1)}" for match in CITATION_PATTERN.finditer(answer))
        )
        available = set(available_source_ids)
        unknown_source_ids = tuple(
            source_id for source_id in cited_source_ids if source_id not in available
        )
        is_insufficient = INSUFFICIENT_EVIDENCE_TEXT in answer
        issues = []
        if unknown_source_ids:
            issues.append("answer_has_unknown_citation")
        if not cited_source_ids and not is_insufficient:
            issues.append("answer_has_no_citation")
        return CitationValidation(
            valid=not issues,
            cited_source_ids=cited_source_ids,
            unknown_source_ids=unknown_source_ids,
            issues=tuple(issues),
            is_insufficient_evidence=is_insufficient,
        )
