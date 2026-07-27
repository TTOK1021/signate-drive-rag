"""RAG回答の引用検証モデル。"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CitationValidation:
    """回答中のsource_id引用を検証した結果。"""

    valid: bool
    cited_source_ids: tuple[str, ...]
    unknown_source_ids: tuple[str, ...]
    issues: tuple[str, ...]
    is_insufficient_evidence: bool
