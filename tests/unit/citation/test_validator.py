"""source_id引用検証のテスト。"""

from signate_drive_rag.citation import CitationValidator


def test_citation_validator_extracts_deduplicates_and_validates_sources() -> None:
    """複数引用を出現順に整理し、架空引用を分離する。"""
    validator = CitationValidator()

    validation = validator.validate(
        "主張 [S2]、補足 [S1]、再掲 [S2]、不明 [S99]",
        available_source_ids={"S1", "S2"},
    )

    assert validation.cited_source_ids == ("S2", "S1", "S99")
    assert validation.unknown_source_ids == ("S99",)
    assert validation.issues == ("answer_has_unknown_citation",)
    assert not validation.valid


def test_citation_validator_detects_missing_citation() -> None:
    """通常回答に引用がなければ引用不足として扱う。"""
    validation = CitationValidator().validate(
        "引用のない回答です。",
        available_source_ids={"S1"},
    )

    assert validation.issues == ("answer_has_no_citation",)


def test_citation_validator_accepts_insufficient_evidence_without_citation() -> None:
    """根拠不足の定型回答は引用なしでも有効とする。"""
    validation = CitationValidator().validate(
        "提供された資料からは確認できません",
        available_source_ids=(),
    )

    assert validation.valid
    assert validation.is_insufficient_evidence


def test_citation_validator_ignores_unrelated_brackets() -> None:
    """一般の角括弧や壊れた引用表記をsource_idと誤認しない。"""
    validation = CitationValidator().validate(
        "[表1] [S0] [[S1]] [S-1]",
        available_source_ids={"S1"},
    )

    assert validation.cited_source_ids == ()
