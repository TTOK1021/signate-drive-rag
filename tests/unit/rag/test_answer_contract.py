"""質問由来の回答契約と決定的検証のテスト。"""

from signate_drive_rag.rag.answer_contract import (
    AnswerContractPlanner,
    AnswerContractValidator,
)


def test_answer_contract_planner_requires_complete_list_without_explanation() -> None:
    """全件列挙の質問を、省略不可の一覧形式として計画する。"""
    contract = AnswerContractPlanner().plan("利用できる認証方式をすべて答えてください")

    assert contract.shape == "list"
    assert contract.requires_complete_list is True
    assert contract.include_explanation is False
    assert contract.max_sentences == 1


def test_answer_contract_planner_prioritizes_explanation_intent() -> None:
    """方法や理由を求める質問では、値だけでなく短い説明を要求する。"""
    contract = AnswerContractPlanner().plan("各項目をどのように比較したか説明してください")

    assert contract.shape == "sentence"
    assert contract.include_explanation is True
    assert contract.max_sentences == 3


def test_answer_contract_planner_extracts_explicit_unit_and_decimal_places() -> None:
    """質問で明示された単位と小数桁だけを契約へ取り込む。"""
    contract = AnswerContractPlanner().plan("平均値を小数第2位まで、単位は万円で答えてください")

    assert contract.requested_unit == "万円"
    assert contract.decimal_places == 2


def test_answer_contract_validator_rejects_omitted_complete_list() -> None:
    """全件質問に対する「など」の省略表現を検出する。"""
    contract = AnswerContractPlanner().plan("対象項目をすべて列挙してください")

    validation = AnswerContractValidator().validate(
        "項目A、項目Bなど [S1]",
        contract,
    )

    assert validation.is_valid is False
    assert validation.issues == ("全件列挙が必要ですが、省略表現が含まれています。",)


def test_answer_contract_validator_checks_explicit_unit_and_precision() -> None:
    """明示単位と小数桁が揃った回答だけを契約適合とする。"""
    contract = AnswerContractPlanner().plan("平均値を小数第2位まで、単位は万円で答えてください")
    validator = AnswerContractValidator()

    assert validator.validate("12.34万円 [S1]", contract).is_valid is True
    invalid = validator.validate("12.3円 [S1]", contract)
    assert invalid.is_valid is False
    assert len(invalid.issues) == 2
