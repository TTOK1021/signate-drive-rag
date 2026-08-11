"""汎用クエリプランナーのテスト。"""

from signate_drive_rag.retrieval.query_planner import QueryCondition, QueryPlanner


def test_query_planner_builds_filtered_rounded_average_plan() -> None:
    """実在する列名からフィルター・平均・丸めを計画する。"""
    planner = QueryPlanner()

    plan = planner.plan_table(
        "records.csvでregion=west、amountが100より大きいデータのamountの平均を四捨五入してください",
        ("region", "amount"),
    )

    assert plan is not None
    assert plan.operation == "average"
    assert plan.conditions == (
        QueryCondition(column="region", operator="eq", value="west"),
        QueryCondition(column="amount", operator="gt", value="100"),
    )
    assert plan.average_column == "amount"
    assert plan.round_to_integer is True
    assert plan.output_contract.requested_fields == ("amount",)
    assert plan.output_contract.include_intermediate_values is False


def test_query_planner_requires_complete_list_for_nearest_identifiers() -> None:
    """全件要求を中間平均値ではなく識別子一覧の出力契約へ反映する。"""
    planner = QueryPlanner()

    plan = planner.plan_table(
        "scoreの平均値を計算し、その平均値に最も近い値のrecord_idをすべて答えてください",
        ("record_id", "score"),
    )

    assert plan is not None
    assert plan.operation == "nearest_to_average"
    assert plan.nearest_id_column == "record_id"
    assert plan.output_contract.response_shape == "list"
    assert plan.output_contract.requires_complete_list is True
    assert plan.output_contract.include_intermediate_values is False


def test_query_planner_builds_python_boolean_condition_plan() -> None:
    """Python識別子の真偽条件と質問対象を構造化する。"""
    planner = QueryPlanner()

    plan = planner.plan_code_condition("use_cacheがFalseになるmodeは何ですか")

    assert plan is not None
    assert plan.target_identifier == "use_cache"
    assert plan.expected_value is False
    assert plan.requested_identifier == "mode"
    assert plan.output_contract.requested_fields == ("mode",)


def test_query_planner_builds_categorical_table_lookup_plan() -> None:
    """カテゴリ値と列名が明示された全件抽出を表検索へ変換する。"""
    planner = QueryPlanner()

    plan = planner.plan_table_lookup(
        "案件の計画において、探索的分析・仮説整理フェーズに一致するタスクIDをすべて挙げてください",
        ("タスクID", "フェーズ", "担当者"),
    )

    assert plan is not None
    assert plan.conditions == (
        QueryCondition(column="フェーズ", operator="eq", value="探索的分析・仮説整理"),
    )
    assert plan.output_column == "タスクID"
    assert plan.output_contract.response_shape == "list"
    assert plan.output_contract.requires_complete_list is True


def test_query_planner_skips_unsupported_free_form_question() -> None:
    """安全に演算へ変換できない自由回答質問は計画しない。"""
    planner = QueryPlanner()

    assert planner.plan_table("この資料の要点は何ですか", ("title", "body")) is None
    assert planner.plan_table_lookup("この資料の要点は何ですか", ("title", "body")) is None
    assert planner.plan_code_condition("この実装の目的は何ですか") is None
