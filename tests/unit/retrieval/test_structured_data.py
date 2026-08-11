"""CSV・XLSXの決定的なフィルター・集計テスト。"""

import pytest

from signate_drive_rag.retrieval.models import LexicalRecord
from signate_drive_rag.retrieval.source_catalog import SourceCatalog
from signate_drive_rag.retrieval.structured_data import (
    StructuredDataIntegrityError,
    StructuredDataQueryEngine,
    load_structured_rows,
)


def make_csv_record(
    *,
    relative_path: str,
    headers: list[str],
    rows: list[list[str]],
) -> LexicalRecord:
    """CSV行を表す検索recordを作る。"""
    text_lines = [f"列: {' | '.join(headers)}"]
    text_lines.extend(
        f"行{row_number}: {' | '.join(values)}" for row_number, values in enumerate(rows, start=2)
    )
    return LexicalRecord(
        record_index=0,
        chunk_id="csv-chunk",
        relative_path=relative_path,
        parser_name="delimited_text",
        unit_type="table_rows",
        text="\n".join(text_lines),
        locator=f"row:2-{len(rows) + 1}",
        metadata={"headers": headers},
    )


def make_xlsx_record(
    *,
    relative_path: str,
    sheet_name: str,
    headers: list[str],
    rows: list[list[str]],
) -> LexicalRecord:
    """XLSXシート行を表す検索recordを作る。"""
    columns = [f"C{index}" for index in range(1, len(headers) + 1)]
    text_lines = [f"列: {' | '.join(columns)}", f"行1: {' | '.join(headers)}"]
    text_lines.extend(
        f"行{row_number}: {' | '.join(values)}" for row_number, values in enumerate(rows, start=2)
    )
    return LexicalRecord(
        record_index=0,
        chunk_id="xlsx-chunk",
        relative_path=relative_path,
        parser_name="openpyxl_xlsx",
        unit_type="xlsx_table_rows",
        text="\n".join(text_lines),
        locator=f"sheet:{sheet_name}/row:1-{len(rows) + 1}",
        metadata={"sheet_name": sheet_name, "header_row_number": 1},
    )


def execute_query(query: str, record: LexicalRecord) -> str:
    """原本解決後に決定的な構造化検索を実行する。"""
    catalog = SourceCatalog((record,))
    results = StructuredDataQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )
    assert len(results) == 1
    assert results[0].metadata["deterministic_operation"]
    return results[0].text


def test_structured_data_engine_filters_rows_and_calculates_rounded_average() -> None:
    """複数の完全一致条件で絞り、平均と四捨五入を決定的に計算する。"""
    record = make_csv_record(
        relative_path="案件/loan.csv",
        headers=["term", "grade", "purpose", "loan_amnt"],
        rows=[
            ["3 years", "B1", "credit_card", "100"],
            ["3 years", "B1", "credit_card", "201"],
            ["5 years", "B1", "credit_card", "999"],
        ],
    )

    text = execute_query(
        "loan.csvのterm=3 years、grade=B1、purpose=credit_cardに該当する"
        "loan_amntの平均を算出し、四捨五入してください",
        record,
    )

    assert "対象行数: 2" in text
    assert "loan_amntの平均: 150.5" in text
    assert "四捨五入した整数: 151" in text


def test_structured_data_engine_finds_group_with_highest_average() -> None:
    """条件抽出後にグループ平均が最大となるキーを返す。"""
    record = make_csv_record(
        relative_path="案件/train.csv",
        headers=["disease", "Gender", "ALT_GPT", "Age"],
        rows=[
            ["1", "Female", "10", "30"],
            ["1", "Female", "30", "30"],
            ["1", "Female", "40", "50"],
            ["1", "Male", "100", "60"],
        ],
    )

    text = execute_query(
        "train.csvにおいて、disease=1の女性の中で、ALT_GPTの平均値が最も高い年齢は何歳ですか",
        record,
    )

    assert "平均が最も高いAge: 50" in text
    assert "最大平均: 40" in text


def test_structured_data_engine_finds_all_ids_nearest_to_average() -> None:
    """閾値条件後の平均へ同距離となるIDをすべて返す。"""
    record = make_csv_record(
        relative_path="案件/train.csv",
        headers=["id", "EducationField", "MonthlyIncome", "Age"],
        rows=[
            ["A", "Marketing", "11000", "30"],
            ["B", "Marketing", "12000", "40"],
            ["C", "Sales", "13000", "35"],
            ["D", "Marketing", "9000", "35"],
        ],
    )

    text = execute_query(
        "train.csvにおいて、EducationFieldがMarketingかつ"
        "MonthlyIncomeが10000より大きいデータを抽出し、Ageの平均値を計算して、"
        "その平均値に最も近い年齢のidをすべて答えてください",
        record,
    )

    assert "Ageの平均: 35" in text
    assert "id: A、B" in text


def test_structured_data_engine_counts_overlapping_csv_rows_once() -> None:
    """重複チャンクに現れる同じ原本行を二重計上しないことを確認する。"""
    relative_path = "dataset/metrics.csv"
    records = (
        LexicalRecord(
            record_index=0,
            chunk_id="metrics-1",
            relative_path=relative_path,
            parser_name="delimited_text",
            unit_type="table_rows",
            text="列: category | score\n行2: A | 10\n行3: A | 20",
            locator="row:2-3",
            metadata={"headers": ["category", "score"]},
        ),
        LexicalRecord(
            record_index=1,
            chunk_id="metrics-2",
            relative_path=relative_path,
            parser_name="delimited_text",
            unit_type="table_rows",
            text="列: category | score\n行3: A | 20\n行4: A | 30",
            locator="row:3-4",
            metadata={"headers": ["category", "score"]},
        ),
    )
    catalog = SourceCatalog(records)
    query = "metrics.csvでcategory=Aのscoreの平均を教えてください"

    results = StructuredDataQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert "対象行数: 3" in results[0].text
    assert results[0].metadata["deterministic_answer"] == "20"
    assert results[0].metadata["source_row_ids"] == [
        "dataset/metrics.csv#row:2",
        "dataset/metrics.csv#row:3",
        "dataset/metrics.csv#row:4",
    ]
    assert results[0].metadata["output_contract"] == {
        "requested_fields": ["score"],
        "response_shape": "scalar",
        "requires_complete_list": False,
        "include_intermediate_values": False,
    }


def test_structured_data_engine_selects_one_equivalent_table_across_source_copies() -> None:
    """CSV・XLSX・部分プレビューの同一論理表を一度だけ集計する。"""
    headers = ["term", "grade", "purpose", "loan_amnt"]
    complete_rows = [
        ["3 years", "B1", "credit_card", "1000"],
        ["3 years", "B1", "credit_card", "2000"],
        ["5 years", "B1", "credit_card", "9999"],
    ]
    base_path = "プロジェクト/架空分析株式会社"
    records = (
        make_csv_record(
            relative_path=f"{base_path}/03.データ/train.csv",
            headers=headers,
            rows=complete_rows,
        ),
        make_csv_record(
            relative_path=f"{base_path}/analysis/data/train.csv",
            headers=headers,
            rows=complete_rows,
        ),
        make_xlsx_record(
            relative_path=f"{base_path}/03.データ/train.xlsx",
            sheet_name="train",
            headers=headers,
            rows=complete_rows,
        ),
        make_csv_record(
            relative_path=f"{base_path}/analysis/artifacts/train_preview.csv",
            headers=headers,
            rows=complete_rows[:1],
        ),
    )
    query = (
        "架空分析株式会社の分析対象データにおいて、term=3 years、grade=B1、"
        "purpose=credit_cardに該当するloan_amntの平均を算出し、四捨五入してください"
    )
    catalog = SourceCatalog(records)

    results = StructuredDataQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert "対象行数: 2" in results[0].text
    assert results[0].metadata["deterministic_answer"] == "1500"
    source_row_ids = results[0].metadata["source_row_ids"]
    assert isinstance(source_row_ids, list)
    assert len({str(row_id).split("#", maxsplit=1)[0] for row_id in source_row_ids}) == 1


def test_structured_data_engine_abstains_from_combining_independent_tables() -> None:
    """同じ列を持つ独立表を暗黙に連結して集計しない。"""
    headers = ["category", "score"]
    base_path = "プロジェクト/架空分析株式会社/03.データ"
    records = (
        make_csv_record(
            relative_path=f"{base_path}/current.csv",
            headers=headers,
            rows=[["A", "10"], ["A", "20"]],
        ),
        make_csv_record(
            relative_path=f"{base_path}/forecast.csv",
            headers=headers,
            rows=[["A", "100"], ["A", "200"]],
        ),
    )
    query = "架空分析株式会社の分析対象データでcategory=Aのscoreの平均を教えてください"
    catalog = SourceCatalog(records)

    results = StructuredDataQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert results == ()


def test_load_structured_rows_rejects_conflicting_duplicate_csv_rows() -> None:
    """同じ原本行へ異なる値が割り当てられた場合は整合性エラーにする。"""
    first = LexicalRecord(
        record_index=0,
        chunk_id="part-1",
        relative_path="dataset/metrics.csv",
        parser_name="delimited_text",
        unit_type="table_rows",
        text="列: id | score\n行2: A | 10",
        locator="row:2",
        metadata={"headers": ["id", "score"]},
    )
    second = LexicalRecord(
        record_index=1,
        chunk_id="part-2",
        relative_path="dataset/metrics.csv",
        parser_name="delimited_text",
        unit_type="table_rows",
        text="列: id | score\n行2: A | 99",
        locator="row:2",
        metadata={"headers": ["id", "score"]},
    )

    with pytest.raises(
        StructuredDataIntegrityError,
        match=r"dataset/metrics.csv#row:2",
    ):
        load_structured_rows((first, second))


def test_structured_data_engine_exposes_xlsx_filter_metadata() -> None:
    """XLSXのAutoFilter条件を表の再計算なしで決定的に返す。"""
    record = LexicalRecord(
        record_index=0,
        chunk_id="xlsx-summary",
        relative_path="案件/train.xlsx",
        parser_name="openpyxl_xlsx",
        unit_type="xlsx_sheet_summary",
        text="シート: train",
        locator="sheet:train",
        metadata={
            "sheet_name": "train",
            "auto_filter": {
                "range": "A1:B10",
                "columns": [
                    {
                        "column_id": 1,
                        "column_name": "status",
                        "criteria": [{"operator": "equal", "value": "active"}],
                    }
                ],
            },
        },
    )

    text = execute_query(
        "train.xlsxのtrainシートでフィルターで抽出されている条件を教えてください",
        record,
    )

    assert '"column_name": "status"' in text
    assert '"value": "active"' in text


def test_structured_data_engine_recomputes_pivot_grouped_average_from_source_rows() -> None:
    """Pivot定義の全行フィールドで元表を再集計し、平均最大の条件を返す。"""
    relative_path = "案件/train.xlsx"
    records = (
        LexicalRecord(
            record_index=0,
            chunk_id="pivot-summary",
            relative_path=relative_path,
            parser_name="openpyxl_xlsx",
            unit_type="xlsx_sheet_summary",
            text="シート: Pivot",
            locator="sheet:Pivot",
            metadata={
                "sheet_name": "Pivot",
                "pivot_tables": [
                    {
                        "source_sheet": "train",
                        "row_fields": [
                            {"field_name": "Attrition"},
                            {"field_name": "Gender"},
                            {"field_name": "EducationField"},
                        ],
                        "data_fields": [
                            {
                                "field_name": "MonthlyIncome",
                                "name": "平均 / MonthlyIncome",
                                "subtotal": "average",
                            }
                        ],
                    }
                ],
            },
        ),
        LexicalRecord(
            record_index=1,
            chunk_id="source-rows",
            relative_path=relative_path,
            parser_name="openpyxl_xlsx",
            unit_type="xlsx_table_rows",
            text=(
                "列: A | B | C | D\n"
                "行1: Attrition | Gender | EducationField | MonthlyIncome\n"
                "行2: No | Female | Human Resources | 100\n"
                "行3: No | Female | Human Resources | 300\n"
                "行4: Yes | Male | Sales | 150"
            ),
            locator="sheet:train/row:1-4",
            metadata={"sheet_name": "train", "header_row_number": 1},
        ),
    )
    catalog = SourceCatalog(records)

    results = StructuredDataQueryEngine(catalog).search(
        "train.xlsxのPivotシートで平均月収が最も高い層の抽出条件を答えてください",
        resolution=catalog.resolve("train.xlsxのPivotシートで平均月収が最も高い層"),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_operation"] == ("xlsx_pivot_grouped_average_argmax")
    assert "抽出条件: Attrition=No、Gender=Female、EducationField=Human Resources" in (
        results[0].text
    )
    assert "最大平均: 200" in results[0].text
    assert results[0].metadata["deterministic_answer"] == (
        "Attrition=No、Gender=Female、EducationField=Human Resources"
        "で抽出されたデータに対する平均 / MonthlyIncome"
    )
    assert results[0].metadata["output_contract"] == {
        "requested_fields": [
            "Attrition",
            "Gender",
            "EducationField",
            "MonthlyIncome",
        ],
        "response_shape": "scalar",
        "requires_complete_list": True,
        "include_intermediate_values": False,
    }


def test_structured_data_engine_calculates_inclusive_days_between_aliased_events() -> None:
    """用語表のイベント略称を日程表へ対応付け、開始日を含む日数を返す。"""
    group = "プロジェクト/医療法人/"
    records = (
        LexicalRecord(
            record_index=0,
            chunk_id="glossary",
            relative_path="社内管理/用語集.docx",
            parser_name="docling_docx",
            unit_type="table_rows",
            text=(
                "行2: 医療法人 | MINAMINO | 主略称\n"
                "行3: スケジュール | PL | Plan\n"
                "行4: キックオフ | M01 | 会議ID\n"
                "行5: 最終報告書 | FR | Final Report"
            ),
            locator="table:1",
            metadata={},
        ),
        LexicalRecord(
            record_index=1,
            chunk_id="schedule",
            relative_path=f"{group}02.計画/スケジュール.xlsx",
            parser_name="openpyxl_xlsx",
            unit_type="xlsx_table_rows",
            text=(
                "列: A | B | C | D\n"
                "行1: タスク名 | 開始日 | 関連会議 | 成果物\n"
                "行2: キックオフ実施 | 2025-04-03T00:00:00 | キックオフ | 議事録\n"
                "行3: 最終成果物提出・最終報告会 | 2025-05-15T00:00:00 | 最終報告会 | 最終報告書"
            ),
            locator="sheet:計画/row:1-3",
            metadata={"sheet_name": "計画", "header_row_number": 1},
        ),
        LexicalRecord(
            record_index=2,
            chunk_id="other-group",
            relative_path="プロジェクト/別法人/資料.txt",
            parser_name="plain_text",
            unit_type="text",
            text="別案件",
            locator=None,
            metadata={},
        ),
    )
    catalog = SourceCatalog(records)
    query = "MINAMINOのPLでM01当日を1日目としたM01の日からFR実施までの日数は何日ですか"

    results = StructuredDataQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_operation"] == "timeline_day_difference"
    assert "開始イベント: M01 (キックオフ) = 2025-04-03" in results[0].text
    assert "終了イベント: FR (最終報告書) = 2025-05-15" in results[0].text
    assert "日数: 43日" in results[0].text


def test_structured_data_engine_reports_person_absent_from_assignment_columns() -> None:
    """担当者表が存在し、対象者が全行にいない場合だけ未アサインと判定する。"""
    relative_path = "プロジェクト/株式会社青葉バイオメディカル機器/計画.xlsx"
    records = (
        LexicalRecord(
            record_index=0,
            chunk_id="assignments",
            relative_path=relative_path,
            parser_name="openpyxl_xlsx",
            unit_type="xlsx_table_rows",
            text=(
                "列: A | B | C\n"
                "行1: タスク名 | 担当者 | 役割\n"
                "行2: 分析 | 佐藤 花子 | 分析担当\n"
                "行3: レビュー | 高橋 太郎 | レビュー担当"
            ),
            locator="sheet:体制/row:1-3",
            metadata={"sheet_name": "体制", "header_row_number": 1},
        ),
        LexicalRecord(
            record_index=1,
            chunk_id="other",
            relative_path="プロジェクト/別組織/計画.xlsx",
            parser_name="openpyxl_xlsx",
            unit_type="xlsx_table_rows",
            text="列: A\n行1: 担当者\n行2: 鈴木 美咲",
            locator="sheet:体制/row:1-2",
            metadata={"sheet_name": "体制", "header_row_number": 1},
        ),
    )
    catalog = SourceCatalog(records)
    query = "青葉バイオメディカル機器案件で鈴木 美咲さんはどの役割としてアサインされていますか"

    results = StructuredDataQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_operation"] == "assignment_membership"
    assert results[0].metadata["deterministic_answer"] == "アサインされていない"
    assert "判定: アサインされていない" in results[0].text
    assert results[0].relative_path == relative_path


def test_structured_data_engine_promotes_header_after_merged_title_and_filters_rows() -> None:
    """結合セル相当の表題行を飛ばし、次行の列名でカテゴリ行を全件抽出する。"""
    relative_path = "プロジェクト/架空案件/02.計画/スケジュール.xlsx"
    record = LexicalRecord(
        record_index=0,
        chunk_id="schedule",
        relative_path=relative_path,
        parser_name="openpyxl_xlsx",
        unit_type="xlsx_table_rows",
        text=(
            "列: A | B | C\n"
            "行1: WBSタスク一覧 |  | \n"
            "行2: タスクID | フェーズ | 担当者\n"
            "行3: T01 | 1. 準備 | 佐藤 花子\n"
            "行4: T02 | 2. 探索的分析・仮説整理 | 高橋 太郎\n"
            "行5: T03 | 2. 探索的分析・仮説整理 | 鈴木 美咲"
        ),
        locator="sheet:計画/range:A1:C5",
        metadata={"sheet_name": "計画", "header_row_number": None},
    )
    catalog = SourceCatalog((record,))
    query = (
        "スケジュール.xlsxで探索的分析・仮説整理フェーズに一致するタスクIDをすべて挙げてください"
    )

    results = StructuredDataQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_operation"] == "categorical_table_lookup"
    assert results[0].metadata["deterministic_answer"] == "T02、T03"
    assert results[0].metadata["source_locators"] == [
        "sheet:計画/row:4",
        "sheet:計画/row:5",
    ]
