"""質問中の原本手掛かり抽出とパス照合のテスト。"""

from signate_drive_rag.retrieval.source_hints import (
    extract_query_source_hints,
    match_source_path,
)


def test_source_hints_match_japanese_organization_and_filename() -> None:
    """日本語組織名と明示ファイル名を同じパスで照合できる。"""
    hints = extract_query_source_hints("対象組織の modeling.py にある設定を答えてください")

    match = match_source_path(
        hints,
        "プロジェクト/株式会社対象組織/分析/modeling.py",
    )

    assert hints.source_label == "対象組織"
    assert hints.requires_source_label_match
    assert match.source_label_matches
    assert match.filename_matches
    assert match.extension_matches


def test_source_hints_treat_short_latin_label_as_optional_alias() -> None:
    """短い英字略称はパス上の正式名と機械的に同一視しない。"""
    hints = extract_query_source_hints("ABCの figure_01.png を確認してください")

    match = match_source_path(
        hints,
        "プロジェクト/株式会社対象組織/figures/figure_01.png",
    )

    assert not hints.requires_source_label_match
    assert not match.source_label_matches
    assert match.filename_matches


def test_source_hints_treat_uppercase_latin_project_alias_as_optional() -> None:
    """大文字英字の案件略称は長さだけで正式パスとの一致を必須にしない。"""
    hints = extract_query_source_hints("MINAMINOのPLを確認してください")

    assert not hints.requires_source_label_match


def test_source_hints_stop_label_at_project_expression() -> None:
    """後続する一般的な「人の」を組織名の一部へ取り込まない。"""
    hints = extract_query_source_hints("対象組織案件で分析設計を担当する人の名前を答えてください")

    assert hints.source_label == "対象組織"


def test_source_hints_extract_ascii_filename_after_japanese_description() -> None:
    """日本語の説明に連結されたASCIIファイル名を独立して照合する。"""
    hints = extract_query_source_hints("対象組織の最終分析出力metrics.jsonを確認してください")

    match = match_source_path(hints, "対象組織/analysis_outputs/metrics.json")

    assert "metrics.json" in hints.filenames
    assert match.filename_matches


def test_source_hints_extract_parenthesized_extension() -> None:
    """括弧で指定された拡張子も形式の手掛かりとして保持する。"""
    hints = extract_query_source_hints("月次資料\uff08docx\uff09の内容を確認してください")

    match = match_source_path(hints, "資料/月次資料.docx")

    assert hints.extensions == frozenset({".docx"})
    assert match.extension_matches
