"""旧版・最新版の決定的な表比較のテスト。"""

from signate_drive_rag.retrieval.models import LexicalRecord
from signate_drive_rag.retrieval.source_catalog import (
    VERSION_VARIANT_RELATION,
    SourceCatalog,
    SourceResolution,
)
from signate_drive_rag.retrieval.version_comparison import VersionComparisonQueryEngine


def test_version_comparison_engine_returns_changed_table_cell() -> None:
    """同じ表行で変更されたセルを変更前・変更後の順に返す。"""
    old_path = "案件/提案/old/提案書.pptx"
    new_path = "案件/提案/提案書.pptx"
    records = (
        _table_record(
            old_path,
            "old",
            "列: 役割 | 氏名 | 主担当\n"
            "行2: PM | 佐藤 花子 | 進行管理\n"
            "行3: QAレビューア | 池田 直哉 | 品質確認",
        ),
        _table_record(
            new_path,
            "new",
            "列: 役割 | 氏名 | 主担当\n"
            "行2: PM | 佐藤 花子 | 進行管理\n"
            "行3: QAレビューア | 小林 直樹 | 品質確認",
        ),
    )
    resolution = SourceResolution(
        primary_paths=(new_path,),
        related_paths=(old_path,),
        relation_by_path={
            new_path: "primary_stem",
            old_path: VERSION_VARIANT_RELATION,
        },
    )

    results = VersionComparisonQueryEngine(SourceCatalog(records)).search(
        "提案書のoldフォルダ内の旧版と最新版を比較し、変更前と変更後を答えてください",
        resolution=resolution,
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_operation"] == "version_table_diff"
    assert results[0].metadata["deterministic_answer"] == (
        "QAレビューア\uff1a池田 直哉 → 小林 直樹"
    )
    assert results[0].relative_path == new_path


def test_version_comparison_engine_skips_non_comparison_query() -> None:
    """版比較を求めない通常質問には決定的な差分結果を混ぜない。"""
    path = "案件/提案/提案書.pptx"
    catalog = SourceCatalog((_table_record(path, "new", "列: 項目 | 値\n行2: A | 1"),))

    results = VersionComparisonQueryEngine(catalog).search(
        "提案書の項目Aを教えてください",
        resolution=SourceResolution(
            primary_paths=(path,),
            related_paths=(),
            relation_by_path={path: "primary_stem"},
        ),
    )

    assert results == ()


def _table_record(path: str, chunk_id: str, text: str) -> LexicalRecord:
    """版比較テスト用の表recordを作る。"""
    return LexicalRecord(
        record_index=0,
        chunk_id=chunk_id,
        relative_path=path,
        parser_name="docling_pptx",
        unit_type="table_rows",
        text=text,
        locator="slide:1/table:1/row:2-3",
        metadata={"source_locator": "slide:1/table:1"},
    )
