"""文書見出しに基づく決定的抽出のテスト。"""

from signate_drive_rag.retrieval.models import LexicalRecord
from signate_drive_rag.retrieval.source_catalog import SourceCatalog
from signate_drive_rag.retrieval.structural_query import StructuralQueryEngine


def make_record(
    *,
    relative_path: str,
    text: str,
    heading_path: list[str],
) -> LexicalRecord:
    """見出し階層を持つ検索recordを作る。"""
    return LexicalRecord(
        record_index=0,
        chunk_id=relative_path,
        relative_path=relative_path,
        parser_name="docling_docx",
        unit_type="docx_paragraph",
        text=text,
        locator="item:12",
        metadata={"heading_path": heading_path},
    )


def test_structural_engine_extracts_chapter_number_for_explicit_target_text() -> None:
    """短い組織名でもパスと本文が一致すれば見出しの章番号を返す。"""
    target_path = "プロジェクト/株式会社東都人材基盤/01.契約/契約書.docx"
    records = (
        make_record(
            relative_path=target_path,
            text="本業務の対象データ、前提および制約は以下のとおりとする。",
            heading_path=["データ分析業務委託契約書", "3. 業務範囲"],
        ),
        make_record(
            relative_path="プロジェクト/別組織/01.契約/契約書.docx",
            text="別の記述です。",
            heading_path=["契約書", "7. 補足"],
        ),
    )
    catalog = SourceCatalog(records)
    query = "東都の契約書で「本業務の対象データ、前提および制約」が記載された章番号を答えてください"

    results = StructuralQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].relative_path == target_path
    assert results[0].metadata["deterministic_operation"] == "heading_chapter_number"
    assert results[0].metadata["deterministic_answer"] == "3"


def test_structural_engine_skips_ambiguous_chapter_matches() -> None:
    """同じ対象記述が複数章に存在するときは章番号を推測しない。"""
    relative_path = "プロジェクト/架空株式会社/規程.docx"
    records = (
        make_record(
            relative_path=relative_path,
            text="対象データを定義する。",
            heading_path=["規程", "2. 定義"],
        ),
        LexicalRecord(
            record_index=1,
            chunk_id="second",
            relative_path=relative_path,
            parser_name="docling_docx",
            unit_type="docx_paragraph",
            text="対象データを更新する。",
            locator="item:20",
            metadata={"heading_path": ["規程", "5. 更新"]},
        ),
    )
    catalog = SourceCatalog(records)
    query = "架空株式会社の規程.docxで「対象データ」の章番号を答えてください"

    results = StructuralQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert results == ()
