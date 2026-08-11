"""原本先行検索と関連ファイル解決のテスト。"""

from signate_drive_rag.retrieval import LexicalRecord, SourceCatalog


def make_record(
    chunk_id: str,
    relative_path: str,
    text: str,
    *,
    record_index: int,
) -> LexicalRecord:
    """原本カタログ用の最小recordを作る。"""
    return LexicalRecord(
        record_index=record_index,
        chunk_id=chunk_id,
        relative_path=relative_path,
        parser_name="plain_text",
        unit_type="text",
        text=text,
        locator=f"item:{record_index}",
        metadata={},
    )


def test_source_catalog_searches_inside_explicit_file_without_retriever_candidates() -> None:
    """Dense・BM25候補がなくても、明示ファイル名から原本内部を検索できる。"""
    catalog = SourceCatalog(
        (
            make_record("target-1", "案件/分析.py", "前処理の説明", record_index=0),
            make_record("target-2", "案件/分析.py", "model_typeごとの条件", record_index=1),
            make_record("other", "別案件/報告.md", "model_type", record_index=2),
        )
    )

    resolution = catalog.resolve("分析.pyのmodel_type条件を確認してください")
    results = catalog.search(
        "分析.pyのmodel_type条件を確認してください",
        top_k=2,
        resolution=resolution,
    )

    assert resolution.primary_paths == ("案件/分析.py",)
    assert [result.chunk_id for result in results] == ["target-2", "target-1"]
    assert all(result.relative_path == "案件/分析.py" for result in results)


def test_source_catalog_links_notebook_to_generated_image() -> None:
    """Notebook本文に記録された生成画像を双方向の関連原本として解決する。"""
    catalog = SourceCatalog(
        (
            make_record(
                "notebook",
                "案件/notebooks/分析.ipynb",
                "plt.savefig('figure_06.png')",
                record_index=0,
            ),
            make_record(
                "image",
                "案件/notebooks/figure_06.png",
                "OCRで抽出したグラフ",
                record_index=1,
            ),
        )
    )

    resolution = catalog.resolve("figure_06.pngのグラフを確認してください")

    assert resolution.primary_paths == ("案件/notebooks/figure_06.png",)
    assert resolution.related_paths == ("案件/notebooks/分析.ipynb",)
    assert resolution.relation_by_path["案件/notebooks/分析.ipynb"] == ("notebook_generated_image")


def test_source_catalog_links_latest_and_old_versions() -> None:
    """同じ原本名の最新版を主原本とし、old配下を比較対象へリンクする。"""
    catalog = SourceCatalog(
        (
            make_record("latest", "案件/提案/提案書.docx", "最新版", record_index=0),
            make_record("old", "案件/提案/old/提案書.docx", "旧版", record_index=1),
        )
    )

    resolution = catalog.resolve("提案書.docxの最新版と旧版を比較してください")

    assert resolution.primary_paths == ("案件/提案/提案書.docx",)
    assert resolution.related_paths == ("案件/提案/old/提案書.docx",)
    assert resolution.relation_by_path["案件/提案/old/提案書.docx"] == "version_variant"


def test_source_catalog_resolves_three_character_japanese_stem_without_extension() -> None:
    """日本語の短い文書種別名を同じ組織内の他原本と区別して解決する。"""
    catalog = SourceCatalog(
        (
            make_record("latest", "案件/提案/提案書.pptx", "最新版", record_index=0),
            make_record("old", "案件/提案/old/提案書.pptx", "旧版", record_index=1),
            make_record("contract", "案件/契約/契約書.docx", "契約", record_index=2),
        )
    )

    resolution = catalog.resolve("提案書の旧版と最新版を比較してください")

    assert resolution.primary_paths == ("案件/提案/提案書.pptx",)
    assert resolution.related_paths == ("案件/提案/old/提案書.pptx",)


def test_source_catalog_resolves_source_alias_from_document_content() -> None:
    """固定辞書を持たず、文書内の正式名・略称対応から案件原本を解決する。"""
    catalog = SourceCatalog(
        (
            make_record(
                "glossary",
                "社内管理/用語集.docx",
                "列: 正式名称 | 主略称\n"
                "行2: 医療法人社団 蒼樹会 みなみ野女性医療センター | MINAMINO",
                record_index=0,
            ),
            make_record(
                "schedule",
                "プロジェクト/医療法人社団 蒼樹会 "
                "みなみ野女性医療センター/02.計画/スケジュール.xlsx",
                "M01とFRの日程",
                record_index=1,
            ),
            make_record(
                "contract",
                "プロジェクト/医療法人社団 蒼樹会 みなみ野女性医療センター/01.契約/契約書.docx",
                "契約条件",
                record_index=2,
            ),
            make_record(
                "other",
                "プロジェクト/別組織/02.計画/スケジュール.xlsx",
                "別案件の日程",
                record_index=3,
            ),
        )
    )

    resolution = catalog.resolve("MINAMINOのPLにおけるM01からFRまでの日数")

    assert resolution.primary_paths == (
        "プロジェクト/医療法人社団 蒼樹会 みなみ野女性医療センター/01.契約/契約書.docx",
        "プロジェクト/医療法人社団 蒼樹会 みなみ野女性医療センター/02.計画/スケジュール.xlsx",
    )
    assert set(resolution.relation_by_path.values()) == {"source_alias"}


def test_source_catalog_expands_query_terms_from_document_table() -> None:
    """文書内の用語対応表から質問中の略称を出現順で正式表現へ展開する。"""
    catalog = SourceCatalog(
        (
            make_record(
                "glossary",
                "社内管理/用語集.docx",
                "列: 正式名称 | 社内用語 | 補足\n"
                "行2: キックオフ | M01 | 会議ID\n"
                "行3: 最終報告書 | FR | Final Report",
                record_index=0,
            ),
        )
    )

    assert catalog.query_alias_expansions("M01の日からFR実施まで") == (
        ("M01", "キックオフ"),
        ("FR", "最終報告書"),
    )


def test_source_catalog_resolves_specific_source_label_without_filename() -> None:
    """十分に具体的な案件名だけが質問にある場合も、その案件の原本群を解決する。"""
    catalog = SourceCatalog(
        (
            make_record(
                "target",
                "プロジェクト/株式会社青葉バイオメディカル機器/計画.xlsx",
                "担当者表",
                record_index=0,
            ),
            make_record(
                "other",
                "プロジェクト/別組織/計画.xlsx",
                "別の担当者表",
                record_index=1,
            ),
        )
    )

    resolution = catalog.resolve("青葉バイオメディカル機器案件において担当者を答えてください")

    assert resolution.primary_paths == ("プロジェクト/株式会社青葉バイオメディカル機器/計画.xlsx",)
    assert set(resolution.relation_by_path.values()) == {"primary_source_label"}
