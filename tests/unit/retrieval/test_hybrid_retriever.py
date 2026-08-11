"""DenseとBM25のハイブリッド検索テスト。"""

import pytest

from signate_drive_rag.retrieval import HybridRetriever, SearchInputError, SearchResult
from signate_drive_rag.retrieval.evidence_graph import build_evidence_graph
from signate_drive_rag.retrieval.models import LexicalRecord
from signate_drive_rag.retrieval.relation_graph import build_document_relation_graph


class FakeRetriever:
    """固定順位を返し、要求候補数を記録するRetriever。"""

    def __init__(self, results: tuple[SearchResult, ...]) -> None:
        self.results = results
        self.requested_top_k: list[int] = []

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """固定結果をtop_kまで返す。"""
        self.requested_top_k.append(top_k)
        return self.results[:top_k]


def result(
    chunk_id: str,
    *,
    rank: int,
    relative_path: str,
    channel: str,
    text: str | None = None,
) -> SearchResult:
    """テスト用検索結果を作る。"""
    return SearchResult(
        rank=rank,
        chunk_id=chunk_id,
        relative_path=relative_path,
        locator=f"item:{rank}",
        parser_name="plain_text",
        unit_type="text",
        score=1.0 / rank,
        channel_ranks={channel: rank},
        text=text or f"{chunk_id} text",
        metadata={},
    )


def test_hybrid_retriever_fuses_dense_and_bm25_without_duplicates() -> None:
    """両検索器に現れるchunkを1件へ統合し、外側順位を保持する。"""
    dense = FakeRetriever(
        (
            result("dense-only", rank=1, relative_path="資料/a.txt", channel="dense"),
            result("both", rank=2, relative_path="資料/b.txt", channel="dense"),
        )
    )
    bm25 = FakeRetriever(
        (
            result("bm25-only", rank=1, relative_path="資料/c.txt", channel="content_word"),
            result("both", rank=2, relative_path="資料/b.txt", channel="content_word"),
        )
    )

    results = HybridRetriever(dense, bm25, candidate_multiplier=2).search("質問", top_k=3)

    assert [item.chunk_id for item in results] == ["both", "bm25-only", "dense-only"]
    assert results[0].channel_ranks == {"bm25": 2, "dense": 2}
    assert [item.rank for item in results] == [1, 2, 3]
    assert dense.requested_top_k == [6]
    assert bm25.requested_top_k == [6]


def test_hybrid_retriever_adds_relation_graph_results_as_candidate_only() -> None:
    """版比較質問では関係先をRRF加点せず再ランキング候補へ追加する。"""
    old_path = "プロジェクト/組織A/old/提案書.pptx"
    new_path = "プロジェクト/組織A/提案書.pptx"
    records = (
        LexicalRecord(
            record_index=0,
            chunk_id="old",
            relative_path=old_path,
            parser_name="docling_pptx",
            unit_type="text",
            text="担当者 旧担当",
            locator="slide:1",
            metadata={},
        ),
        LexicalRecord(
            record_index=1,
            chunk_id="new",
            relative_path=new_path,
            parser_name="docling_pptx",
            unit_type="text",
            text="担当者 新担当",
            locator="slide:1",
            metadata={},
        ),
    )
    graph = build_document_relation_graph(records, source_sha256="chunks-sha")
    dense = FakeRetriever((result("old", rank=1, relative_path=old_path, channel="dense"),))
    bm25 = FakeRetriever((result("old", rank=1, relative_path=old_path, channel="content_word"),))

    results = HybridRetriever(
        dense,
        bm25,
        source_records=records,
        relation_graph=graph,
    ).search_candidates("旧版と最新版の担当者を比較してください", top_k=5)

    graph_result = next(item for item in results if item.chunk_id == "new")
    assert graph_result.metadata["candidate_only"] is True
    assert graph_result.metadata["graph_relation"] == "version_variant"
    assert "relation_graph" in graph_result.channel_ranks


def test_hybrid_retriever_prefers_typed_evidence_graph_when_available() -> None:
    """型付きグラフがあれば旧グラフより優先し、候補専用チャネルとして使う。"""
    old_path = "プロジェクト/組織A/old/計画.xlsx"
    new_path = "プロジェクト/組織A/計画.xlsx"
    records = tuple(
        LexicalRecord(
            record_index=index,
            chunk_id=chunk_id,
            relative_path=path,
            parser_name="xlsx",
            unit_type="table_rows",
            text=text,
            locator="sheet:集計/table:1/rows:2-2",
            metadata={"sheet_name": "集計", "source_locator": "table:1/rows:2-2"},
        )
        for index, (chunk_id, path, text) in enumerate(
            (("old", old_path, "売上 90"), ("new", new_path, "売上 120"))
        )
    )
    relation_graph = build_document_relation_graph(records, source_sha256="chunks-sha")
    evidence_graph = build_evidence_graph(records, source_sha256="chunks-sha")
    dense = FakeRetriever((result("old", rank=1, relative_path=old_path, channel="dense"),))
    bm25 = FakeRetriever((result("old", rank=1, relative_path=old_path, channel="content_word"),))

    results = HybridRetriever(
        dense,
        bm25,
        source_records=records,
        relation_graph=relation_graph,
        evidence_graph=evidence_graph,
    ).search_candidates("旧版と最新版の表で売上を比較してください", top_k=5)

    graph_result = next(item for item in results if item.chunk_id == "new")
    assert graph_result.metadata["candidate_only"] is True
    assert graph_result.metadata["graph_node_types"] == ["sheet", "table"]
    assert "evidence_graph" in graph_result.channel_ranks
    assert "relation_graph" not in graph_result.channel_ranks


def test_hybrid_retriever_prioritizes_explicit_japanese_filename() -> None:
    """質問に明示された日本語basenameをpathチャネルで優先する。"""
    dense = FakeRetriever(
        (
            result("other", rank=1, relative_path="別案件/報告書.pdf", channel="dense"),
            result(
                "target",
                rank=2,
                relative_path="対象案件/最終報告書.pdf",
                channel="dense",
            ),
        )
    )
    bm25 = FakeRetriever(
        (
            result("other", rank=1, relative_path="別案件/報告書.pdf", channel="content_word"),
            result(
                "target",
                rank=2,
                relative_path="対象案件/最終報告書.pdf",
                channel="content_word",
            ),
        )
    )

    results = HybridRetriever(dense, bm25).search(
        "最終報告書.pdfに記載された値は何ですか",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "target"
    assert results[0].channel_ranks == {"bm25": 2, "dense": 2, "path": 1}
    assert results[1].chunk_id == "other"
    assert "path" not in results[1].channel_ranks


def test_hybrid_retriever_filters_by_source_label_and_filename_together() -> None:
    """組織名と同名ファイルを同時に満たす原本だけへ候補を絞る。"""
    dense = FakeRetriever(
        (
            result(
                "wrong-project",
                rank=1,
                relative_path="株式会社別組織/分析/modeling.py",
                channel="dense",
            ),
            result(
                "wrong-file",
                rank=2,
                relative_path="株式会社対象組織/分析/features.py",
                channel="dense",
            ),
            result(
                "target",
                rank=3,
                relative_path="株式会社対象組織/分析/modeling.py",
                channel="dense",
            ),
        )
    )
    bm25 = FakeRetriever(dense.results)

    results = HybridRetriever(dense, bm25).search(
        "対象組織のmodeling.pyにある設定を答えてください",
        top_k=3,
    )

    assert [item.chunk_id for item in results] == ["target"]
    assert results[0].channel_ranks["path"] == 1


def test_hybrid_retriever_keeps_rankings_without_resolvable_source_hint() -> None:
    """候補パスで解決できない略称だけでは検索結果を捨てない。"""
    dense = FakeRetriever((result("dense", rank=1, relative_path="案件/a.txt", channel="dense"),))
    bm25 = FakeRetriever(
        (result("bm25", rank=1, relative_path="案件/b.txt", channel="content_word"),)
    )

    results = HybridRetriever(dense, bm25).search("ABCの担当者は誰ですか", top_k=2)

    assert {item.chunk_id for item in results} == {"dense", "bm25"}


def test_hybrid_retriever_soft_boosts_source_label_without_filtering() -> None:
    """組織名だけの一致は他候補を除外せず、path順位として加点する。"""
    dense = FakeRetriever(
        (
            result("other", rank=1, relative_path="別組織/契約.txt", channel="dense"),
            result("target", rank=2, relative_path="対象組織/契約.txt", channel="dense"),
        )
    )
    bm25 = FakeRetriever(
        (
            result("other", rank=1, relative_path="別組織/契約.txt", channel="content_word"),
            result(
                "target",
                rank=2,
                relative_path="対象組織/契約.txt",
                channel="content_word",
            ),
        )
    )

    results = HybridRetriever(dense, bm25).search(
        "対象組織の契約金額を答えてください",
        top_k=2,
    )

    assert [item.chunk_id for item in results] == ["target", "other"]
    assert results[0].channel_ranks == {"bm25": 2, "dense": 2, "path": 1}
    assert "path" not in results[1].channel_ranks


def test_hybrid_retriever_is_deterministic_and_validates_options() -> None:
    """同点順位を再現し、不正な検索条件を拒否する。"""
    dense = FakeRetriever(())
    bm25 = FakeRetriever(())
    retriever = HybridRetriever(dense, bm25)

    assert retriever.search("質問", top_k=10) == ()
    with pytest.raises(SearchInputError):
        retriever.search(" ", top_k=10)
    with pytest.raises(ValueError):
        retriever.search("質問", top_k=0)
    with pytest.raises(ValueError):
        HybridRetriever(dense, bm25, candidate_multiplier=0)
    with pytest.raises(ValueError):
        HybridRetriever(dense, bm25, rrf_k=0)


def test_hybrid_retriever_searches_explicit_source_without_retriever_candidates() -> None:
    """通常検索が0件でも、明示ファイルの全recordから内部候補を返す。"""
    source_records = (
        LexicalRecord(
            record_index=0,
            chunk_id="source-only",
            relative_path="案件/modeling.py",
            parser_name="plain_text",
            unit_type="text",
            text="sparse_output = False",
            locator="line:10-12",
            metadata={},
        ),
    )

    results = HybridRetriever(
        FakeRetriever(()),
        FakeRetriever(()),
        source_records=source_records,
    ).search(
        "modeling.pyのsparse_output条件を答えてください",
        top_k=3,
    )

    assert [result.chunk_id for result in results] == ["source-only"]
    assert results[0].channel_ranks["source_file"] == 1


def test_hybrid_retriever_prioritizes_strong_path_over_weak_consensus() -> None:
    """低順位の多チャネル一致よりpath上位の候補を優先する。"""
    dense = FakeRetriever(
        tuple(
            [
                result(
                    f"dense-{rank}",
                    rank=rank,
                    relative_path=f"別案件/{rank}.txt",
                    channel="dense",
                )
                for rank in range(1, 6)
            ]
            + [
                result(
                    "weak-consensus",
                    rank=6,
                    relative_path="対象組織/分析/modeling.py",
                    channel="dense",
                )
            ]
        )
    )
    bm25 = FakeRetriever(
        (
            result(
                "strong-path",
                rank=1,
                relative_path="対象組織/分析/modeling.py",
                channel="content_word",
            ),
            result(
                "weak-consensus",
                rank=2,
                relative_path="対象組織/分析/modeling.py",
                channel="content_word",
            ),
        )
    )

    results = HybridRetriever(dense, bm25).search(
        "対象組織のmodeling.pyを確認してください",
        top_k=2,
    )

    assert results[0].chunk_id == "strong-path"
    assert results[0].channel_ranks["path"] == 1


def test_hybrid_retriever_resolves_alias_from_candidate_content_group() -> None:
    """候補本文の略称を同じ原本グループへ伝播し、同名ファイルを絞り込む。"""
    dense = FakeRetriever(
        (
            result(
                "wrong-file",
                rank=1,
                relative_path="プロジェクト/別組織/notebooks/01_eda.ipynb",
                channel="dense",
            ),
            result(
                "target-file",
                rank=2,
                relative_path="プロジェクト/対象組織/notebooks/01_eda.ipynb",
                channel="dense",
            ),
            result(
                "target-alias",
                rank=3,
                relative_path="プロジェクト/対象組織/README.md",
                channel="dense",
                text="AOSHIO 分析プロジェクト",
            ),
        )
    )
    bm25 = FakeRetriever(dense.results)

    results = HybridRetriever(dense, bm25).search(
        "AOSHIOのNB01_eda.ipynbを確認してください",
        top_k=3,
    )

    assert [item.chunk_id for item in results] == ["target-file"]


def test_hybrid_retriever_resolves_alias_from_index_document_content() -> None:
    """索引内の略称対応記述から正式組織名を解決し、同名原本を区別する。"""
    dense = FakeRetriever(
        (
            result(
                "wrong-file",
                rank=1,
                relative_path="プロジェクト/株式会社別組織/notebooks/NB01_eda.ipynb",
                channel="dense",
            ),
            result(
                "target-file",
                rank=2,
                relative_path="プロジェクト/株式会社対象組織/notebooks/NB01_eda.ipynb",
                channel="dense",
            ),
        )
    )
    bm25 = FakeRetriever(dense.results)
    source_records = (
        LexicalRecord(
            record_index=0,
            chunk_id="glossary",
            relative_path="社内管理/用語集.docx",
            parser_name="docx",
            unit_type="table_rows",
            text="株式会社対象組織 | AOSHIO | 対象組織の正式略称",
            locator="table:1/row:2",
            metadata={},
        ),
    )

    results = HybridRetriever(
        dense,
        bm25,
        source_records=source_records,
    ).search(
        "AOSHIOのNB01_eda.ipynbを確認してください",
        top_k=2,
    )

    assert [item.chunk_id for item in results] == ["target-file"]


def test_hybrid_retriever_does_not_spread_direct_source_match_to_other_groups() -> None:
    """正式名称の直接一致を、同じ親ディレクトリにある別組織へ伝播しない。"""
    dense = FakeRetriever(
        (
            result(
                "wrong-file",
                rank=1,
                relative_path="プロジェクト/株式会社別組織/分析/modeling.py",
                channel="dense",
            ),
            result(
                "target-file",
                rank=2,
                relative_path="プロジェクト/株式会社対象組織/分析/modeling.py",
                channel="dense",
                text="株式会社対象組織の分析コード",
            ),
            result(
                "glossary",
                rank=3,
                relative_path="社内管理/用語集.docx",
                channel="dense",
                text="株式会社対象組織 | 対象組織",
            ),
        )
    )
    bm25 = FakeRetriever(dense.results)

    results = HybridRetriever(dense, bm25).search(
        "株式会社対象組織のmodeling.pyを確認してください",
        top_k=3,
    )

    assert [item.chunk_id for item in results] == ["target-file"]


def test_hybrid_retriever_resolves_alias_per_root_when_candidate_roots_differ() -> None:
    """管理文書が候補に混在しても、略称を対象組織の階層だけへ伝播する。"""
    dense = FakeRetriever(
        (
            result(
                "wrong-file",
                rank=1,
                relative_path="プロジェクト/株式会社別組織/notebooks/NB01_eda.ipynb",
                channel="dense",
            ),
            result(
                "target-file",
                rank=2,
                relative_path="プロジェクト/株式会社対象組織/notebooks/NB01_eda.ipynb",
                channel="dense",
            ),
            result(
                "target-alias",
                rank=3,
                relative_path="プロジェクト/株式会社対象組織/README.md",
                channel="dense",
                text="AOSHIO 分析プロジェクト",
            ),
            result(
                "glossary",
                rank=4,
                relative_path="社内管理/用語集.docx",
                channel="dense",
                text="AOSHIOは社内で使用する略称です",
            ),
        )
    )
    bm25 = FakeRetriever(dense.results)

    results = HybridRetriever(dense, bm25).search(
        "AOSHIOのNB01_eda.ipynbを確認してください",
        top_k=4,
    )

    assert [item.chunk_id for item in results] == ["target-file"]


def test_hybrid_retriever_adds_python_ast_result_as_independent_channel() -> None:
    """明示Python原本の条件解析結果を通常検索に依存せず候補へ加える。"""
    source = 'enabled = mode != "batch"\n'
    source_records = (
        LexicalRecord(
            record_index=0,
            chunk_id="settings-source",
            relative_path="src/settings.py",
            parser_name="plain_text",
            unit_type="text",
            text=source,
            locator="line:1",
            metadata={"start_character": 0, "end_character": len(source)},
        ),
    )

    results = HybridRetriever(
        FakeRetriever(()),
        FakeRetriever(()),
        source_records=source_records,
    ).search(
        "settings.pyでenabledがFalseになるmodeは何ですか",
        top_k=5,
    )

    ast_results = [
        result
        for result in results
        if result.metadata.get("deterministic_operation") == "python_ast_boolean_condition"
    ]
    assert len(ast_results) == 1
    assert ast_results[0].metadata["deterministic_answer"] == "batch"
    assert ast_results[0].channel_ranks["code_analysis"] == 1


def test_hybrid_retriever_adds_styled_text_result_as_independent_channel() -> None:
    """明示位置の文字装飾結果を通常検索に依存せず候補へ加える。"""
    source_records = (
        LexicalRecord(
            record_index=0,
            chunk_id="styled-source",
            relative_path="プロジェクト/架空分析株式会社/00.提案/提案書.pptx",
            parser_name="docling_pptx",
            unit_type="pptx_slide_text",
            text="1. データ理解・EDA",
            locator="slide:7/item:108",
            metadata={
                "slide_number": 7,
                "styled_text": [
                    {
                        "font_color_name": "white",
                        "highlight_color_name": "red",
                        "text": "1. データ理解・EDA",
                    }
                ],
            },
        ),
    )

    results = HybridRetriever(
        FakeRetriever(()),
        FakeRetriever(()),
        source_records=source_records,
    ).search(
        "架空分析株式会社の提案書P7で赤く強調された文字列を教えてください",
        top_k=5,
    )

    style_results = [
        result
        for result in results
        if result.metadata.get("deterministic_operation") == "styled_text_at_location"
    ]
    assert len(style_results) == 1
    assert style_results[0].metadata["deterministic_answer"] == "1. データ理解・EDA"
    assert style_results[0].channel_ranks["style_extraction"] == 1


def test_hybrid_retriever_adds_heading_chapter_result_as_independent_channel() -> None:
    """明示対象の見出し章番号を通常検索に依存しない候補へ加える。"""
    source_records = (
        LexicalRecord(
            record_index=0,
            chunk_id="contract-source",
            relative_path="プロジェクト/株式会社東都人材基盤/01.契約/契約書.docx",
            parser_name="docling_docx",
            unit_type="docx_paragraph",
            text="本業務の対象データ、前提および制約は以下のとおりとする。",
            locator="item:33",
            metadata={"heading_path": ["データ分析業務委託契約書", "3. 業務範囲"]},
        ),
    )

    results = HybridRetriever(
        FakeRetriever(()),
        FakeRetriever(()),
        source_records=source_records,
    ).search(
        "東都の契約書で「本業務の対象データ、前提および制約」の章番号を答えてください",
        top_k=5,
    )

    structural_results = [
        result
        for result in results
        if result.metadata.get("deterministic_operation") == "heading_chapter_number"
    ]
    assert len(structural_results) == 1
    assert structural_results[0].metadata["deterministic_answer"] == "3"
    assert structural_results[0].channel_ranks["structural_query"] == 1


def test_hybrid_retriever_searches_inside_inferred_document_candidates() -> None:
    """通常検索で選ばれた原本の内部から直接未取得チャンクを補う。"""
    seed = result(
        "seed",
        rank=1,
        relative_path="資料/operations.md",
        channel="dense",
        text="運用指標の概要",
    )
    source_records = (
        LexicalRecord(
            record_index=0,
            chunk_id="seed",
            relative_path="資料/operations.md",
            parser_name="markdown",
            unit_type="markdown_section",
            text="運用指標の概要",
            locator="section:1",
            metadata={"heading_path": ["運用指標"]},
        ),
        LexicalRecord(
            record_index=1,
            chunk_id="definition",
            relative_path="資料/operations.md",
            parser_name="markdown",
            unit_type="markdown_section",
            text="継続率は契約を更新した利用者の割合です。",
            locator="section:2",
            metadata={"heading_path": ["運用指標", "継続率"]},
        ),
    )

    retriever = HybridRetriever(
        FakeRetriever((seed,)),
        FakeRetriever((seed,)),
        source_records=source_records,
    )

    primary_results = retriever.search("継続率の定義を教えてください", top_k=3)
    results = retriever.search_candidates("継続率の定義を教えてください", top_k=3)

    assert [result.chunk_id for result in primary_results] == ["seed"]
    definition = next(result for result in results if result.chunk_id == "definition")
    assert definition.channel_ranks["document_internal"] >= 1
    assert "document" not in definition.channel_ranks
    assert definition.score == 0.0
    assert definition.metadata["candidate_only"] is True
    assert definition.metadata["source_relation"] == "retrieval_candidate"


def test_hybrid_retriever_keeps_neighbor_as_reranking_candidate_only() -> None:
    """前後チャンクは通常順位へ加点せず、再ランキング候補だけへ追加する。"""
    source_records = tuple(
        LexicalRecord(
            record_index=index,
            chunk_id="seed" if index == 50 else f"record-{index}",
            relative_path="資料/long.md",
            parser_name="markdown",
            unit_type="markdown_section",
            text="重要な質問" if index == 50 else f"補足情報 {index}",
            locator=f"section:{index}",
            metadata={},
        )
        for index in range(52)
    )
    seed = result(
        "seed",
        rank=1,
        relative_path="資料/long.md",
        channel="dense",
        text="重要な質問",
    )
    retriever = HybridRetriever(
        FakeRetriever((seed,)),
        FakeRetriever((seed,)),
        source_records=source_records,
    )

    primary_results = retriever.search("重要な質問の詳細を教えてください", top_k=10)
    candidate_results = retriever.search_candidates(
        "重要な質問の詳細を教えてください",
        top_k=10,
    )

    assert [search_result.chunk_id for search_result in primary_results] == ["seed"]
    neighbor = next(
        search_result
        for search_result in candidate_results
        if "neighbor" in search_result.channel_ranks
    )
    assert neighbor.chunk_id == "record-49"
    assert neighbor.score == 0.0
    assert neighbor.metadata["candidate_only"] is True
