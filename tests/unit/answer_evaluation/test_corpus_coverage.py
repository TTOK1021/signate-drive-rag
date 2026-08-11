"""抽出・チャンク段階の正解根拠保存監査テスト。"""

import json
from pathlib import Path

from signate_drive_rag.answer_evaluation import (
    CorpusCoverageService,
    ReferenceAnswer,
)


def test_corpus_coverage_classifies_storage_and_missing_capabilities(tmp_path: Path) -> None:
    """直接保存、原本内分散、原本間分散、導出、視覚不足を区別する。"""
    references_path = tmp_path / "questions_valid.csv"
    references_path.write_text("index,question,answer\n", encoding="utf-8")
    documents_path = tmp_path / "documents.jsonl"
    _write_jsonl(
        documents_path,
        [
            _document(
                "資料/一覧.txt", [("alpha-one", {"heading_path": ["一覧"]}), ("beta-two", {})]
            ),
            _document("恒一会/提案.txt", [("重視する指標はRecallです。", {})]),
            _document("分散/前半.txt", [("gamma-three", {})]),
            _document("分散/後半.txt", [("delta-four", {})]),
            _document("計算/値.txt", [("内訳は2と3です。", {})]),
            _document("部分/値.txt", [("epsilon-five", {})]),
        ],
    )
    chunks_path = tmp_path / "chunks.jsonl"
    _write_jsonl(
        chunks_path,
        [
            _chunk("資料/一覧.txt", "alpha-one", "line:1"),
            _chunk("資料/一覧.txt", "beta-two", "line:2"),
            _chunk("恒一会/提案.txt", "重視する指標はRecallです。", "line:1"),
            _chunk("分散/前半.txt", "gamma-three", "line:1"),
            _chunk("分散/後半.txt", "delta-four", "line:1"),
            _chunk("計算/値.txt", "内訳は2と3です。", "line:1"),
            _chunk("部分/値.txt", "epsilon-five", "line:1"),
        ],
    )
    references = (
        ReferenceAnswer(0, "資料の項目をすべて答えてください。", "alpha-one、beta-two"),
        ReferenceAnswer(1, "恒一会の提案で指標を答えてください。", "Recall"),
        ReferenceAnswer(2, "分散資料の項目をすべて答えてください。", "gamma-three、delta-four"),
        ReferenceAnswer(3, "値の合計を計算してください。", "5"),
        ReferenceAnswer(4, "図で最も低い日は何日ですか。", "20日"),
        ReferenceAnswer(5, "部分資料の項目を答えてください。", "epsilon-five、zeta-six"),
        ReferenceAnswer(6, "未収録の状態を答えてください。", "not-recorded"),
        ReferenceAnswer(
            7,
            "案件で対象者はどこへアサインされていますか。",
            "アサインされていない",
        ),
    )

    result = CorpusCoverageService().audit(
        references,
        documents_path=documents_path,
        chunks_path=chunks_path,
        references_path=references_path,
    )

    assert [item.status for item in result.items] == [
        "same_document",
        "direct_chunk",
        "distributed_documents",
        "derivation_required",
        "visual_relation_required",
        "partial_evidence",
        "not_found",
        "derivation_required",
    ]
    assert result.items[0].metadata_signals == ("heading_path",)
    assert result.items[1].source_aligned_direct_hit is True
    assert result.items[5].corpus_coverage == 0.5
    assert result.summary.question_count == 8
    assert result.summary.by_status["direct_chunk"] == 1
    assert result.summary.by_recommended_capability == {
        "cross_document_join": 1,
        "deterministic_calculation": 1,
        "parser_coverage_review": 1,
        "relation_preserving_extraction": 1,
        "set_membership_operation": 1,
        "visual_relation_extraction": 1,
    }


def test_corpus_coverage_accepts_visual_text_only_with_matching_style_metadata(
    tmp_path: Path,
) -> None:
    """正解文字列自身の色メタデータがある場合だけ視覚関係を保存済みとする。"""
    references_path = tmp_path / "questions_valid.csv"
    references_path.write_text("index,question,answer\n", encoding="utf-8")
    documents_path = tmp_path / "documents.jsonl"
    _write_jsonl(
        documents_path,
        [
            _document(
                "資料/提案.pptx",
                [
                    (
                        "重要項目",
                        {
                            "styled_text": [
                                {
                                    "text": "重要項目",
                                    "highlight_color_name": "red",
                                }
                            ]
                        },
                    )
                ],
            )
        ],
    )
    chunks_path = tmp_path / "chunks.jsonl"
    _write_jsonl(chunks_path, [_chunk("資料/提案.pptx", "重要項目", "slide:1")])

    result = CorpusCoverageService().audit(
        (ReferenceAnswer(0, "資料で赤で強調された文字は何ですか。", "重要項目"),),
        documents_path=documents_path,
        chunks_path=chunks_path,
        references_path=references_path,
    )

    assert result.items[0].status == "direct_chunk"
    assert result.items[0].metadata_signals == ("highlight_color_name",)


def _document(relative_path: str, units: list[tuple[str, dict[str, object]]]) -> dict[str, object]:
    return {
        "source": {"relative_path": relative_path},
        "parser_name": "plain_text",
        "units": [
            {
                "unit_type": "text",
                "text": text,
                "locator": f"line:{index}",
                "metadata": metadata,
            }
            for index, (text, metadata) in enumerate(units, start=1)
        ],
    }


def _chunk(relative_path: str, text: str, locator: str) -> dict[str, object]:
    return {
        "relative_path": relative_path,
        "parser_name": "plain_text",
        "unit_type": "text",
        "text": text,
        "locator": locator,
    }


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
