"""コーパス正解根拠監査の保存テスト。"""

import json
from pathlib import Path

from signate_drive_rag.answer_evaluation import (
    CorpusCoverageHit,
    CorpusCoverageItem,
    CorpusCoverageResult,
    CorpusCoverageSummary,
    save_corpus_coverage_result,
)


def test_save_corpus_coverage_result_writes_deterministic_artifacts(tmp_path: Path) -> None:
    """日本語を保持した3成果物を保存し、一時ディレクトリを残さない。"""
    output_dir = tmp_path / "監査結果"
    result = _result()

    save_corpus_coverage_result(result, output_dir, overwrite=False)
    first_jsonl = (output_dir / "question_coverage.jsonl").read_text(encoding="utf-8")
    save_corpus_coverage_result(result, output_dir, overwrite=True)

    assert (
        json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))["summary"][
            "question_count"
        ]
        == 1
    )
    record = json.loads(first_jsonl)
    assert record["question"] == "日本語の質問"
    assert record["document_hits"][0]["relative_path"] == "日本語/資料.md"
    assert (output_dir / "report.md").exists()
    assert (output_dir / "question_coverage.jsonl").read_text(encoding="utf-8") == first_jsonl
    assert not output_dir.with_name("監査結果.tmp").exists()


def _result() -> CorpusCoverageResult:
    hit = CorpusCoverageHit(
        relative_path="日本語/資料.md",
        locator="line:1",
        parser_name="markdown",
        unit_type="markdown_section",
        coverage=1.0,
        path_match_score=100,
        matched_elements=("正解",),
        text_preview="正解を含む本文",
    )
    item = CorpusCoverageItem(
        index=0,
        question="日本語の質問",
        reference_answer="正解",
        question_tags=("extractive",),
        status="direct_chunk",
        recommended_capability=None,
        maximum_document_coverage=1.0,
        maximum_chunk_coverage=1.0,
        corpus_coverage=1.0,
        source_aligned_direct_hit=True,
        metadata_signals=("heading_path",),
        document_hits=(hit,),
        chunk_hits=(hit,),
    )
    summary = CorpusCoverageSummary(
        question_count=1,
        direct_chunk_count=1,
        same_document_count=0,
        distributed_documents_count=0,
        partial_evidence_count=0,
        derivation_required_count=0,
        visual_relation_required_count=0,
        not_found_count=0,
        source_aligned_direct_count=1,
        by_status={"direct_chunk": 1},
        by_recommended_capability={},
        references_sha256="references",
        documents_sha256="documents",
        chunks_sha256="chunks",
        metadata_signal_counts={"heading_path": 1},
    )
    return CorpusCoverageResult(items=(item,), summary=summary, settings={"schema_version": 1})
