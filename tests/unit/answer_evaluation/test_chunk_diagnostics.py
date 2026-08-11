"""選択チャンク診断のテスト。"""

import json
from pathlib import Path

from signate_drive_rag.answer_evaluation import (
    AuditContext,
    ChunkDiagnosticService,
    SubmissionAudit,
)


def test_chunk_diagnostics_preserve_neighbors_headings_path_matches_and_ranks(
    tmp_path: Path,
) -> None:
    """選択チャンクへ前後関係・見出し・path一致・検索順位を結び付ける。"""
    relative_path = "プロジェクト/対象組織/01.契約/契約書.docx"
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(
            json.dumps(record, ensure_ascii=False)
            for record in (
                _chunk("chunk-0", relative_path, 0, "item:10", "第3章 対象データ"),
                _chunk("chunk-1", relative_path, 1, "item:11", "対象データは次のとおり。"),
                _chunk("chunk-2", relative_path, 2, "item:12", "制約条件を定める。"),
                _chunk("other", "プロジェクト/別組織/資料.md", 0, "line:1", "別資料"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    audit = SubmissionAudit(
        index=3,
        question="対象組織の契約書.docxにある対象データを答えてください。",
        answer="回答",
        used_fallback=False,
        confidence_level="high",
        evidence_stage="answer_verification",
        candidate_answer="回答",
        verification_verdict="accept",
        verification_succeeded=True,
        verification_reason="根拠と一致",
        selected_contexts=(
            AuditContext(
                source_id="S1",
                rank=1,
                chunk_id="chunk-1",
                relative_path=relative_path,
                locator="item:11",
                parser_name="docling_docx",
                unit_type="docx_paragraph",
                retrieval_score=0.5,
                channel_ranks=(("bm25", 2), ("dense", 1), ("path", 1)),
                heading_path=("第3章 対象データ",),
                text="対象データは次のとおり。",
            ),
        ),
        issue_types=(),
    )

    result = ChunkDiagnosticService().diagnose((audit,), chunks_path)

    question = result.questions[0]
    assert question.source_label_hint == "対象組織"
    assert question.filename_hints == ("契約書.docx", "対象組織の契約書.docx")
    context = question.contexts[0]
    assert context.rank == 1
    assert context.channel_ranks == (("bm25", 2), ("dense", 1), ("path", 1))
    assert context.heading_path == ("第3章 対象データ",)
    assert context.source_label_matches
    assert context.filename_matches
    assert context.extension_matches
    assert context.previous_chunk is not None
    assert context.previous_chunk.locator == "item:10"
    assert context.next_chunk is not None
    assert context.next_chunk.locator == "item:12"
    assert result.summary.selected_context_count == 1
    assert result.summary.chunks_found == 1
    assert result.summary.contexts_with_previous == 1
    assert result.summary.contexts_with_next == 1


def _chunk(
    chunk_id: str,
    relative_path: str,
    chunk_index: int,
    locator: str,
    text: str,
) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "relative_path": relative_path,
        "parser_name": "docling_docx",
        "unit_type": "docx_paragraph",
        "text": text,
        "locator": locator,
        "source_unit_indices": [chunk_index],
        "chunk_index": chunk_index,
        "metadata": {"heading_path": ["第3章 対象データ"]},
    }
