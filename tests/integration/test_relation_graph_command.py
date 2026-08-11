"""build-relation-graphコマンドの統合テスト。"""

import json
from pathlib import Path

from typer.testing import CliRunner

from signate_drive_rag.cli import app

runner = CliRunner()


def test_build_relation_graph_command_creates_generation_bound_artifacts(
    tmp_path: Path,
) -> None:
    """BM25 recordから関係グラフを構築し、入力世代をmanifestへ保存する。"""
    chunks_path = tmp_path / "chunks.jsonl"
    bm25_dir = tmp_path / "bm25"
    graph_dir = tmp_path / "relation-graph"
    _write_chunks(chunks_path)
    index_result = runner.invoke(
        app,
        ["index", "--chunks", str(chunks_path), "--output-dir", str(bm25_dir)],
    )
    assert index_result.exit_code == 0, index_result.stdout

    result = runner.invoke(
        app,
        [
            "build-relation-graph",
            "--bm25-index-dir",
            str(bm25_dir),
            "--output-dir",
            str(graph_dir),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "文書数: 2" in result.stdout
    assert "version_variant: 1" in result.stdout
    assert "Evidence node数:" in result.stdout
    manifest = json.loads((graph_dir / "manifest.json").read_text(encoding="utf-8"))
    bm25_manifest = json.loads((bm25_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == bm25_manifest["source_sha256"]
    assert (graph_dir / "nodes.jsonl").is_file()
    assert (graph_dir / "edges.jsonl").is_file()
    evidence_manifest = json.loads(
        (graph_dir / "evidence" / "manifest.json").read_text(encoding="utf-8")
    )
    assert evidence_manifest["construction_inputs"] == {
        "evaluation_labels": False,
        "lexical_records": True,
        "queries": False,
        "reference_answers": False,
    }
    assert (graph_dir / "evidence" / "nodes.jsonl").is_file()
    assert (graph_dir / "evidence" / "edges.jsonl").is_file()


def _write_chunks(path: Path) -> None:
    """版違いの原本を持つ最小chunks.jsonlを書き込む。"""
    records = (
        {
            "chunk_id": "old",
            "relative_path": "プロジェクト/組織A/old/提案書.pptx",
            "parser_name": "docling_pptx",
            "unit_type": "text",
            "text": "旧版の担当者",
            "locator": "slide:1",
            "source_unit_indices": [0],
            "chunk_index": 0,
            "metadata": {},
        },
        {
            "chunk_id": "new",
            "relative_path": "プロジェクト/組織A/提案書.pptx",
            "parser_name": "docling_pptx",
            "unit_type": "text",
            "text": "最新版の担当者",
            "locator": "slide:1",
            "source_unit_indices": [0],
            "chunk_index": 1,
            "metadata": {},
        },
    )
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
