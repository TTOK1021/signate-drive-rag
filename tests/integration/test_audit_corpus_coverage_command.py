"""audit-corpus-coverageコマンドの統合テスト。"""

import json
from pathlib import Path

from typer.testing import CliRunner

from signate_drive_rag.cli import app

runner = CliRunner()


def test_audit_corpus_coverage_command_writes_question_level_artifacts(tmp_path: Path) -> None:
    """valid正解とコーパスを受け取り、質問別監査成果物を生成する。"""
    references = tmp_path / "questions_valid.csv"
    references.write_text(
        "index,question,answer\n0,日本語資料の値は何ですか,正解値\n",
        encoding="utf-8",
    )
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        json.dumps(
            {
                "source": {"relative_path": "日本語資料/原本.md"},
                "parser_name": "markdown",
                "units": [
                    {
                        "unit_type": "markdown_section",
                        "text": "値は正解値です。",
                        "locator": "line:1",
                        "metadata": {"heading_path": ["結果"]},
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        json.dumps(
            {
                "relative_path": "日本語資料/原本.md",
                "parser_name": "markdown",
                "unit_type": "markdown_section",
                "text": "値は正解値です。",
                "locator": "line:1",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "coverage"

    result = runner.invoke(
        app,
        [
            "audit-corpus-coverage",
            "--references",
            str(references),
            "--documents",
            str(documents),
            "--chunks",
            str(chunks),
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "単一チャンクに直接保存: 1" in result.stdout
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "question_coverage.jsonl").exists()
    assert (output_dir / "report.md").exists()
