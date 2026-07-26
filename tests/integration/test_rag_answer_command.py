"""answerコマンドの統合テスト。"""

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

import signate_drive_rag.cli as cli

runner = CliRunner()


def test_answer_command_writes_grounded_answer_for_each_retriever(
    tmp_path: Path,
    monkeypatch: Any,
    rag_runtime_factory: Any,
) -> None:
    """BM25とDenseの指定を受け、根拠付き回答JSONを保存する。"""

    def create_runtime(**kwargs: Any) -> tuple[Any, Any]:
        runtime = rag_runtime_factory(retriever_name=kwargs["retriever_name"])
        return runtime.service, runtime.client

    monkeypatch.setattr(cli, "_create_rag_runtime", create_runtime)

    for retriever in ("bm25", "dense"):
        output_path = tmp_path / f"{retriever}.json"
        result = runner.invoke(
            cli.app,
            [
                "answer",
                "--query",
                "契約金額は?",
                "--retriever",
                retriever,
                "--output",
                str(output_path),
            ],
        )

        assert result.exit_code == 0
        assert f"Retriever: {retriever}" in result.stdout
        assert "回答: 契約金額は100万円です [S1]" in result.stdout
        record = json.loads(output_path.read_text(encoding="utf-8"))
        assert record["retriever"] == retriever
        assert record["citations"][0]["relative_path"] == "資料/契約.md"
        assert "source_file" not in record


def test_answer_command_preserves_context_when_generation_fails(
    tmp_path: Path,
    monkeypatch: Any,
    rag_runtime_factory: Any,
) -> None:
    """LLM生成失敗でも検索根拠を含む診断JSONを保存する。"""
    runtime = rag_runtime_factory(should_fail=True)
    monkeypatch.setattr(
        cli,
        "_create_rag_runtime",
        lambda **kwargs: (runtime.service, runtime.client),
    )
    output_path = tmp_path / "failed.json"

    result = runner.invoke(
        cli.app,
        ["answer", "--query", "契約金額は?", "--output", str(output_path)],
    )

    assert result.exit_code == 0
    assert "回答: (生成失敗)" in result.stdout
    record = json.loads(output_path.read_text(encoding="utf-8"))
    assert not record["generation"]["succeeded"]
    assert record["selected_context_count"] == 1
    assert record["issues"][0]["issue_type"] == "llm_request_timeout"
