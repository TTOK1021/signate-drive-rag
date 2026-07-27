"""evaluate-ragコマンドの統合テスト。"""

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

import signate_drive_rag.cli as cli

runner = CliRunner()


def test_evaluate_rag_command_runs_queries_and_writes_review_artifacts(
    tmp_path: Path,
    monkeypatch: Any,
    rag_runtime_factory: Any,
) -> None:
    """質問JSONLを順番に処理し、人手評価用5成果物を生成する。"""
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query_id": "q1",
                        "query": "契約金額は?",
                        "query_type": "fact",
                        "expected_relevant": [],
                        "notes": "",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "query_id": "q2",
                        "query": "根拠は?",
                        "query_type": "fact",
                        "expected_relevant": [],
                        "notes": "",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runtime = rag_runtime_factory(retriever_name="dense")
    monkeypatch.setattr(
        cli,
        "_create_rag_runtime",
        lambda **kwargs: (runtime.service, runtime.client),
    )
    output_dir = tmp_path / "rag-evaluation"

    result = runner.invoke(
        cli.app,
        [
            "evaluate-rag",
            "--queries",
            str(queries_path),
            "--retriever",
            "dense",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0
    assert "質問数: 2" in result.stdout
    assert "生成成功: 2" in result.stdout
    for name in ("manifest.json", "summary.json", "answers.jsonl", "review.csv", "report.md"):
        assert (output_dir / name).is_file()
    records = [
        json.loads(line)
        for line in (output_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["query_id"] for record in records] == ["q1", "q2"]
