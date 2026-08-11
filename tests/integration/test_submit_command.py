"""submitコマンドの統合テスト。"""

import csv
import json
import zipfile
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

import signate_drive_rag.cli as cli

runner = CliRunner()


class CharacterTokenCounter:
    """CLI統合テストで外部tokenizerを不要にする計数器。"""

    def count_tokens(self, text: str) -> int:
        """文字数をtoken数として返す。"""
        return len(text)


def test_submit_command_generates_competition_artifacts(
    tmp_path: Path,
    monkeypatch: Any,
    rag_runtime_factory: Any,
) -> None:
    """質問CSVを一括処理し、提出CSV・zip・監査成果物を生成する。"""
    questions_path = tmp_path / "questions_test.csv"
    questions_path.write_text(
        "index,question\n1,二つ目の質問\n0,最初の質問\n",
        encoding="utf-8",
    )
    runtime = rag_runtime_factory(retriever_name="dense")
    runtime_options: dict[str, Any] = {}

    def create_runtime(**kwargs: Any) -> tuple[Any, Any]:
        runtime_options.update(kwargs)
        return runtime.service, runtime.client

    monkeypatch.setattr(cli, "_create_rag_runtime", create_runtime)
    monkeypatch.setattr(cli, "LocalLlmTokenCounter", lambda _: CharacterTokenCounter())
    output_csv = tmp_path / "predictions.csv"
    zip_output = tmp_path / "test_submission.zip"
    run_dir = tmp_path / "run"
    relation_graph_dir = tmp_path / "relation-graph"

    result = runner.invoke(
        cli.app,
        [
            "submit",
            "--questions",
            str(questions_path),
            "--retriever",
            "hybrid-rerank",
            "--output",
            str(output_csv),
            "--zip-output",
            str(zip_output),
            "--run-dir",
            str(run_dir),
            "--relation-graph-dir",
            str(relation_graph_dir),
            "--evidence-completeness-threshold",
            "0.7",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "回答生成: 1/2 index=0 成功" in result.stdout
    assert "質問数: 2" in result.stdout
    with output_csv.open("r", encoding="utf-8", newline="") as input_file:
        rows = list(csv.reader(input_file))
    assert rows == [
        ["0", "契約金額は100万円です"],
        ["1", "契約金額は100万円です"],
    ]
    with zipfile.ZipFile(zip_output) as archive:
        assert archive.namelist() == ["predictions.csv"]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["generation_succeeded_count"] == 2
    assert summary["low_confidence_abstention_count"] == 0
    assert summary["answer_verification_attempt_count"] == 2
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["prompt_id"] == "competition_answer_v1"
    assert manifest["prompt_sha256"]
    assert manifest["answer_token_upper_bound"] == "llm-tokenizer"
    assert manifest["evidence_confidence_policy"] == "source_alignment_and_semantic_verification_v3"
    assert manifest["evidence_completeness_policy"] == "source_answer_relation_v1"
    assert manifest["answer_verifier_prompt_id"] == "answer_verifier_v3"
    assert manifest["answer_verifier_prompt_sha256"]
    assert manifest["relation_graph_dir"] == relation_graph_dir.as_posix()
    assert manifest["parameters"]["max_tokens"] == 256
    assert manifest["parameters"]["evidence_completeness_threshold"] == 0.7
    assert runtime_options["evidence_completeness_threshold"] == 0.7
    assert runtime_options["relation_graph_dir"] == relation_graph_dir
    answer_record = json.loads(
        (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert "channel_ranks" in answer_record["selected_contexts"][0]
    assert answer_record["evidence_assessment"]["is_sufficient"]
    assert answer_record["answer_verification"]["verdict"] == "accept"
