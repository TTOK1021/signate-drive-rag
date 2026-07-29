"""RAGバッチ評価と成果物保存のテスト。"""

import csv
import json
from pathlib import Path
from typing import Any

from signate_drive_rag.generation import GenerationConfig
from signate_drive_rag.rag import (
    RagContextConfig,
    RagEvaluationService,
    save_rag_evaluation,
)
from signate_drive_rag.search_evaluation.models import SearchEvaluationQuery


def make_queries() -> tuple[SearchEvaluationQuery, ...]:
    """順序確認用の2質問を作る。"""
    return (
        SearchEvaluationQuery(
            query_id="q1",
            query="最初の質問",
            query_type="fact",
            expected_relevant=(),
            notes="",
        ),
        SearchEvaluationQuery(
            query_id="q2",
            query="次の質問",
            query_type="fact",
            expected_relevant=(),
            notes="",
        ),
    )


def test_rag_evaluation_continues_after_generation_failure_and_writes_outputs(
    tmp_path: Path,
    rag_runtime_factory: Any,
) -> None:
    """1質問の生成失敗後も順序を維持し、未評価欄が空の成果物を作る。"""
    runtime = rag_runtime_factory(fail_first=True)
    result = RagEvaluationService(runtime.service).evaluate(
        make_queries(),
        top_k=10,
        context_config=RagContextConfig(context_token_budget=1000),
        generation_config=GenerationConfig(),
        manifest={"schema_version": 1, "retriever": "bm25", "llm_model": "qwen3-8b-awq"},
    )
    output_dir = tmp_path / "evaluation"

    save_rag_evaluation(result, output_dir, overwrite=False)

    assert [item.query_id for item in result.items] == ["q1", "q2"]
    assert result.summary.generation_failed_count == 1
    assert result.summary.generation_success_count == 1
    assert result.summary.total_tokens == 80
    assert result.summary.answers_with_citations == 1
    assert result.summary.answers_without_citations == 1
    assert result.summary.low_confidence_abstention_count == 0
    assert result.summary.answer_verification_attempt_count == 1
    assert result.summary.answer_verification_succeeded_count == 1
    assert result.summary.answer_verification_revised_count == 0
    for name in ("manifest.json", "summary.json", "answers.jsonl", "review.csv", "report.md"):
        assert (output_dir / name).is_file()
    answer_records = [
        json.loads(line)
        for line in (output_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["query_id"] for record in answer_records] == ["q1", "q2"]
    with (output_dir / "review.csv").open(encoding="utf-8-sig", newline="") as input_file:
        review_rows = list(csv.DictReader(input_file))
    assert review_rows[0]["groundedness"] == ""
    assert review_rows[0]["total_score"] == ""
    report = (output_dir / "report.md").read_text(encoding="utf-8")
    assert "## Retriever" in report
    assert "資料/契約.md" in report
    assert "line:1-2" in report
    assert "信頼度判定による棄権" in report
    assert "中信頼回答の追加検証" in report
    assert not (tmp_path / "evaluation.tmp").exists()


def test_rag_evaluation_overwrites_complete_output(
    tmp_path: Path,
    rag_runtime_factory: Any,
) -> None:
    """overwrite指定時だけ既存評価ディレクトリを完成結果へ置換する。"""
    runtime = rag_runtime_factory()
    result = RagEvaluationService(runtime.service).evaluate(
        make_queries()[:1],
        top_k=1,
        context_config=RagContextConfig(context_token_budget=1000),
        generation_config=GenerationConfig(),
        manifest={"schema_version": 1},
    )
    output_dir = tmp_path / "evaluation"
    output_dir.mkdir()
    (output_dir / "old.txt").write_text("old", encoding="utf-8")

    save_rag_evaluation(result, output_dir, overwrite=True)

    assert not (output_dir / "old.txt").exists()
    assert json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))["query_count"] == 1
