"""RAG回答とバッチ評価成果物を保存する。"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from signate_drive_rag.rag.models import (
    RagAnswer,
    RagContext,
    RagEvaluationItem,
    RagEvaluationResult,
)


def save_rag_answer(answer: RagAnswer, output_path: Path) -> None:
    """単発RAG回答を絶対パスなしのJSONへ保存する。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_path, _answer_record(answer))


def save_rag_evaluation(
    result: RagEvaluationResult,
    output_dir: Path,
    *,
    overwrite: bool,
) -> None:
    """RAG評価5成果物を一時ディレクトリ経由で保存する。"""
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"出力先が既に存在します: {output_dir}")
    temporary_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        _write_json_atomic(temporary_dir / "manifest.json", result.manifest)
        _write_json_atomic(
            temporary_dir / "summary.json",
            asdict(result.summary),
        )
        _write_answers_jsonl(temporary_dir / "answers.jsonl", result.items)
        _write_review_csv(temporary_dir / "review.csv", result.items)
        (temporary_dir / "report.md").write_text(
            _report_markdown(result),
            encoding="utf-8",
            newline="\n",
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temporary_dir.rename(output_dir)
    except Exception:
        # 複数形式の途中成果物を評価結果として誤認させないため、一時出力をまとめて破棄する。
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def _answer_record(answer: RagAnswer) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "query": answer.query,
        "retriever": answer.retriever_name,
        "answer": answer.answer,
        "citations": [asdict(citation) for citation in answer.citations],
        "citation_validation": asdict(answer.citation_validation),
        "retrieved_result_count": answer.retrieved_result_count,
        "selected_context_count": answer.selected_context_count,
        "context_tokens": answer.context_tokens,
        "selected_contexts": [_context_record(context) for context in answer.selected_contexts],
        "context_summary": asdict(answer.context_summary),
        "generation": {
            "succeeded": answer.generation_succeeded,
            "model": answer.generation_model,
            "prompt_id": answer.prompt_id,
            "prompt_sha256": answer.prompt_sha256,
            "finish_reason": answer.finish_reason,
            "request_id": answer.request_id,
        },
        "answer_contract": {
            "policy_id": answer.answer_contract_policy_id,
            **answer.answer_contract,
        },
        "timing": asdict(answer.timing),
        "retrieval_timing": {
            "seconds": answer.timing.retrieval_seconds,
        },
        "generation_timing": {
            "seconds": answer.timing.generation_seconds,
        },
        "token_usage": asdict(answer.usage),
        "evidence_assessment": asdict(answer.evidence_assessment),
        "answer_verification": (
            None if answer.answer_verification is None else asdict(answer.answer_verification)
        ),
        "issues": [asdict(issue) for issue in answer.issues],
    }


def _context_record(context: RagContext) -> dict[str, Any]:
    return {
        "source_id": context.source_id,
        "rank": context.rank,
        "chunk_id": context.chunk_id,
        "relative_path": context.relative_path,
        "locator": context.locator,
        "unit_type": context.unit_type,
        "parser_name": context.parser_name,
        "retrieval_score": context.retrieval_score,
        "channel_ranks": dict(sorted(context.channel_ranks.items())),
        "text": context.text,
        "metadata": context.metadata,
        "token_count": context.token_count,
    }


def _write_answers_jsonl(path: Path, items: tuple[RagEvaluationItem, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for item in items:
            record = {
                "query_id": item.query_id,
                "query_type": item.query_type,
                **_answer_record(item.answer),
            }
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_review_csv(path: Path, items: tuple[RagEvaluationItem, ...]) -> None:
    fields = [
        "query_id",
        "query",
        "answer",
        "retrieval_relevance",
        "groundedness",
        "answer_completeness",
        "citation_correctness",
        "abstention_quality",
        "total_score",
        "review_status",
        "notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "query_id": item.query_id,
                    "query": item.answer.query,
                    "answer": item.answer.answer,
                    "retrieval_relevance": "",
                    "groundedness": "",
                    "answer_completeness": "",
                    "citation_correctness": "",
                    "abstention_quality": "",
                    "total_score": "",
                    "review_status": "",
                    "notes": "",
                }
            )


def _report_markdown(result: RagEvaluationResult) -> str:
    summary = result.summary
    lines = [
        "# OSS LLM RAG評価レポート",
        "",
        "## 実行条件",
        "",
        f"- Retriever: {result.manifest.get('retriever', '')}",
        f"- 質問数: {summary.query_count}",
        "",
        "## Retriever",
        "",
        f"- Retriever: {result.manifest.get('retriever', '')}",
        "",
        "## LLMモデル",
        "",
        f"- Model: {result.manifest.get('llm_model', '')}",
        "",
        "## 回答生成結果",
        "",
        f"- 成功: {summary.generation_success_count}",
        f"- 失敗: {summary.generation_failed_count}",
        f"- コンテキストなし: {summary.no_context_count}",
        f"- 信頼度判定による棄権: {summary.low_confidence_abstention_count}",
        f"- 中信頼回答の追加検証: {summary.answer_verification_attempt_count}",
        f"- 追加検証成功: {summary.answer_verification_succeeded_count}",
        f"- 追加検証による修正: {summary.answer_verification_revised_count}",
        "",
        "## 引用検証",
        "",
        f"- 引用あり: {summary.answers_with_citations}",
        f"- 引用なし: {summary.answers_without_citations}",
        f"- 架空引用あり: {summary.answers_with_unknown_citations}",
        "",
        "## 質問別結果",
        "",
    ]
    for item in result.items:
        citation_text = (
            ", ".join(
                (f"[{citation.source_id}] {citation.relative_path} {citation.locator or '(不明)'}")
                for citation in item.answer.citations
            )
            or "-"
        )
        issue_text = ", ".join(issue.issue_type for issue in item.answer.issues) or "-"
        lines.extend(
            [
                f"### {item.query_id}: {item.answer.query}",
                "",
                item.answer.answer or "(生成失敗)",
                "",
                f"- 引用: {citation_text}",
                f"- issues: {issue_text}",
                "",
            ]
        )
    lines.extend(
        [
            "## 処理時間",
            "",
            f"- 平均検索時間: {summary.mean_retrieval_seconds:.4f}s",
            f"- 平均生成時間: {summary.mean_generation_seconds:.4f}s",
            f"- p95生成時間: {summary.p95_generation_seconds:.4f}s",
            "",
            "## Token使用量",
            "",
            f"- 合計token: {summary.total_tokens}",
            "",
            "## 人手評価",
            "",
            "review.csvへ0から2点で入力してください。未評価セルは空欄です。",
            "",
            "## 成功例",
            "",
            "人手確認後に追記してください。",
            "",
            "## 失敗確認ポイント",
            "",
            "issues列、架空引用、根拠不足回答を優先して確認してください。",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json_atomic(path: Path, record: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)
