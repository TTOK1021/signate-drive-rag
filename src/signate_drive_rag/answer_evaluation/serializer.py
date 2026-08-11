"""提出回答評価をJSON・JSONL・CSV・Markdownへ保存する。"""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from signate_drive_rag.answer_evaluation.chunk_diagnostics import (
    ChunkDiagnosticResult,
    chunk_diagnostic_to_record,
)
from signate_drive_rag.answer_evaluation.generalization_models import (
    CompletenessThresholdPoint,
    EvaluationSlice,
    GeneralizationEvaluationResult,
    OrganizationHoldoutFold,
)
from signate_drive_rag.answer_evaluation.models import (
    AnswerEvaluationItem,
    AnswerEvaluationResult,
    RiskCoveragePoint,
)

SUMMARY_FILE_NAME = "summary.json"
QUESTION_RESULTS_FILE_NAME = "question_results.jsonl"
REVIEW_FILE_NAME = "review.csv"
CONTEXT_CONVERSION_REVIEW_FILE_NAME = "context_conversion_review.csv"
CHUNK_DIAGNOSTICS_JSONL_FILE_NAME = "chunk_diagnostics.jsonl"
CHUNK_DIAGNOSTICS_CSV_FILE_NAME = "chunk_diagnostics.csv"
RISK_COVERAGE_FILE_NAME = "risk_coverage.csv"
REPORT_FILE_NAME = "report.md"
GENERALIZATION_SUMMARY_FILE_NAME = "generalization_summary.json"
GENERALIZATION_ITEMS_FILE_NAME = "generalization_items.jsonl"
BY_ORGANIZATION_FILE_NAME = "by_organization.csv"
BY_QUESTION_TYPE_FILE_NAME = "by_question_type.csv"
COMPLETENESS_THRESHOLDS_FILE_NAME = "completeness_thresholds.csv"
ORGANIZATION_HOLDOUT_FILE_NAME = "organization_holdout.csv"
CALIBRATED_PREDICTIONS_FILE_NAME = "calibrated_predictions.csv"
_CONVERSION_OUTCOME_LABELS = {
    "correct": "正しく回答",
    "verification_failed": "追加検証の失敗",
    "capability_gate": "未対応能力として棄権",
    "incomplete_enumeration": "列挙要素の不足",
    "over_answered": "必要範囲を超えた回答",
    "wrong_answer_selected": "誤った値・範囲を選択",
    "answer_not_extracted": "回答を抽出できず棄権",
}
_CONVERSION_RECOMMENDATIONS = {
    "correct": "対応不要",
    "verification_failed": "検証応答の構文・空answer判定と再試行方針を確認",
    "capability_gate": "計算・視覚・複数資料向けの決定的処理を追加",
    "incomplete_enumeration": "列挙対象の範囲判定と全要素抽出を改善",
    "over_answered": "質問が求める属性だけへ短答化",
    "wrong_answer_selected": "質問対象と候補値の関係を検証する",
    "answer_not_extracted": "根拠内の回答スパン抽出を改善",
}


def save_answer_evaluation(
    result: AnswerEvaluationResult,
    output_dir: Path,
    *,
    overwrite: bool,
    chunk_diagnostics: ChunkDiagnosticResult | None = None,
    generalization: GeneralizationEvaluationResult | None = None,
) -> None:
    """評価成果物を一時ディレクトリへ揃えてから保存する。"""
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"出力先が既に存在します: {output_dir}")
    temporary_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        _write_json(temporary_dir / SUMMARY_FILE_NAME, asdict(result.summary))
        _write_jsonl(
            temporary_dir / QUESTION_RESULTS_FILE_NAME,
            (asdict(item) for item in result.items),
        )
        _write_review_csv(temporary_dir / REVIEW_FILE_NAME, result.items)
        _write_context_conversion_review_csv(
            temporary_dir / CONTEXT_CONVERSION_REVIEW_FILE_NAME,
            result.items,
        )
        if chunk_diagnostics is not None:
            _write_jsonl(
                temporary_dir / CHUNK_DIAGNOSTICS_JSONL_FILE_NAME,
                (chunk_diagnostic_to_record(question) for question in chunk_diagnostics.questions),
            )
            _write_chunk_diagnostics_csv(
                temporary_dir / CHUNK_DIAGNOSTICS_CSV_FILE_NAME,
                chunk_diagnostics,
            )
        _write_risk_coverage_csv(
            temporary_dir / RISK_COVERAGE_FILE_NAME,
            result.risk_coverage,
        )
        if generalization is not None:
            _write_generalization_files(temporary_dir, generalization)
        (temporary_dir / REPORT_FILE_NAME).write_text(
            _build_report(
                result,
                chunk_diagnostics=chunk_diagnostics,
                generalization=generalization,
            ),
            encoding="utf-8",
            newline="\n",
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temporary_dir.rename(output_dir)
    except Exception:
        # 評価成果物の一部だけを完全な実行結果として扱わないため、まとめて破棄する。
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_review_csv(
    path: Path,
    items: tuple[AnswerEvaluationItem, ...],
) -> None:
    fieldnames = [
        "index",
        "question",
        "reference_answer",
        "predicted_answer",
        "match_status",
        "strict_proxy_score",
        "confidence_level",
        "failure_stage",
        "question_tags",
        "reference_context_coverage",
        "candidate_answer",
        "candidate_match_status",
        "verification_verdict",
        "verification_succeeded",
        "verification_reason",
        "conversion_outcome",
        "selected_sources",
        "issue_types",
        "manual_judgement",
        "reviewer_notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "index": item.index,
                    "question": item.question,
                    "reference_answer": item.reference_answer,
                    "predicted_answer": item.predicted_answer,
                    "match_status": item.match_status,
                    "strict_proxy_score": item.strict_proxy_score,
                    "confidence_level": item.confidence_level or "",
                    "failure_stage": item.failure_stage,
                    "question_tags": ",".join(item.question_tags),
                    "reference_context_coverage": (
                        ""
                        if item.reference_context_coverage is None
                        else f"{item.reference_context_coverage:.6f}"
                    ),
                    "candidate_answer": item.candidate_answer or "",
                    "candidate_match_status": item.candidate_match_status or "",
                    "verification_verdict": item.verification_verdict or "",
                    "verification_succeeded": (
                        "" if item.verification_succeeded is None else item.verification_succeeded
                    ),
                    "verification_reason": item.verification_reason or "",
                    "conversion_outcome": item.conversion_outcome or "",
                    "selected_sources": "\n".join(item.selected_sources),
                    "issue_types": ",".join(item.issue_types),
                    "manual_judgement": "",
                    "reviewer_notes": "",
                }
            )


def _write_context_conversion_review_csv(
    path: Path,
    items: tuple[AnswerEvaluationItem, ...],
) -> None:
    fieldnames = [
        "index",
        "question",
        "reference_answer",
        "predicted_answer",
        "match_status",
        "conversion_outcome",
        "conversion_outcome_label",
        "recommended_action",
        "candidate_answer",
        "candidate_match_status",
        "confidence_level",
        "evidence_stage",
        "verification_verdict",
        "verification_succeeded",
        "verification_reason",
        "question_tags",
        "selected_sources",
        "issue_types",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            if item.reference_fully_in_context is not True:
                continue
            outcome = item.conversion_outcome
            writer.writerow(
                {
                    "index": item.index,
                    "question": item.question,
                    "reference_answer": item.reference_answer,
                    "predicted_answer": item.predicted_answer,
                    "match_status": item.match_status,
                    "conversion_outcome": outcome or "",
                    "conversion_outcome_label": (
                        "" if outcome is None else _CONVERSION_OUTCOME_LABELS[outcome]
                    ),
                    "recommended_action": (
                        "" if outcome is None else _CONVERSION_RECOMMENDATIONS[outcome]
                    ),
                    "candidate_answer": item.candidate_answer or "",
                    "candidate_match_status": item.candidate_match_status or "",
                    "confidence_level": item.confidence_level or "",
                    "evidence_stage": item.evidence_stage or "",
                    "verification_verdict": item.verification_verdict or "",
                    "verification_succeeded": (
                        "" if item.verification_succeeded is None else item.verification_succeeded
                    ),
                    "verification_reason": item.verification_reason or "",
                    "question_tags": ",".join(item.question_tags),
                    "selected_sources": "\n".join(item.selected_sources),
                    "issue_types": ",".join(item.issue_types),
                }
            )


def _write_risk_coverage_csv(
    path: Path,
    points: tuple[RiskCoveragePoint, ...],
) -> None:
    fieldnames = [
        "policy",
        "selected_answers",
        "coverage",
        "exact_answers",
        "partial_answers",
        "mismatch_answers",
        "exact_precision",
        "strict_proxy_score",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for point in points:
            writer.writerow(asdict(point))


def _write_generalization_files(
    output_dir: Path,
    result: GeneralizationEvaluationResult,
) -> None:
    _write_json(output_dir / GENERALIZATION_SUMMARY_FILE_NAME, asdict(result.summary))
    _write_jsonl(
        output_dir / GENERALIZATION_ITEMS_FILE_NAME,
        (asdict(item) for item in result.items),
    )
    _write_dataclass_csv(output_dir / BY_ORGANIZATION_FILE_NAME, result.by_organization)
    _write_dataclass_csv(output_dir / BY_QUESTION_TYPE_FILE_NAME, result.by_question_type)
    _write_dataclass_csv(
        output_dir / COMPLETENESS_THRESHOLDS_FILE_NAME,
        result.threshold_sweep,
    )
    _write_dataclass_csv(
        output_dir / ORGANIZATION_HOLDOUT_FILE_NAME,
        result.holdout_folds,
    )
    with (output_dir / CALIBRATED_PREDICTIONS_FILE_NAME).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerows(
            (prediction.index, prediction.answer) for prediction in result.calibrated_predictions
        )


def _write_dataclass_csv(
    path: Path,
    records: tuple[EvaluationSlice | CompletenessThresholdPoint | OrganizationHoldoutFold, ...],
) -> None:
    if not records:
        path.write_text("", encoding="utf-8-sig", newline="")
        return
    serialized = tuple(asdict(record) for record in records)
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(serialized[0]))
        writer.writeheader()
        writer.writerows(serialized)


def _write_chunk_diagnostics_csv(
    path: Path,
    diagnostics: ChunkDiagnosticResult,
) -> None:
    fieldnames = [
        "index",
        "question",
        "source_label_hint",
        "filename_hints",
        "source_id",
        "rank",
        "chunk_id",
        "relative_path",
        "locator",
        "parser_name",
        "unit_type",
        "retrieval_score",
        "channel_ranks",
        "heading_path",
        "source_label_matches",
        "filename_matches",
        "extension_matches",
        "path_match_score",
        "chunk_found",
        "text_preview",
        "previous_chunk_id",
        "previous_locator",
        "previous_heading_path",
        "previous_text_preview",
        "next_chunk_id",
        "next_locator",
        "next_heading_path",
        "next_text_preview",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for question in diagnostics.questions:
            for context in question.contexts:
                previous = context.previous_chunk
                following = context.next_chunk
                writer.writerow(
                    {
                        "index": question.index,
                        "question": question.question,
                        "source_label_hint": question.source_label_hint or "",
                        "filename_hints": ",".join(question.filename_hints),
                        "source_id": context.source_id or "",
                        "rank": "" if context.rank is None else context.rank,
                        "chunk_id": context.chunk_id or "",
                        "relative_path": context.relative_path,
                        "locator": context.locator or "",
                        "parser_name": context.parser_name or "",
                        "unit_type": context.unit_type or "",
                        "retrieval_score": (
                            "" if context.retrieval_score is None else context.retrieval_score
                        ),
                        "channel_ranks": json.dumps(
                            dict(context.channel_ranks),
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        "heading_path": " > ".join(context.heading_path),
                        "source_label_matches": context.source_label_matches,
                        "filename_matches": context.filename_matches,
                        "extension_matches": context.extension_matches,
                        "path_match_score": context.path_match_score,
                        "chunk_found": context.chunk_found,
                        "text_preview": context.text_preview,
                        "previous_chunk_id": "" if previous is None else previous.chunk_id,
                        "previous_locator": (
                            "" if previous is None or previous.locator is None else previous.locator
                        ),
                        "previous_heading_path": (
                            "" if previous is None else " > ".join(previous.heading_path)
                        ),
                        "previous_text_preview": (
                            "" if previous is None else previous.text_preview
                        ),
                        "next_chunk_id": "" if following is None else following.chunk_id,
                        "next_locator": (
                            ""
                            if following is None or following.locator is None
                            else following.locator
                        ),
                        "next_heading_path": (
                            "" if following is None else " > ".join(following.heading_path)
                        ),
                        "next_text_preview": ("" if following is None else following.text_preview),
                    }
                )


def _build_report(
    result: AnswerEvaluationResult,
    *,
    chunk_diagnostics: ChunkDiagnosticResult | None,
    generalization: GeneralizationEvaluationResult | None,
) -> str:
    summary = result.summary
    lines = [
        "# 提出回答評価レポート",
        "",
        "> このスコアは決定的な代理評価であり、GPT-5.2による公式判定ではありません。",
        "",
        "## 全体",
        "",
        f"- 質問数: {summary.question_count}",
        f"- 完全一致: {summary.exact_count}",
        f"- 部分一致: {summary.partial_count}",
        f"- Missing: {summary.missing_count}",
        f"- 不一致: {summary.mismatch_count}",
        f"- 具体回答率: {summary.coverage:.2%}",
        f"- 具体回答中の完全一致率: {summary.exact_precision:.2%}",
        f"- 厳格代理スコア: {summary.strict_proxy_score:.6f}",
        f"- 楽観代理スコア: {summary.optimistic_proxy_score:.6f}",
        "",
        "## 信頼度",
        "",
        f"- high回答: {summary.high_confidence_count}",
        f"- high完全一致: {summary.high_confidence_exact_count}",
        f"- high非完全一致: {summary.high_confidence_non_exact_count}",
        f"- high完全一致率: {summary.high_confidence_exact_precision:.2%}",
        "",
        "## 根拠診断",
        "",
        f"- 正解表現が選択根拠に揃う質問: {summary.reference_fully_in_context_count}",
        (
            "- そのうち完全一致へ変換できなかった質問: "
            f"{summary.reference_fully_in_context_non_exact_count}"
        ),
        f"- 候補回答が完全一致した質問: {summary.candidate_exact_count}",
        f"- predictionsと監査回答の不一致: {summary.prediction_audit_mismatch_count}",
        "",
        "## Risk-Coverage",
        "",
        "| 採用方針 | 回答数 | Coverage | 完全一致率 | 厳格代理スコア |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for point in result.risk_coverage:
        lines.append(
            f"| {point.policy} | {point.selected_answers} | {point.coverage:.2%} | "
            f"{point.exact_precision:.2%} | {point.strict_proxy_score:.6f} |"
        )
    if generalization is not None:
        generalization_summary = generalization.summary
        lines.extend(
            [
                "",
                "## 未知組織への汎化評価",
                "",
                (f"- 推奨根拠完全性閾値: {generalization_summary.recommended_threshold:.3f}"),
                f"- 組織ホールドアウト数: {generalization_summary.holdout_fold_count}",
                f"- 平均ホールドアウトCoverage: {generalization_summary.mean_holdout_coverage:.2%}",
                (
                    "- 平均ホールドアウト完全一致率: "
                    f"{generalization_summary.mean_holdout_exact_precision:.2%}"
                ),
                (
                    "- 平均ホールドアウト厳格代理スコア: "
                    f"{generalization_summary.mean_holdout_strict_proxy_score:.6f}"
                ),
                "",
                "### 質問タイプ別",
                "",
                "| 質問タイプ | 質問数 | Coverage | 完全一致率 | 厳格代理スコア |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        lines.extend(
            f"| {item.name} | {item.question_count} | {item.coverage:.2%} | "
            f"{item.exact_precision:.2%} | {item.strict_proxy_score:.6f} |"
            for item in generalization.by_question_type
        )
    lines.extend(
        [
            "",
            "## 失敗段階",
            "",
            "| 段階 | 件数 |",
            "| --- | ---: |",
        ]
    )
    lines.extend(
        f"| {stage} | {count} |" for stage, count in sorted(summary.by_failure_stage.items())
    )
    if chunk_diagnostics is not None:
        chunk_summary = chunk_diagnostics.summary
        lines.extend(
            [
                "",
                "## 選択チャンク診断",
                "",
                f"- 診断質問数: {chunk_summary.question_count}",
                f"- 選択チャンク数: {chunk_summary.selected_context_count}",
                f"- chunks.jsonlで照合できたチャンク: {chunk_summary.chunks_found}",
                f"- 照合できなかったチャンク: {chunk_summary.chunks_missing}",
                f"- 見出し階層あり: {chunk_summary.contexts_with_heading}",
                f"- 前チャンクあり: {chunk_summary.contexts_with_previous}",
                f"- 次チャンクあり: {chunk_summary.contexts_with_next}",
                f"- 組織名手掛かり一致: {chunk_summary.source_label_match_count}",
                f"- ファイル名手掛かり一致: {chunk_summary.filename_match_count}",
                f"- 拡張子手掛かり一致: {chunk_summary.extension_match_count}",
                f"- いずれかのpath手掛かり一致: {chunk_summary.path_match_count}",
            ]
        )
    lines.extend(
        [
            "",
            "## 根拠取得済み質問の回答変換分析",
            "",
            "| 原因 | 件数 |",
            "| --- | ---: |",
        ]
    )
    lines.extend(
        f"| {_CONVERSION_OUTCOME_LABELS[outcome]} | {count} |"
        for outcome, count in sorted(summary.by_conversion_outcome.items())
    )
    lines.extend(
        [
            "",
            "| index | 状態 | 原因 | 提出回答 | 正解 | 推奨対応 |",
            "| ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for item in result.items:
        if item.reference_fully_in_context is not True or item.conversion_outcome is None:
            continue
        lines.append(
            f"| {item.index} | {item.match_status} | "
            f"{_CONVERSION_OUTCOME_LABELS[item.conversion_outcome]} | "
            f"{_markdown_cell(item.predicted_answer)} | "
            f"{_markdown_cell(item.reference_answer)} | "
            f"{_CONVERSION_RECOMMENDATIONS[item.conversion_outcome]} |"
        )
    lines.extend(
        [
            "",
            "## 優先確認",
            "",
            "| index | 状態 | 信頼度 | 失敗段階 | 予測 | 正解 |",
            "| ---: | --- | --- | --- | --- | --- |",
        ]
    )
    priority_items = sorted(result.items, key=_review_priority)
    for item in priority_items:
        if item.match_status == "exact":
            continue
        lines.append(
            f"| {item.index} | {item.match_status} | "
            f"{item.confidence_level or '-'} | {item.failure_stage} | "
            f"{_markdown_cell(item.predicted_answer)} | "
            f"{_markdown_cell(item.reference_answer)} |"
        )
    lines.extend(
        [
            "",
            "## 注意",
            "",
            "- 数値は単位や接尾辞を除いた単一値が一致した場合に完全一致とします。",
            "- 列挙は全要素が一致した場合だけ完全一致とします。",
            "- 部分一致は公式評価でAcceptableまたはIncorrectになるため、厳格評価では-1です。",
            "- 正解表現の根拠内出現は診断指標であり、質問との意味関係までは保証しません。",
            "",
        ]
    )
    return "\n".join(lines)


def _review_priority(item: AnswerEvaluationItem) -> tuple[int, int]:
    if item.failure_stage == "high_non_exact":
        priority = 0
    elif item.failure_stage == "answer_rejected":
        priority = 1
    elif item.match_status == "partial":
        priority = 2
    elif item.match_status == "mismatch":
        priority = 3
    else:
        priority = 4
    return priority, item.index


def _markdown_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")
