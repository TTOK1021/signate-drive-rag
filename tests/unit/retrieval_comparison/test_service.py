"""検索評価比較サービスのテスト。"""

import json
from pathlib import Path

from signate_drive_rag.retrieval_comparison import compare_retriever_evaluations


def _write_query_results(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _record(query_id: str, paths: list[str]) -> dict[str, object]:
    return {
        "query_id": query_id,
        "query": f"query {query_id}",
        "query_type": "exact",
        "results": [
            {
                "rank": rank,
                "relative_path": path,
                "locator": None,
                "unit_type": "text",
                "score": 1.0 / rank,
                "metadata": {"suffix": ".txt"},
            }
            for rank, path in enumerate(paths, start=1)
        ],
    }


def test_compare_retriever_evaluations_calculates_overlap_without_score_comparison(
    tmp_path: Path,
) -> None:
    """BM25とDenseのtop path集合だけを比較する。"""
    baseline = tmp_path / "bm25"
    candidate = tmp_path / "dense"
    _write_query_results(
        baseline / "query_results.jsonl",
        [_record("q1", ["a.md", "b.md", "c.md"]), _record("q2", ["x.md"])],
    )
    _write_query_results(
        candidate / "query_results.jsonl",
        [_record("q2", ["y.md"]), _record("q1", ["a.md", "c.md", "d.md"])],
    )

    comparison = compare_retriever_evaluations(baseline_dir=baseline, candidate_dir=candidate)

    assert comparison.summary.query_count == 2
    assert comparison.summary.top1_same_count == 1
    assert comparison.query_diffs[0].query_id == "q1"
    assert comparison.query_diffs[0].top5_overlap_count == 2
    assert comparison.query_diffs[0].top5_jaccard == 0.5
