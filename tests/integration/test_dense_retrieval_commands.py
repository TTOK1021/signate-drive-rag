"""Dense Retrieval CLIの統合テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import signate_drive_rag.cli as cli
from signate_drive_rag.cli import app
from signate_drive_rag.embedding.models import EMBEDDING_DIMENSION

runner = CliRunner()


class FakeCliEmbeddingModel:
    """CLIテストで実モデルをロードしないための埋め込みモデル。"""

    dimension = EMBEDDING_DIMENSION
    max_sequence_length = 8192
    instances_created = 0

    def __init__(self, options: object) -> None:
        type(self).instances_created += 1
        self.options = options

    def count_tokens(self, text: str) -> int:
        """文字数をtoken数の代用にする。"""
        return len(text)

    def encode_documents(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        """文書を決定的な単位vectorへ変換する。"""
        return np.vstack([_vector(text) for text in texts])

    def encode_queries(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        """queryを文書と同じ空間へ変換する。"""
        return np.vstack([_vector(text) for text in texts])


def _vector(text: str) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    if "alpha" in text:
        vector[0] = 1.0
    elif "beta" in text:
        vector[1] = 1.0
    else:
        vector[2] = 1.0
    return vector


def _write_chunks(path: Path) -> None:
    records = [
        {
            "chunk_id": "alpha",
            "relative_path": "資料/a.txt",
            "parser_name": "plain_text",
            "unit_type": "text",
            "text": "alpha text",
            "locator": "line:1",
            "source_unit_indices": [0],
            "chunk_index": 0,
            "metadata": {"suffix": ".txt"},
        },
        {
            "chunk_id": "beta",
            "relative_path": "資料/b.txt",
            "parser_name": "plain_text",
            "unit_type": "text",
            "text": "beta text",
            "locator": "line:1",
            "source_unit_indices": [0],
            "chunk_index": 1,
            "metadata": {"suffix": ".txt"},
        },
    ]
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _write_queries(path: Path) -> None:
    records = [
        {
            "query_id": "q1",
            "query": "alpha",
            "query_type": "exact",
            "expected_relevant": [{"relative_path": "資料/a.txt", "locator": None}],
            "notes": "",
        }
    ]
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _write_model_manifest(model_dir: Path) -> None:
    model_dir.mkdir(parents=True)
    (model_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_name": "BAAI/bge-m3",
                "requested_revision": "test",
                "resolved_revision": "test",
                "license": "MIT",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_prepare_embedding_model_command_can_be_stubbed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare-embedding-modelコマンドの引数と表示を確認する。"""

    def fake_prepare_embedding_model_artifacts(**kwargs: object) -> dict[str, object]:
        return {
            "model_name": kwargs["model_name"],
            "resolved_revision": kwargs["revision"],
        }

    monkeypatch.setattr(
        cli,
        "prepare_embedding_model_artifacts",
        fake_prepare_embedding_model_artifacts,
    )

    result = runner.invoke(
        app,
        [
            "prepare-embedding-model",
            "--model-dir",
            str(tmp_path / "model"),
            "--revision",
            "abc",
        ],
    )

    assert result.exit_code == 0
    assert "埋め込みモデル準備を完了しました" in result.stdout


def test_dense_retrieval_commands_build_search_evaluate_and_compare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense Retrievalの主要CLIをfake modelで一通り実行できる。"""
    monkeypatch.setattr(cli, "SentenceTransformerDenseEmbeddingModel", FakeCliEmbeddingModel)
    chunks_path = tmp_path / "chunks.jsonl"
    model_dir = tmp_path / "model"
    index_dir = tmp_path / "dense-index"
    queries_path = tmp_path / "queries.jsonl"
    dense_eval_dir = tmp_path / "dense-eval"
    bm25_eval_dir = tmp_path / "bm25-eval"
    comparison_dir = tmp_path / "comparison"
    _write_chunks(chunks_path)
    _write_model_manifest(model_dir)
    _write_queries(queries_path)

    build_result = runner.invoke(
        app,
        [
            "build-dense-index",
            "--chunks",
            str(chunks_path),
            "--model-dir",
            str(model_dir),
            "--output-dir",
            str(index_dir),
            "--embedding-profile",
            "content_only",
        ],
    )
    assert build_result.exit_code == 0, build_result.stdout
    assert "埋め込みモデルを読み込みました。" in build_result.stdout
    assert "埋め込み入力・token数を準備:" in build_result.stdout
    assert "埋め込みベクトルを生成:" in build_result.stdout
    assert "FAISSインデックスを検証:" in build_result.stdout
    assert "インデックス成果物を保存しました。" in build_result.stdout
    for file_name in (
        "manifest.json",
        "index.faiss",
        "payloads.jsonl",
        "summary.json",
        "validation.json",
        "report.md",
        "build_state.json",
    ):
        assert (index_dir / file_name).exists()

    search_result = runner.invoke(
        app,
        [
            "dense-search",
            "--index-dir",
            str(index_dir),
            "--model-dir",
            str(model_dir),
            "--query",
            "alpha",
            "--top-k",
            "1",
        ],
    )
    assert search_result.exit_code == 0, search_result.stdout
    assert "dense_score=" in search_result.stdout
    assert "資料/a.txt" in search_result.stdout

    instances_before_interactive_search = FakeCliEmbeddingModel.instances_created
    interactive_result = runner.invoke(
        app,
        [
            "dense-search",
            "--index-dir",
            str(index_dir),
            "--model-dir",
            str(model_dir),
            "--top-k",
            "1",
            "--interactive",
        ],
        input="alpha\nbeta\n:quit\n",
    )
    assert interactive_result.exit_code == 0, interactive_result.stdout
    assert FakeCliEmbeddingModel.instances_created == instances_before_interactive_search + 1
    assert interactive_result.stdout.count("検索語: ") == 2
    assert interactive_result.stdout.count("dense_score=") == 2
    assert "対話検索を終了しました。" in interactive_result.stdout

    eval_result = runner.invoke(
        app,
        [
            "evaluate-search",
            "--retriever",
            "dense",
            "--index-dir",
            str(index_dir),
            "--model-dir",
            str(model_dir),
            "--queries",
            str(queries_path),
            "--output-dir",
            str(dense_eval_dir),
            "--top-k",
            "1",
            "--report-results-per-query",
            "1",
        ],
    )
    assert eval_result.exit_code == 0, eval_result.stdout
    assert (dense_eval_dir / "summary.json").exists()
    summary = json.loads((dense_eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["retriever_name"] == "dense"
    assert summary["hit_at_1_count"] == 1

    (bm25_eval_dir / "query_results.jsonl").parent.mkdir()
    (bm25_eval_dir / "query_results.jsonl").write_text(
        (dense_eval_dir / "query_results.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    compare_result = runner.invoke(
        app,
        [
            "compare-retrievers",
            "--baseline",
            str(bm25_eval_dir),
            "--candidate",
            str(dense_eval_dir),
            "--output-dir",
            str(comparison_dir),
        ],
    )
    assert compare_result.exit_code == 0, compare_result.stdout
    assert (comparison_dir / "summary.json").exists()
