"""hybrid-searchコマンドの統合テスト。"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from typer.testing import CliRunner

import signate_drive_rag.cli as cli
from signate_drive_rag.retrieval import SearchResult

runner = CliRunner()


class FakeRetriever:
    """固定した検索結果を返す。"""

    def __init__(self, results: tuple[SearchResult, ...]) -> None:
        self.results = results

    def search(self, query: str, top_k: int) -> tuple[SearchResult, ...]:
        """固定順位をtop_kまで返す。"""
        return self.results[:top_k]


def _result(chunk_id: str, relative_path: str, channel: str) -> SearchResult:
    return SearchResult(
        rank=1,
        chunk_id=chunk_id,
        relative_path=relative_path,
        locator="item:1",
        parser_name="plain_text",
        unit_type="text",
        score=1.0,
        channel_ranks={channel: 1},
        text="回答候補",
        metadata={},
    )


def test_hybrid_search_command_fuses_indexes_and_displays_path_channel(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """同一コーパスの両indexを読み、明示ファイル名を優先して表示する。"""
    dense_manifest = {"source": {"chunks_sha256": "same"}}
    bm25_manifest = {"source_sha256": "same"}
    monkeypatch.setattr(
        cli,
        "load_dense_index",
        lambda _: SimpleNamespace(manifest=dense_manifest),
    )
    monkeypatch.setattr(
        cli,
        "load_bm25_index",
        lambda _: SimpleNamespace(manifest=bm25_manifest, records=()),
    )
    monkeypatch.setattr(cli, "SentenceTransformerDenseEmbeddingModel", lambda _: object())
    monkeypatch.setattr(
        cli,
        "DenseRetriever",
        lambda *_: FakeRetriever(
            (
                _result("other", "別案件/報告書.pdf", "dense"),
                _result("target", "対象/最終報告書.pdf", "dense"),
            )
        ),
    )
    monkeypatch.setattr(
        cli,
        "Bm25Retriever",
        lambda *_args, **_kwargs: FakeRetriever(
            (
                _result("other", "別案件/報告書.pdf", "content_word"),
                _result("target", "対象/最終報告書.pdf", "content_word"),
            )
        ),
    )
    output_path = tmp_path / "results.json"

    command_result = runner.invoke(
        cli.app,
        [
            "hybrid-search",
            "--query",
            "最終報告書.pdfの値",
            "--output",
            str(output_path),
        ],
    )

    assert command_result.exit_code == 0, command_result.stdout
    assert "file: 対象/最終報告書.pdf" in command_result.stdout
    assert "path=1" in command_result.stdout
    assert output_path.is_file()


def test_hybrid_search_command_rejects_indexes_from_different_corpora(
    monkeypatch: Any,
) -> None:
    """入力chunksのhashが異なるindexを混在させない。"""
    monkeypatch.setattr(
        cli,
        "load_dense_index",
        lambda _: SimpleNamespace(manifest={"source": {"chunks_sha256": "dense"}}),
    )
    monkeypatch.setattr(
        cli,
        "load_bm25_index",
        lambda _: SimpleNamespace(manifest={"source_sha256": "bm25"}),
    )

    command_result = runner.invoke(
        cli.app,
        ["hybrid-search", "--query", "質問"],
    )

    assert command_result.exit_code == 2
    assert "入力chunks SHA-256が一致しません" in command_result.stderr


def test_hybrid_search_command_applies_cross_encoder_reranking(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """明示指定時だけhybrid候補をCross-Encoder再ランキングへ渡す。"""
    dense_manifest = {"source": {"chunks_sha256": "same"}}
    bm25_manifest = {"source_sha256": "same"}
    monkeypatch.setattr(
        cli,
        "load_dense_index",
        lambda _: SimpleNamespace(manifest=dense_manifest),
    )
    monkeypatch.setattr(
        cli,
        "load_bm25_index",
        lambda _: SimpleNamespace(manifest=bm25_manifest, records=()),
    )
    monkeypatch.setattr(cli, "SentenceTransformerDenseEmbeddingModel", lambda _: object())
    monkeypatch.setattr(
        cli,
        "DenseRetriever",
        lambda *_: FakeRetriever((_result("dense", "資料/a.txt", "dense"),)),
    )
    monkeypatch.setattr(
        cli,
        "Bm25Retriever",
        lambda *_args, **_kwargs: FakeRetriever((_result("bm25", "資料/b.txt", "content_word"),)),
    )
    received: dict[str, Any] = {}

    def create_reranking_retriever(candidate_retriever: Any, **kwargs: Any) -> FakeRetriever:
        received.update(kwargs)
        reranked = _result("reranked", "資料/c.txt", "cross_encoder")
        return FakeRetriever((reranked,))

    monkeypatch.setattr(cli, "_create_reranking_retriever", create_reranking_retriever)
    reranker_dir = tmp_path / "reranker"

    command_result = runner.invoke(
        cli.app,
        [
            "hybrid-search",
            "--query",
            "質問",
            "--rerank",
            "--reranker-model-dir",
            str(reranker_dir),
            "--rerank-candidate-multiplier",
            "4",
        ],
    )

    assert command_result.exit_code == 0, command_result.stdout
    assert "再ランキング: 有効" in command_result.stdout
    assert "cross_encoder=1" in command_result.stdout
    assert received["model_dir"] == reranker_dir
    assert received["candidate_multiplier"] == 4
