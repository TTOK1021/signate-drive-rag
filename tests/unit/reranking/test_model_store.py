"""再ランキングモデル準備処理のテスト。"""

import json
from pathlib import Path
from typing import Any

import huggingface_hub
import pytest

from signate_drive_rag.reranking import (
    RerankerModelPrepareError,
    prepare_reranker_model,
)


class FakeModelInfo:
    """解決済みcommitを返すモデル情報。"""

    sha = "b" * 40


class FakeHfApi:
    """外部通信なしでrevisionを解決するAPI。"""

    def model_info(self, model_name: str, *, revision: str) -> FakeModelInfo:
        """入力されたモデル名とrevisionを検証する。"""
        assert model_name == "BAAI/bge-reranker-v2-m3"
        assert revision == "main"
        return FakeModelInfo()


def fake_snapshot_download(
    *,
    repo_id: str,
    revision: str,
    local_dir: str,
    **kwargs: Any,
) -> str:
    """最小限のモデルファイルを保存する。"""
    assert repo_id == "BAAI/bge-reranker-v2-m3"
    assert revision == "b" * 40
    model_dir = Path(local_dir)
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"weights")
    return str(model_dir)


def test_prepare_reranker_model_pins_revision_and_writes_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """解決commit、ファイルhash、モデル属性を決定的に保存する。"""
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    output_dir = tmp_path / "reranker"

    manifest = prepare_reranker_model(
        model_name="BAAI/bge-reranker-v2-m3",
        revision="main",
        output_dir=output_dir,
        overwrite=False,
    )

    records = [
        json.loads(line)
        for line in (output_dir / "files.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert manifest["resolved_revision"] == "b" * 40
    assert manifest["architecture"] == "cross_encoder"
    assert manifest["languages"] == ["multilingual"]
    assert manifest["trust_remote_code"] is False
    assert manifest["file_count"] == 2
    assert [record["relative_path"] for record in records] == [
        "config.json",
        "model.safetensors",
    ]
    assert (output_dir / "manifest.json").is_file()
    assert not output_dir.with_name("reranker.tmp").exists()


def test_prepare_reranker_model_keeps_existing_output_without_overwrite(
    tmp_path: Path,
) -> None:
    """上書き指定がない既存モデルを変更しない。"""
    output_dir = tmp_path / "reranker"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(RerankerModelPrepareError):
        prepare_reranker_model(
            model_name="BAAI/bge-reranker-v2-m3",
            revision="main",
            output_dir=output_dir,
            overwrite=False,
        )

    assert sentinel.read_text(encoding="utf-8") == "keep"
