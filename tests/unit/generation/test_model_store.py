"""LLMモデル準備成果物のテスト。"""

import json
from pathlib import Path
from typing import Any

import huggingface_hub
import pytest

from signate_drive_rag.generation import LlmModelPrepareError, prepare_llm_model


class FakeModelInfo:
    """固定commit hashを返すHugging Face応答。"""

    sha = "a" * 40


class FakeHfApi:
    """外部通信せずモデルrevisionを解決するAPI。"""

    def model_info(self, model_name: str, *, revision: str) -> FakeModelInfo:
        """テスト用commit情報を返す。"""
        assert model_name == "Qwen/Qwen3-8B-AWQ"
        assert revision == "main"
        return FakeModelInfo()


def fake_snapshot_download(
    *,
    repo_id: str,
    revision: str,
    local_dir: str,
    **kwargs: Any,
) -> str:
    """小さなモデルfixtureをlocal_dirへ作る。"""
    assert repo_id == "Qwen/Qwen3-8B-AWQ"
    assert revision == "a" * 40
    model_dir = Path(local_dir)
    (model_dir / "weights").mkdir(parents=True)
    (model_dir / "z.json").write_text("{}", encoding="utf-8")
    (model_dir / "weights" / "a.bin").write_bytes(b"weight")
    return str(model_dir)


def test_prepare_llm_model_pins_revision_and_writes_deterministic_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """解決commitと全ファイルhashを絶対パスなしで保存する。"""
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    output_dir = tmp_path / "llm"

    manifest = prepare_llm_model(
        model_name="Qwen/Qwen3-8B-AWQ",
        revision="main",
        served_model_name="qwen3-8b-awq",
        output_dir=output_dir,
        overwrite=False,
    )

    records = [
        json.loads(line)
        for line in (output_dir / "files.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert manifest["resolved_revision"] == "a" * 40
    assert manifest["license"] == "Apache-2.0"
    assert manifest["quantization"] == "AWQ"
    assert manifest["file_count"] == 2
    assert [record["relative_path"] for record in records] == [
        "weights/a.bin",
        "z.json",
    ]
    assert all(str(tmp_path) not in json.dumps(record) for record in records)
    assert all(len(record["sha256"]) == 64 for record in records)
    assert not (tmp_path / "llm.tmp").exists()


def test_prepare_llm_model_requires_overwrite_for_existing_output(tmp_path: Path) -> None:
    """既存モデルを明示指定なしで上書きしない。"""
    output_dir = tmp_path / "llm"
    output_dir.mkdir()
    (output_dir / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(LlmModelPrepareError, match="--overwrite"):
        prepare_llm_model(
            model_name="Qwen/Qwen3-8B-AWQ",
            revision="main",
            served_model_name="qwen3-8b-awq",
            output_dir=output_dir,
            overwrite=False,
        )
