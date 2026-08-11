"""Cross-Encoderモデルをローカル利用向けに準備する。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path
from typing import Any


class RerankerModelPrepareError(RuntimeError):
    """再ランキングモデル準備に失敗した場合の例外。"""


def prepare_reranker_model(
    *,
    model_name: str,
    revision: str,
    output_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    """Hugging Faceモデルをcommitへ固定し、ローカル成果物へ保存する。"""
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise RerankerModelPrepareError(
            f"出力先が既に存在します。上書きには--overwriteが必要です: {output_dir}"
        )
    temporary_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        from huggingface_hub import HfApi, snapshot_download

        model_info = HfApi().model_info(model_name, revision=revision)
        resolved_revision = model_info.sha
        if not isinstance(resolved_revision, str) or resolved_revision == "":
            raise RerankerModelPrepareError("モデルrevisionをcommit hashへ解決できませんでした。")
        snapshot_download(
            repo_id=model_name,
            revision=resolved_revision,
            local_dir=str(temporary_dir / "model"),
        )
        files = _model_files(temporary_dir / "model")
        _write_jsonl(temporary_dir / "files.jsonl", files)
        manifest = {
            "schema_version": 1,
            "model_name": model_name,
            "requested_revision": revision,
            "resolved_revision": resolved_revision,
            "license": "Apache-2.0",
            "architecture": "cross_encoder",
            "languages": ["multilingual"],
            "trust_remote_code": False,
            "files_sha256": _sha256_records(files),
            "file_count": len(files),
            "total_size_bytes": sum(record["size_bytes"] for record in files),
            "dependencies": {
                "huggingface_hub": importlib.metadata.version("huggingface-hub"),
                "sentence_transformers": importlib.metadata.version("sentence-transformers"),
            },
        }
        _write_json(temporary_dir / "manifest.json", manifest)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temporary_dir.rename(output_dir)
        return manifest
    except Exception as error:
        # 中断したモデルを完成品として誤認しないため、一時成果物は必ず除去する。
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        if isinstance(error, RerankerModelPrepareError):
            raise
        raise RerankerModelPrepareError(f"再ランキングモデル準備に失敗しました: {error}") from error


def _model_files(model_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(
        model_dir.rglob("*"), key=lambda item: item.relative_to(model_dir).as_posix()
    ):
        if path.is_symlink():
            raise RerankerModelPrepareError(f"symlinkはモデル成果物へ保存できません: {path.name}")
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        records.append(
            {
                "relative_path": path.relative_to(model_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return records


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_records(records: list[dict[str, Any]]) -> str:
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
