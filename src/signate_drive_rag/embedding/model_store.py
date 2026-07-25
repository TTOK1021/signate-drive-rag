"""Dense埋め込みモデルを明示的に準備してmanifestへ記録する。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path
from typing import Any

from signate_drive_rag.embedding.models import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MAX_SEQUENCE_LENGTH,
)


class EmbeddingModelPrepareError(RuntimeError):
    """埋め込みモデル準備に失敗した場合の例外。"""


def prepare_embedding_model(
    *,
    model_name: str,
    revision: str,
    output_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    """Hugging Faceからモデルを取得し、ローカル利用用manifestを作る。"""
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise EmbeddingModelPrepareError(
                "出力先が既に存在します。"
                f"上書きする場合は--overwriteを指定してください: {output_dir}"
            )
        shutil.rmtree(output_dir)
    model_output_dir = output_dir / "model"
    model_output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            model_name,
            revision=revision,
            trust_remote_code=False,
        )
        model.max_seq_length = EMBEDDING_MAX_SEQUENCE_LENGTH
        model.save_pretrained(str(model_output_dir))
        resolved_revision = _resolved_revision(model, revision)
    except Exception as error:
        raise EmbeddingModelPrepareError(f"埋め込みモデル準備に失敗しました: {error}") from error

    files = _model_files(output_dir)
    _write_jsonl_atomic(output_dir / "files.jsonl", files)
    files_sha256 = _sha256_records(files)
    manifest = {
        "schema_version": 1,
        "model_name": model_name,
        "requested_revision": revision,
        "resolved_revision": resolved_revision,
        "license": "MIT",
        "embedding_dimension": EMBEDDING_DIMENSION,
        "max_sequence_length": EMBEDDING_MAX_SEQUENCE_LENGTH,
        "languages": ["multilingual"],
        "trust_remote_code": False,
        "files_sha256": files_sha256,
        "dependencies": _dependency_versions(),
    }
    _write_json_atomic(output_dir / "manifest.json", manifest)
    return manifest


def _resolved_revision(model: Any, fallback: str) -> str:
    first_module = model[0] if hasattr(model, "__getitem__") else None
    auto_model = getattr(first_module, "auto_model", None)
    config = getattr(auto_model, "config", None)
    commit_hash = getattr(config, "_commit_hash", None)
    return commit_hash if isinstance(commit_hash, str) and commit_hash else fallback


def _model_files(output_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(
        output_dir.rglob("*"),
        key=lambda item: item.relative_to(output_dir).as_posix(),
    ):
        if not path.is_file() or path.suffix == ".tmp" or path.name == "manifest.json":
            continue
        records.append(
            {
                "relative_path": path.relative_to(output_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return records


def _dependency_versions() -> dict[str, str]:
    versions = {}
    for package_name in ("sentence-transformers", "transformers", "huggingface-hub", "torch"):
        try:
            versions[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return dict(sorted(versions.items()))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_records(records: list[dict[str, Any]]) -> str:
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_json_atomic(path: Path, record: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary_path.replace(path)
