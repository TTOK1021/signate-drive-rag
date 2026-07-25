"""Dense Retrievalインデックス成果物の保存と読み込み。"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from signate_drive_rag.dense_index.models import (
    DENSE_INDEX_SCHEMA_VERSION,
    DENSE_INDEX_TYPE,
    DenseIndexBuildResult,
    DenseIndexError,
    DensePayload,
    LoadedDenseIndex,
)
from signate_drive_rag.domain.extracted_document import JsonValue

MANIFEST_FILE_NAME = "manifest.json"
INDEX_FILE_NAME = "index.faiss"
PAYLOADS_FILE_NAME = "payloads.jsonl"
SUMMARY_FILE_NAME = "summary.json"
VALIDATION_FILE_NAME = "validation.json"
REPORT_FILE_NAME = "report.md"
BUILD_STATE_FILE_NAME = "build_state.json"


def save_dense_index(
    result: DenseIndexBuildResult,
    output_dir: Path,
    *,
    overwrite: bool,
) -> None:
    """途中停止時に完成品へ見えないよう一時ディレクトリで組み立てる。"""
    if output_dir.exists() and not overwrite:
        raise DenseIndexError(f"出力ディレクトリが既に存在します: {output_dir}")

    temporary_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)
    try:
        _write_json_atomic(temporary_dir / MANIFEST_FILE_NAME, result.manifest)
        _write_jsonl_atomic(
            temporary_dir / PAYLOADS_FILE_NAME,
            (_payload_to_record(payload) for payload in result.payloads),
        )
        _write_json_atomic(temporary_dir / SUMMARY_FILE_NAME, asdict(result.summary))
        _write_json_atomic(temporary_dir / VALIDATION_FILE_NAME, asdict(result.validation))
        _write_json_atomic(temporary_dir / BUILD_STATE_FILE_NAME, result.build_state)
        _write_text_atomic(temporary_dir / REPORT_FILE_NAME, result.report_markdown)
        _write_faiss_index(temporary_dir / INDEX_FILE_NAME, result.index)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temporary_dir.rename(output_dir)
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def load_dense_index(index_dir: Path) -> LoadedDenseIndex:
    """保存済みDense Retrievalインデックスを検証しながら読み込む。"""
    if not index_dir.exists():
        raise DenseIndexError(f"Dense indexディレクトリが存在しません: {index_dir}")
    if not index_dir.is_dir():
        raise DenseIndexError(f"Dense indexパスがディレクトリではありません: {index_dir}")

    manifest = _load_json(index_dir / MANIFEST_FILE_NAME)
    _validate_manifest(manifest)
    index = _read_faiss_index(index_dir / INDEX_FILE_NAME)
    payloads = _load_payloads(index_dir / PAYLOADS_FILE_NAME)
    if int(index.ntotal) != len(payloads):
        raise DenseIndexError("index.faissの件数とpayloads.jsonlの件数が一致しません。")
    summary = _load_json(index_dir / SUMMARY_FILE_NAME)
    validation = _load_json(index_dir / VALIDATION_FILE_NAME)
    return LoadedDenseIndex(
        manifest=manifest,
        index=index,
        payloads=payloads,
        summary=summary,
        validation=validation,
    )


def _write_faiss_index(path: Path, index: Any) -> None:
    import faiss

    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        faiss.write_index(index, str(temporary_path))
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _read_faiss_index(path: Path) -> Any:
    import faiss

    if not path.is_file():
        raise DenseIndexError(f"index.faissが存在しません: {path}")
    return faiss.read_index(str(path))


def _write_json_atomic(path: Path, record: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_jsonl_atomic(path: Path, records: Any) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output_file:
            for record in records:
                output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        temporary_path.write_text(text, encoding="utf-8", newline="\n")
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _load_json(path: Path) -> dict[str, JsonValue]:
    if not path.is_file():
        raise DenseIndexError(f"必須ファイルが存在しません: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DenseIndexError(f"{path.name}はJSONオブジェクトである必要があります。")
    return cast(dict[str, JsonValue], value)


def _validate_manifest(manifest: dict[str, JsonValue]) -> None:
    if manifest.get("schema_version") != DENSE_INDEX_SCHEMA_VERSION:
        raise DenseIndexError("未対応のDense index schema_versionです。")
    if manifest.get("index_type") != DENSE_INDEX_TYPE:
        raise DenseIndexError("IndexFlatIP以外のDense indexは未対応です。")


def _load_payloads(path: Path) -> tuple[DensePayload, ...]:
    if not path.is_file():
        raise DenseIndexError(f"payloads.jsonlが存在しません: {path}")
    payloads: list[DensePayload] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if line.strip() == "":
                raise DenseIndexError(f"{path}:{line_number}: 空行は使用できません。")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise DenseIndexError(f"{path}:{line_number}: JSONオブジェクトが必要です。")
            payloads.append(_payload_from_record(value, path, line_number))
    if [payload.row_id for payload in payloads] != list(range(len(payloads))):
        raise DenseIndexError("payloads.jsonlのrow_idが0から連続していません。")
    return tuple(payloads)


def _payload_from_record(record: dict[str, Any], path: Path, line_number: int) -> DensePayload:
    metadata = record.get("metadata", {})
    if not isinstance(metadata, dict):
        raise DenseIndexError(f"{path}:{line_number}: metadataはJSONオブジェクトが必要です。")
    return DensePayload(
        row_id=_require_int(record, "row_id", path, line_number),
        chunk_id=_require_str(record, "chunk_id", path, line_number),
        relative_path=_require_str(record, "relative_path", path, line_number),
        locator=_optional_str(record, "locator", path, line_number),
        unit_type=_require_str(record, "unit_type", path, line_number),
        parser_name=_require_str(record, "parser_name", path, line_number),
        suffix=_require_str(record, "suffix", path, line_number),
        text=_require_str(record, "text", path, line_number),
        metadata=cast(dict[str, JsonValue], metadata),
        embedding_text_sha256=_require_str(record, "embedding_text_sha256", path, line_number),
        token_count=_require_int(record, "token_count", path, line_number),
    )


def _payload_to_record(payload: DensePayload) -> dict[str, Any]:
    return {
        "row_id": payload.row_id,
        "chunk_id": payload.chunk_id,
        "relative_path": payload.relative_path,
        "locator": payload.locator,
        "unit_type": payload.unit_type,
        "parser_name": payload.parser_name,
        "suffix": payload.suffix,
        "text": payload.text,
        "metadata": payload.metadata,
        "embedding_text_sha256": payload.embedding_text_sha256,
        "token_count": payload.token_count,
    }


def _require_str(record: dict[str, Any], field_name: str, path: Path, line_number: int) -> str:
    value = record.get(field_name)
    if not isinstance(value, str):
        raise DenseIndexError(f"{path}:{line_number}: {field_name}は文字列が必要です。")
    return value


def _optional_str(
    record: dict[str, Any],
    field_name: str,
    path: Path,
    line_number: int,
) -> str | None:
    value = record.get(field_name)
    if value is None or isinstance(value, str):
        return value
    raise DenseIndexError(f"{path}:{line_number}: {field_name}は文字列またはnullが必要です。")


def _require_int(record: dict[str, Any], field_name: str, path: Path, line_number: int) -> int:
    value = record.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise DenseIndexError(f"{path}:{line_number}: {field_name}は整数が必要です。")
    return value
