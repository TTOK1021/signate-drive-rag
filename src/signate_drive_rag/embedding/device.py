"""Dense埋め込みのデバイスとdtypeを解決する。"""

from __future__ import annotations

from signate_drive_rag.embedding.models import ResolvedEmbeddingDevice
from signate_drive_rag.ocr.device import is_torch_cuda_available, resolve_ocr_gpu_flag

SUPPORTED_MODEL_DTYPES = ("auto", "float32", "float16", "bfloat16")


def resolve_embedding_device_and_dtype(
    *,
    device: str,
    model_dtype: str,
) -> ResolvedEmbeddingDevice:
    """OCRと同じcpu/gpu/auto規則でDense実行条件を決める。"""
    requested_device = device.strip().lower()
    requested_dtype = model_dtype.strip().lower()
    if requested_dtype not in SUPPORTED_MODEL_DTYPES:
        raise ValueError(
            "model-dtypeはauto、float32、float16、bfloat16のいずれかを指定してください。"
        )
    if requested_device == "gpu" and not is_torch_cuda_available():
        raise ValueError("device=gpuが指定されましたが、CUDA対応Torchを利用できません。")
    use_gpu = resolve_ocr_gpu_flag(requested_device)
    resolved_device = "cuda" if use_gpu else "cpu"
    resolved_dtype = _resolve_dtype(requested_dtype, resolved_device)
    return ResolvedEmbeddingDevice(
        requested_device=requested_device,
        resolved_device=resolved_device,
        requested_dtype=requested_dtype,
        model_dtype=resolved_dtype,
        output_dtype="float32",
    )


def _resolve_dtype(requested_dtype: str, resolved_device: str) -> str:
    if requested_dtype == "auto":
        return "float16" if resolved_device == "cuda" else "float32"
    if requested_dtype == "float16" and resolved_device == "cpu":
        raise ValueError("CPUではmodel-dtype=float16を使用しません。")
    if requested_dtype == "bfloat16" and not _is_bfloat16_supported(resolved_device):
        raise ValueError("現在のデバイスではmodel-dtype=bfloat16を使用できません。")
    return requested_dtype


def _is_bfloat16_supported(resolved_device: str) -> bool:
    if resolved_device != "cuda":
        return False
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_bf16_supported())


def torch_dtype_name_to_dtype(dtype_name: str) -> object:
    """文字列dtypeをtorch.dtypeへ変換する。"""
    import torch

    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_name]
