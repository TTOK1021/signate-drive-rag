"""ローカルLLM用Docker Compose設定のテスト。"""

from pathlib import Path

import yaml


def test_llm_compose_uses_compatible_gpu_device_request() -> None:
    """GPU指定をComposeが要求するlist形式で保持する。"""
    compose_path = Path("docker-compose.llm.yml")
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    service = compose["services"]["llm"]

    assert service["image"] == "${VLLM_IMAGE:-vllm/vllm-openai:v0.8.5.post1}"
    assert service["gpus"] == [
        {
            "driver": "nvidia",
            "count": "all",
            "capabilities": ["gpu"],
        }
    ]
    assert service["ports"] == ["127.0.0.1:${LLM_PORT:-8000}:8000"]
    assert service["ipc"] == "host"
    assert service["restart"] == "no"
    assert service["environment"]["VLLM_USE_V1"] == "${VLLM_USE_V1:-0}"
    assert service["volumes"][0].endswith(":/models/qwen3-8b-awq:ro")
    assert "--default-chat-template-kwargs" not in service["command"]
    assert "--quantization" not in service["command"]
    assert service["command"][service["command"].index("--max-model-len") + 1] == (
        "${LLM_MAX_MODEL_LEN:-4096}"
    )
    assert service["command"][service["command"].index("--gpu-memory-utilization") + 1] == (
        "${LLM_GPU_MEMORY_UTILIZATION:-0.98}"
    )
    assert service["command"][service["command"].index("--cpu-offload-gb") + 1] == (
        "${LLM_CPU_OFFLOAD_GB:-1}"
    )
    assert service["command"][service["command"].index("--max-num-seqs") + 1] == (
        "${LLM_MAX_NUM_SEQS:-1}"
    )
    assert "--enforce-eager" in service["command"]
