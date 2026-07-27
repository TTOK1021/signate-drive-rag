"""ローカルvLLMの実モデルスモークテスト。"""

import os

import pytest

from signate_drive_rag.generation import (
    ChatMessage,
    GenerationConfig,
    OpenAiCompatibleGenerationClient,
)


@pytest.mark.llm_real
def test_vllm_generates_grounded_answer_without_thinking() -> None:
    """準備済みvLLMが根拠を引用し、内部思考を出力しないことを確認する。"""
    base_url = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    model = os.getenv("LLM_SERVED_MODEL_NAME", "qwen3-8b-awq")
    client = OpenAiCompatibleGenerationClient(
        base_url=base_url,
        model=model,
        timeout_seconds=120.0,
    )
    health = client.health_check()
    if not health.is_healthy:
        pytest.skip(health.detail)

    result = client.generate(
        (
            ChatMessage(
                role="system",
                content=(
                    "参考資料だけを根拠に回答し、主張には[S1]を引用してください。"
                    "内部思考は出力しないでください。"
                ),
            ),
            ChatMessage(
                role="user",
                content="質問: 日本の首都はどこですか\n参考資料:\n[S1]\n日本の首都は東京です。",
            ),
        ),
        generation_config=GenerationConfig(max_tokens=64),
    )

    assert result.content
    assert "[S1]" in result.content
    assert "<think>" not in result.content.lower()
