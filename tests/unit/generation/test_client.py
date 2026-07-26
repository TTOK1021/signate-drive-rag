"""OpenAI互換生成クライアントのテスト。"""

import json
import logging

import httpx
import pytest

from signate_drive_rag.generation import (
    ChatMessage,
    GenerationConfig,
    GenerationEmptyResponseError,
    GenerationRequestError,
    GenerationTimeoutError,
    OpenAiCompatibleGenerationClient,
)


def test_generation_client_checks_model_and_sends_reproducible_request() -> None:
    """モデル確認と非思考を含む再現可能な生成設定を送信する。"""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3-8b-awq"}]})
        return httpx.Response(
            200,
            json={
                "id": "request-1",
                "model": "qwen3-8b-awq",
                "choices": [
                    {
                        "message": {"content": "回答です [S1]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "total_tokens": 14,
                },
            },
        )

    client = OpenAiCompatibleGenerationClient(
        base_url="http://127.0.0.1:8000/v1",
        model="qwen3-8b-awq",
        timeout_seconds=7.5,
        transport=httpx.MockTransport(handler),
    )

    health = client.health_check()
    result = client.generate(
        (ChatMessage(role="user", content="質問"),),
        generation_config=GenerationConfig(
            temperature=0.0,
            top_p=1.0,
            max_tokens=123,
            seed=42,
        ),
    )

    assert health.is_healthy
    assert health.model_found
    assert health.available_models == ("qwen3-8b-awq",)
    payload = json.loads(requests[1].content)
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 123
    assert payload["seed"] == 42
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert result.content == "回答です [S1]"
    assert result.finish_reason == "stop"
    assert result.usage.total_tokens == 14
    assert result.request_id == "request-1"
    assert client.timeout_seconds == 7.5


def test_generation_client_reports_missing_model() -> None:
    """models APIに指定モデルがない場合は不健康として返す。"""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [{"id": "other"}]})
    )
    client = OpenAiCompatibleGenerationClient(
        base_url="http://localhost:8000/v1",
        model="qwen3-8b-awq",
        transport=transport,
    )

    health = client.health_check()

    assert not health.is_healthy
    assert not health.model_found
    assert health.available_models == ("other",)


@pytest.mark.parametrize(
    ("response", "error_type"),
    [
        (
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
            ),
            GenerationEmptyResponseError,
        ),
        (httpx.Response(500, text="internal"), GenerationRequestError),
    ],
)
def test_generation_client_handles_invalid_responses(
    response: httpx.Response,
    error_type: type[Exception],
) -> None:
    """空回答とHTTPエラーを明確な生成例外へ変換する。"""
    client = OpenAiCompatibleGenerationClient(
        base_url="http://127.0.0.1:8000/v1",
        model="qwen3-8b-awq",
        transport=httpx.MockTransport(lambda request: response),
    )

    with pytest.raises(error_type):
        client.generate(
            (ChatMessage(role="user", content="質問"),),
            generation_config=GenerationConfig(),
        )


def test_generation_client_handles_timeout() -> None:
    """HTTP timeoutを呼び出し元が識別できる例外へ変換する。"""

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    client = OpenAiCompatibleGenerationClient(
        base_url="http://127.0.0.1:8000/v1",
        model="qwen3-8b-awq",
        transport=httpx.MockTransport(timeout_handler),
    )

    with pytest.raises(GenerationTimeoutError):
        client.generate(
            (ChatMessage(role="user", content="質問"),),
            generation_config=GenerationConfig(),
        )


def test_generation_client_rejects_remote_endpoint_by_default() -> None:
    """社内文書を外部送信しない既定値として外部hostを拒否する。"""
    with pytest.raises(ValueError, match="外部LLM"):
        OpenAiCompatibleGenerationClient(
            base_url="https://example.com/v1",
            model="qwen3-8b-awq",
        )


def test_generation_client_does_not_log_api_key(caplog: pytest.LogCaptureFixture) -> None:
    """health checkログへAPIキーを含めない。"""
    secret = "secret-value"
    client = OpenAiCompatibleGenerationClient(
        base_url="http://127.0.0.1:8000/v1",
        model="qwen3-8b-awq",
        api_key=secret,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [{"id": "qwen3-8b-awq"}]})
        ),
    )

    with caplog.at_level(logging.INFO):
        client.health_check()

    assert secret not in caplog.text
