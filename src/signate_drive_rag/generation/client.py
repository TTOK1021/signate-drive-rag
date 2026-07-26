"""OpenAI互換Chat Completions APIのローカルLLMクライアント。"""

from __future__ import annotations

import logging
import time
from urllib.parse import urlparse

import httpx

from signate_drive_rag.generation.models import (
    ChatMessage,
    GenerationConfig,
    GenerationHealth,
    GenerationResult,
    TokenUsage,
)

LOCAL_LLM_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
logger = logging.getLogger(__name__)


class GenerationClientError(RuntimeError):
    """LLMサーバーとの通信または応答が不正な場合の例外。"""


class GenerationServerUnavailableError(GenerationClientError):
    """LLMサーバーへ接続できない場合の例外。"""


class GenerationModelNotFoundError(GenerationClientError):
    """指定したLLMモデルがサーバーに存在しない場合の例外。"""


class GenerationTimeoutError(GenerationClientError):
    """LLM APIが時間内に応答しない場合の例外。"""


class GenerationRequestError(GenerationClientError):
    """LLM APIが不正なHTTP応答を返した場合の例外。"""


class GenerationEmptyResponseError(GenerationClientError):
    """LLM APIの回答本文が空の場合の例外。"""


class OpenAiCompatibleGenerationClient:
    """localhost上のvLLM OpenAI互換APIを利用する。"""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float = 120.0,
        api_key: str = "EMPTY",
        allow_remote_endpoint: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """接続先を検証し、APIキーを外へ露出しないHTTPクライアントを作る。"""
        if timeout_seconds <= 0:
            raise ValueError("timeout_secondsは0より大きい必要があります。")
        _validate_base_url(base_url, allow_remote_endpoint=allow_remote_endpoint)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    def health_check(self) -> GenerationHealth:
        """models APIを確認し、接続失敗は機密情報なしの状態へ変換する。"""
        logger.info("LLM health checkを開始します。", extra={"model": self.model})
        try:
            response = self._client.get(f"{self.base_url}/models")
            response.raise_for_status()
            payload = response.json()
            model_ids = _model_ids(payload)
        except (httpx.TimeoutException, httpx.NetworkError) as error:
            return GenerationHealth(
                is_healthy=False,
                model_found=False,
                available_models=(),
                detail=f"LLMサーバーへ接続できません: {type(error).__name__}",
            )
        except (httpx.HTTPStatusError, ValueError, TypeError) as error:
            return GenerationHealth(
                is_healthy=False,
                model_found=False,
                available_models=(),
                detail=f"models APIの応答が不正です: {type(error).__name__}",
            )
        model_found = self.model in model_ids
        logger.info(
            "LLM health checkを完了しました。",
            extra={"model": self.model, "model_found": model_found},
        )
        return GenerationHealth(
            is_healthy=model_found,
            model_found=model_found,
            available_models=model_ids,
            detail="ok" if model_found else f"指定モデルが見つかりません: {self.model}",
        )

    def generate(
        self,
        messages: tuple[ChatMessage, ...],
        *,
        generation_config: GenerationConfig,
    ) -> GenerationResult:
        """非思考設定を明示したChat Completions要求を送る。"""
        if not messages:
            raise ValueError("messagesは1件以上必要です。")
        if generation_config.max_tokens <= 0:
            raise ValueError("max_tokensは1以上である必要があります。")
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content} for message in messages
            ],
            "temperature": generation_config.temperature,
            "top_p": generation_config.top_p,
            "max_tokens": generation_config.max_tokens,
            "seed": generation_config.seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started_at = time.perf_counter()
        logger.info("LLM生成を開始します。", extra={"model": self.model})
        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                json=request_payload,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as error:
            raise GenerationTimeoutError("LLM APIがタイムアウトしました。") from error
        except httpx.NetworkError as error:
            raise GenerationServerUnavailableError("LLMサーバーへ接続できません。") from error
        except httpx.HTTPStatusError as error:
            raise GenerationRequestError(
                f"LLM APIがHTTP {error.response.status_code}を返しました。"
            ) from error
        except (ValueError, TypeError) as error:
            raise GenerationRequestError("LLM APIのJSON応答が不正です。") from error
        elapsed_seconds = time.perf_counter() - started_at
        logger.info(
            "LLM生成を完了しました。",
            extra={"model": self.model, "elapsed_seconds": elapsed_seconds},
        )
        return _generation_result(payload, elapsed_seconds=elapsed_seconds)


def _validate_base_url(base_url: str, *, allow_remote_endpoint: bool) -> None:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
        raise ValueError("llm-base-urlは有効なHTTP URLである必要があります。")
    if not allow_remote_endpoint and parsed.hostname.lower() not in LOCAL_LLM_HOSTS:
        raise ValueError(
            "外部LLM endpointは既定で使用できません。"
            "明示的に許可する場合だけallow_remote_endpointを有効にしてください。"
        )


def _model_ids(payload: object) -> tuple[str, ...]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("models APIにdata配列がありません。")
    model_ids = []
    for item in payload["data"]:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            model_ids.append(item["id"])
    return tuple(sorted(model_ids))


def _generation_result(payload: object, *, elapsed_seconds: float) -> GenerationResult:
    if not isinstance(payload, dict):
        raise GenerationRequestError("Chat Completions応答がオブジェクトではありません。")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise GenerationRequestError("Chat Completions応答にchoicesがありません。")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise GenerationRequestError("Chat Completions応答に回答本文がありません。")
    content = message["content"].strip()
    if content == "":
        raise GenerationEmptyResponseError("LLM APIの回答本文が空です。")
    usage_payload = payload.get("usage", {})
    if not isinstance(usage_payload, dict):
        usage_payload = {}
    usage = TokenUsage(
        prompt_tokens=_non_negative_int(usage_payload.get("prompt_tokens")),
        completion_tokens=_non_negative_int(usage_payload.get("completion_tokens")),
        total_tokens=_non_negative_int(usage_payload.get("total_tokens")),
    )
    finish_reason = choice.get("finish_reason")
    return GenerationResult(
        content=content,
        model=str(payload.get("model", "")),
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        usage=usage,
        elapsed_seconds=elapsed_seconds,
        request_id=_safe_request_id(payload.get("id")),
    )


def _non_negative_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _safe_request_id(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 200:
        return None
    return value
