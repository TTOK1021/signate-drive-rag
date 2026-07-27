"""ローカルLLM生成で使用する不変モデル。"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Chat Completions APIへ送る1メッセージ。"""

    role: str
    content: str


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """再現可能な回答生成設定。"""

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int = 42


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """LLM APIが返したtoken使用量。"""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """LLM APIによる回答生成結果。"""

    content: str
    model: str
    finish_reason: str | None
    usage: TokenUsage
    elapsed_seconds: float
    request_id: str | None


@dataclass(frozen=True, slots=True)
class GenerationHealth:
    """OpenAI互換LLMサーバーの状態。"""

    is_healthy: bool
    model_found: bool
    available_models: tuple[str, ...]
    detail: str
