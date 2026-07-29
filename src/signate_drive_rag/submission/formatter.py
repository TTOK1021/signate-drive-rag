"""RAG回答をコンペ提出用の1行テキストへ変換する。"""

import re
from dataclasses import dataclass

from signate_drive_rag.citation import INSUFFICIENT_EVIDENCE_TEXT
from signate_drive_rag.rag.tokenizer import TokenCounter

FALLBACK_ANSWER = "わかりません。"
_CITATION_PATTERN = re.compile(r"\s*\[S\d+\]", flags=re.IGNORECASE)
_CLOSED_THINK_PATTERN = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_OPEN_THINK_PATTERN = re.compile(r"<think>.*\Z", flags=re.IGNORECASE | re.DOTALL)
_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class FormattedCompetitionAnswer:
    """コンペ制約へ整形した回答。"""

    text: str
    token_count_upper_bound: int
    was_truncated: bool
    used_fallback: bool


class CompetitionAnswerFormatter:
    """引用表記を除き、評価token上限を確実に超えない回答を作成する。"""

    def __init__(
        self,
        *,
        max_tokens: int = 1000,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokensは1以上である必要があります。")
        self._max_tokens = max_tokens
        self._token_counter = token_counter

    def format(self, answer: str) -> FormattedCompetitionAnswer:
        """回答を提出CSVで安全な1行テキストへ変換する。"""
        text = _submission_text(answer)
        used_fallback = text in {"", INSUFFICIENT_EVIDENCE_TEXT}
        if used_fallback:
            text = FALLBACK_ANSWER
        token_upper_bound = self._count_tokens(text)
        was_truncated = token_upper_bound > self._max_tokens
        if was_truncated:
            text = self._truncate(text).strip()
            if text == "":
                text = "."
                used_fallback = True
            token_upper_bound = self._count_tokens(text)
        return FormattedCompetitionAnswer(
            text=text,
            token_count_upper_bound=token_upper_bound,
            was_truncated=was_truncated,
            used_fallback=used_fallback,
        )

    def _count_tokens(self, text: str) -> int:
        if self._token_counter is not None:
            return self._token_counter.count_tokens(text)
        # tokenizer未指定時も未知の評価tokenizerに対して安全側となる既存挙動を維持する。
        return len(text.encode("utf-8"))

    def _truncate(self, text: str) -> str:
        if self._token_counter is None:
            return _truncate_to_utf8_bytes(text, self._max_tokens)
        lower = 0
        upper = len(text)
        while lower < upper:
            midpoint = (lower + upper + 1) // 2
            if self._token_counter.count_tokens(text[:midpoint]) <= self._max_tokens:
                lower = midpoint
            else:
                upper = midpoint - 1
        return text[:lower]


def _submission_text(answer: str) -> str:
    # 内部思考と根拠IDは監査成果物へ残し、採点対象の回答本文からだけ除外する。
    without_closed_thinking = _CLOSED_THINK_PATTERN.sub("", answer)
    without_open_thinking = _OPEN_THINK_PATTERN.sub("", without_closed_thinking)
    without_citations = _CITATION_PATTERN.sub("", without_open_thinking)
    return _WHITESPACE_PATTERN.sub(" ", without_citations).strip()


def _truncate_to_utf8_bytes(text: str, max_bytes: int) -> str:
    # BPE tokenは1byte以上を表すため、UTF-8 byte上限なら未知の評価tokenizerにも安全側となる。
    characters: list[str] = []
    byte_count = 0
    for character in text:
        character_bytes = len(character.encode("utf-8"))
        if byte_count + character_bytes > max_bytes:
            break
        characters.append(character)
        byte_count += character_bytes
    return "".join(characters)
