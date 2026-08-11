"""中信頼回答の検証プロンプトとJSON解析テスト。"""

import pytest

from signate_drive_rag.rag import AnswerVerificationParseError, RagAnswerVerifier


def test_answer_verifier_builds_separated_messages() -> None:
    """質問、候補回答、未信頼資料をsystem命令と分離する。"""
    verifier = RagAnswerVerifier()

    messages = verifier.messages(
        query="担当者は誰ですか",
        context_text="[S1] 担当者は田中です",
        candidate_answer="田中",
        answer_contract="形式: 単一の値または名称\n最大文数: 1",
    )

    assert [message.role for message in messages] == ["system", "user"]
    assert "<candidate>" in messages[1].content
    assert "<references>" in messages[1].content
    assert "回答契約:" in messages[1].content
    assert "最大文数: 1" in messages[1].content
    assert verifier.prompt_id == "answer_verifier_v3"
    assert len(verifier.prompt_sha256) == 64


def test_answer_verifier_parses_json_surrounded_by_code_fence() -> None:
    """モデルがコードフェンスを付けても内部の単一JSONを解析する。"""
    verifier = RagAnswerVerifier()

    parsed = verifier.parse(
        '```json\n{"verdict":"revise","answer":"田中","reason":"役割を確認"}\n```'
    )

    assert parsed.verdict == "revise"
    assert parsed.answer == "田中"


@pytest.mark.parametrize(
    "content",
    [
        "JSONではありません",
        '{"verdict":"unknown","answer":"値","reason":"不正"}',
        '{"verdict":"accept","answer":"","reason":"空"}',
    ],
)
def test_answer_verifier_rejects_invalid_output(content: str) -> None:
    """不正形式や未知の判定を推測で受け入れない。"""
    with pytest.raises(AnswerVerificationParseError):
        RagAnswerVerifier().parse(content)


def test_answer_verifier_reuses_candidate_for_empty_accept_answer() -> None:
    """acceptでanswerだけ空の場合は、検証済み候補をそのまま採用する。"""
    parsed = RagAnswerVerifier().parse(
        '{"verdict":"accept","answer":"","reason":"対象と属性が一致"}',
        candidate_answer="未連絡",
    )

    assert parsed.answer == "未連絡"
