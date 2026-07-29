"""コンペ提出回答整形のテスト。"""

from signate_drive_rag.submission import CompetitionAnswerFormatter


class CharacterTokenCounter:
    """文字数をtoken数として扱うテスト用計数器。"""

    def count_tokens(self, text: str) -> int:
        """文字数を返す。"""
        return len(text)


def test_competition_answer_formatter_removes_internal_markup_and_newlines() -> None:
    """内部思考と引用IDを除き、評価CSVで1行になる回答を作る。"""
    formatter = CompetitionAnswerFormatter(max_tokens=1000)

    formatted = formatter.format(
        "<think>内部推論</think>\n契約金額は100万円です [S1]\n根拠も確認済みです [S2]"
    )

    assert formatted.text == "契約金額は100万円です 根拠も確認済みです"
    assert "\n" not in formatted.text
    assert not formatted.used_fallback


def test_competition_answer_formatter_limits_evaluation_tokens() -> None:
    """評価token数の保守的上限となるUTF-8 byte上限を超えない。"""
    formatter = CompetitionAnswerFormatter(max_tokens=10)

    formatted = formatter.format("日本語の長い回答です。" * 20)

    assert formatted.was_truncated
    assert formatted.token_count_upper_bound <= 10
    assert formatted.text != ""


def test_competition_answer_formatter_replaces_empty_answer() -> None:
    """提出validatorが拒否する空回答を非空の根拠不足回答へ変換する。"""
    formatted = CompetitionAnswerFormatter().format(" [S1]\n")

    assert formatted.used_fallback
    assert formatted.text == "わかりません。"


def test_competition_answer_formatter_normalizes_internal_abstention() -> None:
    """RAG内部の根拠不足回答を提出用の短い回答へ置き換える。"""
    formatted = CompetitionAnswerFormatter().format("提供された資料からは確認できません")

    assert formatted.used_fallback
    assert formatted.text == "わかりません。"


def test_competition_answer_formatter_uses_supplied_token_counter() -> None:
    """日本語のUTF-8 byte数ではなく、指定tokenizerのtoken数で制限する。"""
    formatter = CompetitionAnswerFormatter(
        max_tokens=5,
        token_counter=CharacterTokenCounter(),
    )

    formatted = formatter.format("日本語の回答")

    assert formatted.text == "日本語の回"
    assert formatted.token_count_upper_bound == 5
    assert formatted.was_truncated
