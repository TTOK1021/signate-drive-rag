"""正解と提出回答を決定的に比較する。"""

import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation

from signate_drive_rag.answer_evaluation.models import AnswerMatch, AnswerMatchStatus

_MISSING_PATTERNS = (
    "わかりません",
    "見つかりません",
    "確認できません",
    "回答できません",
)
_ENUMERATION_SEPARATOR_PATTERN = re.compile(r"、|[\r\n]+|(?<!\d),(?!\d)")
_NUMERIC_ANSWER_PATTERN = re.compile(
    r"^\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?:円|日|歳|年|年間|時間|ページ|章|件|人|%)?\s*[。.]?\s*$"
)
_NUMBER_PATTERN = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_TRAILING_SENTENCE_PATTERN = re.compile(r"[。.]+$")


def compare_answers(reference: str, prediction: str) -> AnswerMatch:
    """数値・列挙・文章の順で正解との一致状態を判定する。"""
    if is_missing_answer(prediction):
        return AnswerMatch(status="missing", reference_elements=(), matched_elements=())

    reference_number = _single_numeric_value(reference)
    prediction_number = _single_numeric_value(prediction)
    if reference_number is not None and prediction_number is not None:
        status: AnswerMatchStatus = "exact" if reference_number == prediction_number else "mismatch"
        return AnswerMatch(status=status, reference_elements=(), matched_elements=())

    reference_elements = split_enumeration(reference)
    if len(reference_elements) > 1:
        prediction_elements = split_enumeration(prediction)
        reference_counter = Counter(reference_elements)
        prediction_counter = Counter(prediction_elements)
        matched_counter = reference_counter & prediction_counter
        matched_elements = tuple(sorted(matched_counter.elements()))
        if prediction_counter == reference_counter:
            status = "exact"
        elif matched_elements:
            status = "partial"
        else:
            status = "mismatch"
        return AnswerMatch(
            status=status,
            reference_elements=tuple(sorted(reference_counter.elements())),
            matched_elements=matched_elements,
        )

    normalized_reference = normalize_answer(reference)
    normalized_prediction = normalize_answer(prediction)
    if normalized_reference == normalized_prediction:
        status = "exact"
    elif _is_meaningful_containment(normalized_reference, normalized_prediction):
        status = "partial"
    else:
        status = "mismatch"
    return AnswerMatch(status=status, reference_elements=(), matched_elements=())


def is_missing_answer(answer: str) -> bool:
    """公式評価でMissingとなる代表的な回答を検出する。"""
    normalized = normalize_answer(answer)
    return normalized == "" or any(
        normalize_answer(pattern) in normalized for pattern in _MISSING_PATTERNS
    )


def normalize_answer(answer: str) -> str:
    """表記差だけを除き、符号や区切りは保持して比較可能にする。"""
    normalized = unicodedata.normalize("NFKC", answer).casefold()
    without_whitespace = "".join(character for character in normalized if not character.isspace())
    return _TRAILING_SENTENCE_PATTERN.sub("", without_whitespace)


def split_enumeration(answer: str) -> tuple[str, ...]:
    """読点・非数値カンマ・改行で列挙要素を分割する。"""
    parts = _ENUMERATION_SEPARATOR_PATTERN.split(unicodedata.normalize("NFKC", answer))
    return tuple(
        normalized for part in parts if (normalized := normalize_answer(part).strip("・:;")) != ""
    )


def reference_coverage(reference: str, context_text: str) -> float:
    """正解表現が選択根拠にどの程度含まれるかを0から1で返す。"""
    reference_elements = split_enumeration(reference)
    normalized_context = normalize_answer(context_text)
    if len(reference_elements) > 1:
        matched = sum(element in normalized_context for element in reference_elements)
        return matched / len(reference_elements)

    reference_number = _single_numeric_value(reference)
    if reference_number is not None:
        context_numbers = {
            number
            for raw_number in _NUMBER_PATTERN.findall(unicodedata.normalize("NFKC", context_text))
            if (number := _decimal_value(raw_number)) is not None
        }
        return float(reference_number in context_numbers)

    normalized_reference = normalize_answer(reference)
    if normalized_reference == "":
        return 0.0
    return float(normalized_reference in normalized_context)


def question_tags(question: str, reference: str) -> tuple[str, ...]:
    """改善単位で集計できる汎用的な質問タグを返す。"""
    tags: set[str] = set()
    if len(split_enumeration(reference)) > 1:
        tags.add("enumeration")
    if _single_numeric_value(reference) is not None:
        tags.add("numeric")
    if any(
        marker in question
        for marker in (
            "マーカー",
            "ハイライト",
            "赤で",
            "黄色",
            "図",
            "画像",
            "グラフ",
            "ヒートマップ",
        )
    ) or any(extension in question.casefold() for extension in (".png", ".jpg", ".jpeg")):
        tags.add("visual")
    if any(
        marker in question
        for marker in (
            "計算",
            "合計",
            "総額",
            "平均",
            "差額",
            "改善幅",
            "最も高",
            "最も低",
            "何日",
            "何円",
            "いくら少な",
            "4分の",
        )
    ):
        tags.add("calculation")
    if any(marker in question for marker in ("全案件", "変更前と変更後")) or (
        "案件" in question and "すべて" in question
    ):
        tags.add("multi_source")
    if not tags.intersection({"visual", "calculation", "multi_source"}):
        tags.add("extractive")
    return tuple(sorted(tags))


def proxy_scores(status: str) -> tuple[float, float]:
    """公式評価を断定せず、厳格値と部分一致を許す楽観値を返す。"""
    if status == "exact":
        return 1.0, 1.0
    if status == "missing":
        return 0.0, 0.0
    if status == "partial":
        return -1.0, 0.5
    return -1.0, -1.0


def _single_numeric_value(answer: str) -> Decimal | None:
    match = _NUMERIC_ANSWER_PATTERN.fullmatch(unicodedata.normalize("NFKC", answer))
    if match is None:
        return None
    return _decimal_value(match.group(1))


def _decimal_value(value: str) -> Decimal | None:
    try:
        return Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None


def _is_meaningful_containment(reference: str, prediction: str) -> bool:
    if min(len(reference), len(prediction)) < 2:
        return False
    return reference in prediction or prediction in reference
