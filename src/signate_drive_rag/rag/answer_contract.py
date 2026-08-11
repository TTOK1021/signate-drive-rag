"""質問から回答形式を計画し、機械判定できる違反を検出する。"""

import re
from dataclasses import dataclass
from typing import Literal

from signate_drive_rag.domain.extracted_document import JsonValue

AnswerShape = Literal["scalar", "list", "mapping", "sentence"]
ANSWER_CONTRACT_POLICY_ID = "query_derived_answer_contract_v1"

_COMPLETE_LIST_MARKERS = ("すべて", "全て", "全件", "一覧", "列挙")
_MAPPING_MARKERS = ("それぞれ", "各項目", "項目ごと", "対応関係", "内訳")
_EXPLANATION_MARKERS = (
    "理由",
    "方法",
    "なぜ",
    "どのように",
    "説明",
    "変更点",
    "比較",
    "手順",
)
_INTERMEDIATE_MARKERS = ("計算過程", "途中式", "根拠も", "理由も")
_OMISSION_PATTERN = re.compile(r"(?:など|等)(?:[。、]|$)|ほかにも")
_CITATION_PATTERN = re.compile(r"\s*\[S\d+\]", flags=re.IGNORECASE)
_EXPLICIT_UNIT_PATTERN = re.compile(
    r"単位(?:は|を|:|\uff1a)\s*(?P<unit>[^\s、。]+?)"
    r"(?=で(?:答|表示)|と(?:して)?|にして|[、。]|$)"
)
_DECIMAL_PLACES_PATTERN = re.compile(r"小数第\s*(?P<places>\d+)\s*位")
_NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.(?P<fraction>\d+))?")


@dataclass(frozen=True, slots=True)
class AnswerContract:
    """質問から導出した最終回答の形式要件。"""

    shape: AnswerShape
    requires_complete_list: bool
    include_explanation: bool
    include_intermediate_values: bool
    max_sentences: int
    requested_unit: str | None
    decimal_places: int | None

    def to_prompt(self) -> str:
        """生成モデルと検証器へ渡す日本語の回答契約を返す。"""
        shape_labels = {
            "scalar": "単一の値または名称",
            "list": "省略しない一覧",
            "mapping": "項目と値の対応",
            "sentence": "短い説明文",
        }
        lines = [
            f"形式: {shape_labels[self.shape]}",
            f"全件列挙: {'必須' if self.requires_complete_list else '不要'}",
            f"説明: {'必要' if self.include_explanation else '不要'}",
            f"中間計算値: {'含める' if self.include_intermediate_values else '含めない'}",
            f"最大文数: {self.max_sentences}",
        ]
        if self.requested_unit is not None:
            lines.append(f"明示単位: {self.requested_unit}")
        if self.decimal_places is not None:
            lines.append(f"小数桁: {self.decimal_places}")
        return "\n".join(lines)

    def to_metadata(self) -> dict[str, JsonValue]:
        """回答成果物へ保存できるJSON互換表現を返す。"""
        return {
            "shape": self.shape,
            "requires_complete_list": self.requires_complete_list,
            "include_explanation": self.include_explanation,
            "include_intermediate_values": self.include_intermediate_values,
            "max_sentences": self.max_sentences,
            "requested_unit": self.requested_unit,
            "decimal_places": self.decimal_places,
        }


@dataclass(frozen=True, slots=True)
class AnswerContractValidation:
    """回答契約に対する決定的な検証結果。"""

    is_valid: bool
    issues: tuple[str, ...]


class AnswerContractPlanner:
    """質問に明示された出力要件だけから回答契約を作る。"""

    def plan(self, query: str) -> AnswerContract:
        """質問固有の値を使わず、表現上の要求を構造化する。"""
        if query.strip() == "":
            raise ValueError("queryは空にできません。")
        requires_complete_list = any(marker in query for marker in _COMPLETE_LIST_MARKERS)
        include_explanation = any(marker in query for marker in _EXPLANATION_MARKERS)
        if include_explanation:
            shape: AnswerShape = "sentence"
        elif any(marker in query for marker in _MAPPING_MARKERS):
            shape = "mapping"
        elif requires_complete_list:
            shape = "list"
        else:
            shape = "scalar"

        unit_match = _EXPLICIT_UNIT_PATTERN.search(query)
        decimal_match = _DECIMAL_PLACES_PATTERN.search(query)
        return AnswerContract(
            shape=shape,
            requires_complete_list=requires_complete_list,
            include_explanation=include_explanation,
            include_intermediate_values=any(marker in query for marker in _INTERMEDIATE_MARKERS),
            max_sentences=3 if include_explanation else 1,
            requested_unit=None if unit_match is None else unit_match.group("unit"),
            decimal_places=(None if decimal_match is None else int(decimal_match.group("places"))),
        )


class AnswerContractValidator:
    """質問で明示された完全性・単位・桁数だけを保守的に検証する。"""

    def validate(
        self,
        answer: str,
        contract: AnswerContract,
    ) -> AnswerContractValidation:
        """意味推論を避け、文字列から確実に判断できる違反を返す。"""
        candidate = _CITATION_PATTERN.sub("", answer).strip()
        issues: list[str] = []
        if contract.requires_complete_list and _OMISSION_PATTERN.search(candidate):
            issues.append("全件列挙が必要ですが、省略表現が含まれています。")
        if contract.requested_unit is not None and contract.requested_unit not in candidate:
            issues.append(f"明示された単位「{contract.requested_unit}」がありません。")
        if contract.decimal_places is not None and not _has_requested_decimal_places(
            candidate,
            contract.decimal_places,
        ):
            issues.append(f"小数第{contract.decimal_places}位までの数値を確認できません。")
        return AnswerContractValidation(is_valid=not issues, issues=tuple(issues))


def _has_requested_decimal_places(answer: str, decimal_places: int) -> bool:
    numbers = tuple(_NUMBER_PATTERN.finditer(answer))
    if not numbers:
        return False
    return any(len(match.group("fraction") or "") == decimal_places for match in numbers)
