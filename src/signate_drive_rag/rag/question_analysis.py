"""質問を必要な処理能力へ決定的に分類する。"""

from typing import Literal, TypeAlias

QuestionType: TypeAlias = Literal[
    "structured_calculation",
    "structured_lookup",
    "structural_location",
    "visual_style",
    "code_analysis",
    "multi_document",
    "enumeration",
    "direct_extraction",
]

_CALCULATION_MARKERS = (
    "計算",
    "算出",
    "平均",
    "合計",
    "総額",
    "差額",
    "改善幅",
    "最も高",
    "最も低",
    "何日",
    "何円",
    "四捨五入",
)
_STRUCTURED_LOOKUP_MARKERS = (
    "に一致する",
    "に該当する",
    "フィルター",
    "タスクID",
    "レコードID",
    "行を",
    "列を",
)
_STRUCTURAL_LOCATION_MARKERS = (
    "章番号",
    "何章",
    "どの章",
    "ページ番号",
    "何ページ",
    "スライド番号",
)
_VISUAL_STYLE_MARKERS = (
    "文字色",
    "フォント色",
    "ハイライト",
    "マーカー",
    "塗りつぶし",
    "図",
    "画像",
    "グラフ",
    "ヒートマップ",
)
_CODE_MARKERS = (
    "コード",
    "関数",
    "変数",
    "実装",
    "True",
    "False",
    ".py",
)
_MULTI_DOCUMENT_MARKERS = (
    "全案件",
    "複数資料",
    "複数文書",
    "変更前と変更後",
    "比較して",
)
_ENUMERATION_MARKERS = ("すべて", "全て", "一覧", "列挙", "挙げて")


def classify_question(query: str) -> QuestionType:
    """質問表現から最も強く要求される処理能力を返す。"""
    if any(marker in query for marker in _VISUAL_STYLE_MARKERS):
        return "visual_style"
    if any(marker in query for marker in _CODE_MARKERS):
        return "code_analysis"
    if any(marker in query for marker in _STRUCTURAL_LOCATION_MARKERS):
        return "structural_location"
    if any(marker in query for marker in _MULTI_DOCUMENT_MARKERS):
        return "multi_document"
    if any(marker in query for marker in _CALCULATION_MARKERS):
        return "structured_calculation"
    if any(marker in query for marker in _STRUCTURED_LOOKUP_MARKERS):
        return "structured_lookup"
    if any(marker in query for marker in _ENUMERATION_MARKERS):
        return "enumeration"
    return "direct_extraction"
