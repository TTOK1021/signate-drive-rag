"""質問に明示された原本の手掛かりをパスと照合する。"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import PurePosixPath

_FILENAME_PATTERN = re.compile(
    r"[A-Za-z0-9_ぁ-んァ-ンー一-龯々〆ヶ.\-]+"
    r"\.[A-Za-z0-9]{1,8}",
    flags=re.IGNORECASE,
)
_ASCII_FILENAME_PATTERN = re.compile(
    r"[A-Za-z0-9_][A-Za-z0-9_.\-]*\.[A-Za-z0-9]{1,8}",
    flags=re.IGNORECASE,
)
_PARENTHESIZED_EXTENSION_PATTERN = re.compile(
    r"[\uff08(]\s*([A-Za-z0-9]{1,8})\s*[\uff09)]",
    flags=re.IGNORECASE,
)
_SOURCE_LABEL_PATTERNS = (
    re.compile(r"^\s*([^、。\uff01\uff1f\n]{2,48}?)\s*案件(?:に|で)"),
    re.compile(r"^\s*([^、。\uff01\uff1f\n]{2,48}?)\s*の"),
)
_CJK_PATTERN = re.compile(r"[ぁ-んァ-ン一-龯々〆ヶ]")
_ORGANIZATION_LABEL_SUFFIXES = (
    "株式会社",
    "会社",
    "法人",
    "病院",
    "センター",
    "組織",
    "協会",
    "大学",
    "学校",
    "会",
)


@dataclass(frozen=True, slots=True)
class QuerySourceHints:
    """質問から機械的に抽出した原本特定用の手掛かり。"""

    source_label: str | None
    filenames: frozenset[str]
    extensions: frozenset[str]

    @property
    def requires_source_label_match(self) -> bool:
        """略称の誤判定を避け、十分に具体的な組織名だけを必須扱いする。"""
        if self.source_label is None:
            return False
        compact_label = compact_text(self.source_label)
        case_preserved_label = "".join(
            character
            for character in unicodedata.normalize("NFKC", self.source_label)
            if character.isalnum()
        )
        if (
            case_preserved_label.isascii()
            and case_preserved_label.isalnum()
            and case_preserved_label.isupper()
        ):
            return False
        if not _CJK_PATTERN.search(self.source_label):
            return len(compact_label) >= 8
        return len(compact_label) >= 6 or compact_label.endswith(_ORGANIZATION_LABEL_SUFFIXES)


@dataclass(frozen=True, slots=True)
class PathSourceMatch:
    """1つの原本パスと質問手掛かりの一致状態。"""

    source_label_matches: bool
    filename_matches: bool
    extension_matches: bool
    score: int


def extract_query_source_hints(query: str) -> QuerySourceHints:
    """質問先頭の組織表現と明示ファイル表現を抽出する。"""
    source_label = _extract_source_label(query)
    filenames = frozenset(
        {
            variant
            for match in _FILENAME_PATTERN.finditer(query)
            for variant in _filename_variants(match.group(0))
        }
        | {match.group(0) for match in _ASCII_FILENAME_PATTERN.finditer(query)}
    )
    extensions = {
        PurePosixPath(filename).suffix.casefold()
        for filename in filenames
        if PurePosixPath(filename).suffix
    }
    extensions.update(
        f".{match.group(1).casefold()}"
        for match in _PARENTHESIZED_EXTENSION_PATTERN.finditer(query)
    )
    return QuerySourceHints(
        source_label=source_label,
        filenames=filenames,
        extensions=frozenset(extensions),
    )


def match_source_path(
    hints: QuerySourceHints,
    relative_path: str,
) -> PathSourceMatch:
    """質問手掛かりとPOSIX形式の相対パスを比較する。"""
    normalized_path = relative_path.replace("\\", "/")
    path = PurePosixPath(normalized_path)
    compact_path = compact_text(normalized_path)
    compact_basename = compact_text(path.name)
    source_label_matches = (
        hints.source_label is not None and compact_text(hints.source_label) in compact_path
    )
    filename_matches = any(
        _filename_matches(compact_basename, compact_text(filename)) for filename in hints.filenames
    )
    extension_matches = path.suffix.casefold() in hints.extensions
    return PathSourceMatch(
        source_label_matches=source_label_matches,
        filename_matches=filename_matches,
        extension_matches=extension_matches,
        score=(
            int(source_label_matches) * 100
            + int(filename_matches) * 80
            + int(extension_matches) * 10
        ),
    )


def compact_text(value: str) -> str:
    """表記揺れと区切り記号を除いて比較可能な文字列へ変換する。"""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _extract_source_label(query: str) -> str | None:
    for pattern in _SOURCE_LABEL_PATTERNS:
        match = pattern.search(query)
        if match is None:
            continue
        label = match.group(1).strip()
        if 2 <= len(compact_text(label)) <= 48:
            return label
    return None


def _filename_variants(filename: str) -> tuple[str, ...]:
    if "の" not in filename:
        return (filename,)
    return (filename, filename.rsplit("の", maxsplit=1)[-1])


def _filename_matches(compact_basename: str, compact_hint: str) -> bool:
    if compact_basename == "" or compact_hint == "":
        return False
    if compact_basename == compact_hint:
        return True
    if compact_hint.endswith(compact_basename):
        prefix = compact_hint[: -len(compact_basename)]
        return prefix.isascii() and len(prefix) <= 8
    if compact_basename.endswith(compact_hint):
        prefix = compact_basename[: -len(compact_hint)]
        return prefix.isascii() and len(prefix) <= 8
    return False
