"""Python ASTによる決定的条件解析のテスト。"""

from signate_drive_rag.retrieval.code_analysis import PythonCodeQueryEngine
from signate_drive_rag.retrieval.models import LexicalRecord
from signate_drive_rag.retrieval.source_catalog import SourceCatalog, SourceResolution


def make_python_record(*, path: str, chunk_id: str, source: str) -> LexicalRecord:
    """原本位置を持つPython検索recordを作る。"""
    return LexicalRecord(
        record_index=0,
        chunk_id=chunk_id,
        relative_path=path,
        parser_name="plain_text",
        unit_type="text",
        text=source,
        locator="line:1-2",
        metadata={"start_character": 0, "end_character": len(source)},
    )


def test_python_code_query_engine_solves_false_inequality_condition() -> None:
    """not-equal式がFalseになる単一値をASTから確定する。"""
    source = 'def build(mode: str):\n    return configure(use_cache=mode != "tree")\n'
    record = make_python_record(
        path="src/processor.py",
        chunk_id="processor",
        source=source,
    )
    catalog = SourceCatalog((record,))
    query = "processor.pyではuse_cacheがFalseになるmodeは何ですか"

    results = PythonCodeQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_answer"] == "tree"
    assert results[0].metadata["deterministic_operation"] == ("python_ast_boolean_condition")
    assert results[0].metadata["output_contract"] == {
        "requested_fields": ["mode"],
        "response_shape": "scalar",
        "requires_complete_list": False,
        "include_intermediate_values": False,
    }
    assert "条件式: mode != 'tree'" in results[0].text


def test_python_code_query_engine_skips_ambiguous_source_files() -> None:
    """複数原本で同じ条件が解けても先頭の値を推測で採用しない。"""
    first = make_python_record(
        path="src/first.py",
        chunk_id="first",
        source='enabled = mode != "alpha"\n',
    )
    second = make_python_record(
        path="src/second.py",
        chunk_id="second",
        source='enabled = mode != "beta"\n',
    )
    catalog = SourceCatalog((first, second))
    resolution = SourceResolution(
        primary_paths=("src/first.py", "src/second.py"),
        related_paths=(),
        relation_by_path={},
    )

    results = PythonCodeQueryEngine(catalog).search(
        "enabledがFalseになるmodeは何ですか",
        resolution=resolution,
    )

    assert results == ()


def test_python_code_query_engine_skips_non_unique_boolean_solution() -> None:
    """不等式がTrueとなる無数の値は決定的回答として扱わない。"""
    record = make_python_record(
        path="src/processor.py",
        chunk_id="processor",
        source='enabled = mode != "alpha"\n',
    )
    catalog = SourceCatalog((record,))

    results = PythonCodeQueryEngine(catalog).search(
        "processor.pyでenabledがTrueになるmodeは何ですか",
        resolution=catalog.resolve("processor.py"),
    )

    assert results == ()


def test_python_code_query_engine_requires_requested_identifier_to_match_expression() -> None:
    """質問対象と条件式の比較対象が異なる場合は値を取り違えない。"""
    record = make_python_record(
        path="src/processor.py",
        chunk_id="processor",
        source='enabled = mode != "alpha"\n',
    )
    catalog = SourceCatalog((record,))

    results = PythonCodeQueryEngine(catalog).search(
        "processor.pyでenabledがFalseになるcategoryは何ですか",
        resolution=catalog.resolve("processor.py"),
    )

    assert results == ()


def test_python_code_query_engine_tracks_identifier_through_normalization_assignment() -> None:
    """質問対象を正規化した別名が条件式で使われても代入依存から対応付ける。"""
    source = (
        "def build(model_type: str):\n"
        '    model_key = (model_type or "default").strip().lower()\n'
        '    return configure(sparse_output=model_key != "hist_gradient_boosting")\n'
    )
    record = make_python_record(
        path="src/modeling.py",
        chunk_id="modeling",
        source=source,
    )
    catalog = SourceCatalog((record,))
    query = "modeling.pyでsparse_outputがFalseになるmodel_typeは何ですか"

    results = PythonCodeQueryEngine(catalog).search(
        query,
        resolution=catalog.resolve(query),
    )

    assert len(results) == 1
    assert results[0].metadata["deterministic_answer"] == "hist_gradient_boosting"
    assert results[0].metadata["compared_identifier"] == "model_key"
    assert results[0].metadata["related_identifiers"] == ["model_key", "model_type"]


def test_python_code_query_engine_does_not_follow_downstream_identifier() -> None:
    """条件変数から派生した別用途の変数を質問対象として受け入れない。"""
    source = (
        "model_key = model_type.lower()\n"
        "display_key = model_key.upper()\n"
        'sparse_output = model_key != "tree"\n'
    )
    record = make_python_record(
        path="src/modeling.py",
        chunk_id="modeling",
        source=source,
    )
    catalog = SourceCatalog((record,))

    results = PythonCodeQueryEngine(catalog).search(
        "modeling.pyでsparse_outputがFalseになるdisplay_keyは何ですか",
        resolution=catalog.resolve("modeling.py"),
    )

    assert results == ()
