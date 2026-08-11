"""コマンドラインからRAG処理を実行するための入口。"""

import json
import os
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from signate_drive_rag.answer_evaluation import (
    AnswerEvaluationInputError,
    AnswerEvaluationService,
    ChunkDiagnosticService,
    CorpusCoverageService,
    GeneralizationEvaluationService,
    calculate_evaluation_file_sha256,
    load_prediction_answers,
    load_reference_answers,
    load_submission_audits,
    save_answer_evaluation,
    save_corpus_coverage_result,
)
from signate_drive_rag.audit import (
    AuditInputError,
    AuditService,
    load_audit_documents,
    save_audit_result,
)
from signate_drive_rag.audit.service import ISSUE_TYPES
from signate_drive_rag.chunking import (
    ChunkingService,
    ChunkInputError,
    load_chunk_source_documents,
    save_chunking_result,
)
from signate_drive_rag.citation import CitationValidator
from signate_drive_rag.corpus_rebuild import (
    RebuildCorpusError,
    RebuildCorpusOptions,
    RebuildCorpusService,
)
from signate_drive_rag.dense_index import (
    DenseBuildProgress,
    DenseIndexBuilder,
    DenseIndexError,
    load_dense_index,
    save_dense_index,
)
from signate_drive_rag.dense_retrieval import DenseRetriever, DenseSearchTiming
from signate_drive_rag.docling_poc import (
    DoclingConfigurationError,
    DoclingConversionAdapter,
    DoclingPocInputError,
    DoclingPocOutputError,
    DoclingPocService,
    parse_formats,
    parse_profiles,
    save_docling_poc_run,
)
from signate_drive_rag.document_diagnostics.serializer import (
    DocumentDiagnosticOutputError,
    save_document_diagnostic_report,
)
from signate_drive_rag.document_diagnostics.service import (
    DocumentDiagnosticInputError,
    DocumentDiagnosticService,
    parse_diagnostic_formats,
)
from signate_drive_rag.domain import SourceFile
from signate_drive_rag.embedding import (
    DEFAULT_EMBEDDING_MODEL_NAME,
    DEFAULT_EMBEDDING_MODEL_REVISION,
    DEFAULT_EMBEDDING_PROFILE,
    EmbeddingModelOptions,
    SentenceTransformerDenseEmbeddingModel,
    resolve_embedding_device_and_dtype,
)
from signate_drive_rag.embedding.model_store import (
    EmbeddingModelPrepareError,
)
from signate_drive_rag.embedding.model_store import (
    prepare_embedding_model as prepare_embedding_model_artifacts,
)
from signate_drive_rag.extraction import ExtractionService, save_extraction_result
from signate_drive_rag.generation import (
    DEFAULT_LLM_MODEL_NAME,
    DEFAULT_SERVED_MODEL_NAME,
    ChatMessage,
    GenerationClientError,
    GenerationConfig,
    LlmModelPrepareError,
    OpenAiCompatibleGenerationClient,
    prepare_llm_model,
)
from signate_drive_rag.ingestion import discover_files, discover_files_with_ignored
from signate_drive_rag.ingestion.parser_registry import create_default_parser_registry
from signate_drive_rag.ocr.device import resolve_ocr_gpu_flag
from signate_drive_rag.ocr.models import OcrOptions
from signate_drive_rag.ocr.prepare import OcrModelPrepareError, prepare_easyocr_models
from signate_drive_rag.rag import (
    LocalLlmTokenCounter,
    RagAnswerService,
    RagContextBuilder,
    RagContextConfig,
    RagEvaluationService,
    RagPromptBuilder,
    TokenCounter,
    save_rag_answer,
    save_rag_evaluation,
)
from signate_drive_rag.rag.answer_verifier import (
    ANSWER_VERIFIER_PROMPT_ID,
    RagAnswerVerifier,
)
from signate_drive_rag.rag.evidence_completeness import EVIDENCE_COMPLETENESS_POLICY_ID
from signate_drive_rag.rag.evidence_confidence import EVIDENCE_CONFIDENCE_POLICY_ID
from signate_drive_rag.rag.prompt_builder import (
    COMPETITION_PROMPT_ID,
    COMPETITION_PROMPT_PATH,
)
from signate_drive_rag.reranking import (
    DEFAULT_RERANK_CANDIDATE_MULTIPLIER,
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MODEL_NAME,
    DEFAULT_RERANKER_MODEL_REVISION,
    CrossEncoderReranker,
    RerankerModelOptions,
    RerankerModelPrepareError,
    RerankingError,
    RerankingRetriever,
    SentenceTransformerCrossEncoderModel,
    prepare_reranker_model,
)
from signate_drive_rag.retrieval import (
    SEARCH_CHANNELS,
    Bm25Retriever,
    DocumentRelationGraph,
    EvidenceGraph,
    EvidenceGraphError,
    HybridRetriever,
    RelationGraphError,
    RetrievalIndexError,
    RetrievalInputError,
    Retriever,
    SearchInputError,
    build_bm25_index,
    build_document_relation_graph,
    build_evidence_graph,
    calculate_file_sha256,
    load_bm25_index,
    load_document_relation_graph,
    load_evidence_graph,
    load_retrieval_chunks,
    save_bm25_index,
    save_document_relation_graph,
    save_evidence_graph,
    save_search_results,
)
from signate_drive_rag.retrieval.models import SearchResult
from signate_drive_rag.retrieval_comparison import (
    RetrieverComparisonInputError,
    compare_retriever_evaluations,
    save_retriever_comparison,
)
from signate_drive_rag.search_evaluation import (
    SearchEvaluationInputError,
    SearchEvaluationService,
    calculate_query_file_sha256,
    load_search_evaluation_queries,
    save_search_evaluation_result,
)
from signate_drive_rag.submission import (
    CompetitionAnswerFormatter,
    SubmissionInputError,
    SubmissionItem,
    SubmissionOutputError,
    SubmissionService,
    calculate_questions_sha256,
    load_competition_questions,
    save_submission_result,
)

DEFAULT_DISPLAY_SUFFIXES = (".pdf", ".xlsx", ".docx", ".pptx", ".py", ".ipynb")
OTHER_EXTENSION_LABEL = "その他"
NO_EXTENSION_LABEL = "拡張子なし"
_DENSE_PROGRESS_LABELS = {
    "building_inputs": "埋め込み入力・token数を準備",
    "encoding": "埋め込みベクトルを生成",
    "validating_vectors": "埋め込みベクトルを検証",
    "building_faiss_index": "FAISSインデックスを構築",
    "building_payloads": "検索payloadを構築",
    "validating_index": "FAISSインデックスを検証",
}


class _DenseBuildProgressReporter:
    """長時間処理を追跡でき、かつ大量の行を出さない粒度で進捗を表示する。"""

    def __init__(self) -> None:
        self._last_buckets: dict[str, int] = {}

    def __call__(self, progress: DenseBuildProgress) -> None:
        total_items = progress.total_items
        if total_items == 0:
            percentage = 100.0
            bucket = 20
        else:
            percentage = progress.processed_items / total_items * 100
            bucket = min(20, int(percentage // 5))
        if self._last_buckets.get(progress.stage) == bucket:
            return
        self._last_buckets[progress.stage] = bucket
        label = _DENSE_PROGRESS_LABELS.get(progress.stage, progress.stage)
        batch_label = ""
        if progress.batch_size is not None:
            batch_label = f" batch_size={progress.batch_size}"
        typer.echo(
            f"{label}: {progress.processed_items:,}/{total_items:,} "
            f"({percentage:.1f}%){batch_label}"
        )


app = typer.Typer(help="共有ドライブ向けRAGシステムの実行コマンド。")


@app.callback()
def main() -> None:
    """共有ドライブ向けRAGシステムのコマンドグループ。"""


def resolve_source_root(root: Path | None) -> Path:
    """引数または環境変数から探索ルートを決定する。"""
    if root is not None:
        return root

    # .envを任意入力として扱い、実行環境ごとの差をコードへ埋め込まない。
    load_dotenv(dotenv_path=Path(".env"))
    source_root = os.getenv("SOURCE_ROOT")
    if source_root is None or source_root == "":
        raise ValueError("--root または SOURCE_ROOT を指定してください。")

    return Path(source_root)


def summarize_extension_counts(source_files: Sequence[SourceFile]) -> list[tuple[str, int]]:
    """表示対象の拡張子別件数とその他件数を集計する。"""
    extension_counts = Counter(source_file.suffix for source_file in source_files)
    known_total = sum(extension_counts[suffix] for suffix in DEFAULT_DISPLAY_SUFFIXES)
    summary = [(suffix, extension_counts[suffix]) for suffix in DEFAULT_DISPLAY_SUFFIXES]
    summary.append((OTHER_EXTENSION_LABEL, len(source_files) - known_total))
    return summary


def summarize_other_extension_counts(source_files: Sequence[SourceFile]) -> list[tuple[str, int]]:
    """主要表示対象に含めない拡張子の内訳を集計する。"""
    extension_counts = Counter(
        source_file.suffix if source_file.suffix != "" else NO_EXTENSION_LABEL
        for source_file in source_files
        if source_file.suffix not in DEFAULT_DISPLAY_SUFFIXES
    )
    return sorted(extension_counts.items(), key=lambda item: (-item[1], item[0]))


def write_manifest_jsonl(source_files: Sequence[SourceFile], manifest_path: Path) -> None:
    """検出したファイル情報をJSON Lines形式で保存する。"""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as manifest_file:
        for source_file in source_files:
            manifest_file.write(
                json.dumps(_source_file_to_manifest_record(source_file), ensure_ascii=False) + "\n"
            )


def _source_file_to_manifest_record(source_file: SourceFile) -> dict[str, object]:
    """SourceFileを再利用しやすいJSON互換の辞書へ変換する。"""
    return {
        "path": str(source_file.path),
        "relative_path": source_file.relative_path.as_posix(),
        "name": source_file.name,
        "suffix": source_file.suffix,
        "mime_type": source_file.mime_type,
        "size_bytes": source_file.size_bytes,
        "modified_at": source_file.modified_at.isoformat(),
    }


@app.command()
def rebuild_corpus(
    source: Annotated[
        Path,
        typer.Option("--source", help="共有ドライブのルートディレクトリ。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="再構築成果物の出力先。"),
    ],
    enable_ocr: Annotated[
        bool,
        typer.Option("--enable-ocr", help="PNGとOCR候補PDFページへローカルOCRを適用する。"),
    ] = False,
    ocr_model_dir: Annotated[
        Path,
        typer.Option("--ocr-model-dir", help="EasyOCRモデルを保存したディレクトリ。"),
    ] = Path("artifacts") / "models" / "easyocr",
    ocr_device: Annotated[
        str,
        typer.Option("--ocr-device", help="OCR実行デバイス。cpu/gpu/autoを受け付ける。"),
    ] = "auto",
    ocr_languages: Annotated[
        str,
        typer.Option("--ocr-languages", help="OCR言語をカンマ区切りで指定する。"),
    ] = "ja,en",
    max_chars: Annotated[
        int,
        typer.Option("--max-chars", help="1チャンクの最大文字数。"),
    ] = 4_000,
    overlap_chars: Annotated[
        int,
        typer.Option("--overlap-chars", help="分割チャンク間の重複文字数。"),
    ] = 200,
    table_max_rows: Annotated[
        int,
        typer.Option("--table-max-rows", help="表チャンクに含める最大データ行数。"),
    ] = 25,
    queries: Annotated[
        Path | None,
        typer.Option("--queries", help="検索評価用JSONLへのパス。"),
    ] = None,
    baseline_dir: Annotated[
        Path | None,
        typer.Option("--baseline-dir", help="比較対象の旧検索評価ディレクトリ。"),
    ] = None,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="質問ごとに取得する検索結果数。"),
    ] = 10,
    candidate_multiplier: Annotated[
        int,
        typer.Option("--candidate-multiplier", help="各チャネルで取得する候補倍率。"),
    ] = 5,
    rrf_k: Annotated[
        int,
        typer.Option("--rrf-k", help="RRFの順位緩和パラメータ。"),
    ] = 60,
    report_results_per_query: Annotated[
        int,
        typer.Option("--report-results-per-query", help="report.mdに表示する質問ごとの結果数。"),
    ] = 5,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存出力を置き換える。"),
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="正常完了済み工程を条件付きで再利用する。"),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="品質ゲート違反時に失敗させる。"),
    ] = False,
) -> None:
    """全対応形式のコーパスを同じ条件で再構築する。"""
    try:
        result = RebuildCorpusService().rebuild(
            RebuildCorpusOptions(
                source=source,
                output_dir=output_dir,
                enable_ocr=enable_ocr,
                ocr_model_dir=ocr_model_dir,
                ocr_device=ocr_device,
                ocr_languages=parse_ocr_languages(ocr_languages),
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                table_max_rows=table_max_rows,
                queries=queries,
                baseline_dir=baseline_dir,
                top_k=top_k,
                candidate_multiplier=candidate_multiplier,
                rrf_k=rrf_k,
                report_results_per_query=report_results_per_query,
                overwrite=overwrite,
                resume=resume,
                strict=strict,
            )
        )
    except (
        RebuildCorpusError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo("全文書コーパス再構築を完了しました")
    typer.echo(f"出力先: {result.output_dir}")
    typer.echo("")
    typer.echo("ステージ:")
    for stage in result.stages:
        typer.echo(f"  {stage.name}: {stage.status}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  manifest.json")
    typer.echo("  stage_status.json")
    typer.echo("  source_snapshot.jsonl")
    typer.echo("  report.md")


@app.command()
def scan(
    root: Annotated[
        Path | None,
        typer.Option("--root", "-r", help="探索ルート。未指定時はSOURCE_ROOTを使用します。"),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="検出結果をJSON Lines形式で保存するパス。"),
    ] = None,
) -> None:
    """指定したルート配下の原本ファイルを探索する。"""
    try:
        source_root = resolve_source_root(root)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    discovery_result = discover_files_with_ignored(source_root)
    source_files = list(discovery_result.source_files)
    resolved_root = source_root.resolve()

    typer.echo(f"探索ルート: {resolved_root}")
    typer.echo(f"検出ファイル数: {len(source_files)}")
    typer.echo("")
    typer.echo("拡張子別:")
    for extension, count in summarize_extension_counts(source_files):
        typer.echo(f"{extension:<7} {count}")

    other_extension_counts = summarize_other_extension_counts(source_files)
    if other_extension_counts:
        typer.echo("")
        typer.echo("その他内訳:")
        for extension, count in other_extension_counts:
            typer.echo(f"{extension:<7} {count}")

    if discovery_result.ignored_files:
        typer.echo("")
        typer.echo(f"除外ファイル数: {len(discovery_result.ignored_files)}")
        for reason, count in discovery_result.ignored_by_reason.items():
            typer.echo(f"{reason}: {count}")

    if manifest is not None:
        write_manifest_jsonl(source_files, manifest)
        typer.echo("")
        typer.echo(f"manifest: {manifest}")


@app.command()
def extract(
    root: Annotated[
        Path,
        typer.Option("--root", "-r", help="抽出対象の探索ルート。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="抽出結果の保存先。"),
    ] = Path("artifacts") / "extracted",
    enable_ocr: Annotated[
        bool,
        typer.Option("--enable-ocr", help="PNGとOCR候補PDFページへローカルOCRを適用する。"),
    ] = False,
    ocr_model_dir: Annotated[
        Path,
        typer.Option("--ocr-model-dir", help="EasyOCRモデルを保存したディレクトリ。"),
    ] = Path("artifacts") / "models" / "easyocr",
    ocr_device: Annotated[
        str,
        typer.Option("--ocr-device", help="OCR実行デバイス。cpu/gpu/autoを受け付ける。"),
    ] = "auto",
    ocr_languages: Annotated[
        str,
        typer.Option("--ocr-languages", help="OCR言語をカンマ区切りで指定する。"),
    ] = "ja,en",
) -> None:
    """指定したルート配下の原本ファイルを一括抽出する。"""
    try:
        ocr_options = (
            OcrOptions(
                languages=parse_ocr_languages(ocr_languages),
                gpu=parse_ocr_device(ocr_device),
                model_dir=ocr_model_dir,
            )
            if enable_ocr
            else None
        )
        source_files = discover_files(root)
        parser_registry = (
            create_default_parser_registry(ocr_options=ocr_options)
            if ocr_options is not None
            else create_default_parser_registry()
        )
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    extraction_result = ExtractionService(parser_registry).extract(source_files)
    save_extraction_result(extraction_result, output_dir)

    summary = extraction_result.summary
    typer.echo(f"探索ルート: {root.resolve()}")
    typer.echo(f"探索ファイル数: {summary.discovered_files}")
    typer.echo(f"対応ファイル数: {summary.supported_files}")
    typer.echo(f"抽出成功: {summary.succeeded_files}")
    typer.echo(f"抽出失敗: {summary.failed_files}")
    typer.echo(f"未対応: {summary.unsupported_files}")
    typer.echo(f"抽出単位数: {summary.total_units}")
    typer.echo(f"抽出文字数: {summary.total_characters:,}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  documents.jsonl")
    typer.echo("  failures.jsonl")
    typer.echo("  unsupported.jsonl")
    typer.echo("  summary.json")


def parse_ocr_languages(languages: str) -> tuple[str, ...]:
    """CLIのカンマ区切り言語指定を決定的なtupleへ変換する。"""
    parsed = tuple(language.strip() for language in languages.split(",") if language.strip())
    if not parsed:
        raise ValueError("ocr-languagesには1つ以上の言語を指定してください。")
    return parsed


def parse_ocr_device(device: str) -> bool:
    """EasyOCRのgpuフラグへ変換し、autoではCUDA対応Torchを優先する。"""
    return resolve_ocr_gpu_flag(device)


@app.command("prepare-ocr-models")
def prepare_ocr_models(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="EasyOCRモデルの保存先ディレクトリ。"),
    ] = Path("artifacts") / "models" / "easyocr",
    languages: Annotated[
        str,
        typer.Option("--languages", help="準備するOCR言語をカンマ区切りで指定する。"),
    ] = "ja,en",
    device: Annotated[
        str,
        typer.Option("--device", help="モデル準備時のデバイス。cpu/gpu/autoを指定する。"),
    ] = "auto",
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存manifestを上書きする。"),
    ] = False,
) -> None:
    """EasyOCRモデルを明示的に準備し、manifestを保存する。"""
    try:
        parsed_languages = parse_ocr_languages(languages)
        gpu = parse_ocr_device(device)
        manifest = prepare_easyocr_models(
            model_dir=model_dir,
            languages=parsed_languages,
            gpu=gpu,
            overwrite=overwrite,
        )
    except (OcrModelPrepareError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo("OCRモデル準備を完了しました")
    typer.echo(f"モデルディレクトリ: {model_dir}")
    typer.echo(f"言語: {', '.join(parsed_languages)}")
    typer.echo(f"モデルファイル数: {len(manifest['model_files'])}")
    typer.echo("出力:")
    typer.echo("  manifest.json")


@app.command("prepare-embedding-model")
def prepare_embedding_model(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="埋め込みモデルの保存先ディレクトリ。"),
    ] = Path("artifacts") / "models" / "embeddings" / "bge-m3",
    model_name: Annotated[
        str,
        typer.Option("--model-name", help="Hugging Face上の埋め込みモデル名。"),
    ] = DEFAULT_EMBEDDING_MODEL_NAME,
    revision: Annotated[
        str,
        typer.Option("--revision", help="取得するモデルrevision。"),
    ] = DEFAULT_EMBEDDING_MODEL_REVISION,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存モデル成果物を置き換える。"),
    ] = False,
) -> None:
    """BGE-M3をローカル利用できる形で準備する。"""
    try:
        manifest = prepare_embedding_model_artifacts(
            model_name=model_name,
            revision=revision,
            output_dir=model_dir,
            overwrite=overwrite,
        )
    except EmbeddingModelPrepareError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo("埋め込みモデル準備を完了しました")
    typer.echo(f"モデルディレクトリ: {model_dir}")
    typer.echo(f"モデル名: {manifest['model_name']}")
    typer.echo(f"revision: {manifest['resolved_revision']}")
    typer.echo("出力:")
    typer.echo("  manifest.json")
    typer.echo("  files.jsonl")
    typer.echo("  model/")


@app.command("prepare-llm-model")
def prepare_llm_model_command(
    model_name: Annotated[
        str,
        typer.Option("--model-name", help="Hugging FaceのLLMモデル名。"),
    ] = DEFAULT_LLM_MODEL_NAME,
    revision: Annotated[
        str,
        typer.Option("--revision", help="取得時だけ使用するrevision。"),
    ] = "main",
    served_model_name: Annotated[
        str,
        typer.Option("--served-model-name", help="vLLM APIで公開するモデル名。"),
    ] = DEFAULT_SERVED_MODEL_NAME,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="LLMモデル成果物の保存先。"),
    ] = Path("artifacts") / "models" / "llm" / "qwen3-8b-awq",
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存成果物を正常完了時に置き換える。"),
    ] = False,
) -> None:
    """OSS LLMモデルをHugging Faceから明示的に準備する。"""
    try:
        manifest = prepare_llm_model(
            model_name=model_name,
            revision=revision,
            served_model_name=served_model_name,
            output_dir=output_dir,
            overwrite=overwrite,
        )
    except (LlmModelPrepareError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    typer.echo("LLMモデル準備を完了しました。")
    typer.echo(f"モデル: {manifest['model_name']}")
    typer.echo(f"解決revision: {manifest['resolved_revision']}")
    typer.echo(f"ファイル数: {manifest['file_count']}")
    typer.echo(f"合計サイズ: {int(manifest['total_size_bytes']):,} bytes")
    typer.echo(f"出力先: {output_dir.resolve()}")


@app.command("prepare-reranker-model")
def prepare_reranker_model_command(
    model_name: Annotated[
        str,
        typer.Option("--model-name", help="Hugging FaceのCross-Encoderモデル名。"),
    ] = DEFAULT_RERANKER_MODEL_NAME,
    revision: Annotated[
        str,
        typer.Option("--revision", help="取得時にcommitへ解決するrevision。"),
    ] = DEFAULT_RERANKER_MODEL_REVISION,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="再ランキングモデル成果物の保存先。"),
    ] = Path("artifacts") / "models" / "rerankers" / "bge-reranker-v2-m3",
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存成果物を正常完了時に置き換える。"),
    ] = False,
) -> None:
    """多言語Cross-Encoderをローカル利用向けに準備する。"""
    try:
        manifest = prepare_reranker_model(
            model_name=model_name,
            revision=revision,
            output_dir=output_dir,
            overwrite=overwrite,
        )
    except RerankerModelPrepareError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    typer.echo("再ランキングモデル準備を完了しました")
    typer.echo(f"モデル: {manifest['model_name']}")
    typer.echo(f"解決revision: {manifest['resolved_revision']}")
    typer.echo(f"ファイル数: {manifest['file_count']}")
    typer.echo(f"合計サイズ: {int(manifest['total_size_bytes']):,} bytes")
    typer.echo(f"出力先: {output_dir.resolve()}")


@app.command("llm-health")
def llm_health(
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="vLLM OpenAI互換APIのbase URL。"),
    ] = "http://127.0.0.1:8000/v1",
    model: Annotated[
        str,
        typer.Option("--model", help="確認するserved model名。"),
    ] = DEFAULT_SERVED_MODEL_NAME,
    timeout_seconds: Annotated[
        float,
        typer.Option("--timeout-seconds", help="HTTP timeout秒。"),
    ] = 120.0,
    allow_remote_llm: Annotated[
        bool,
        typer.Option("--allow-remote-llm", help="localhost以外のLLM endpointを許可する。"),
    ] = False,
    generate_smoke_test: Annotated[
        bool,
        typer.Option("--generate-smoke-test", help="小さな生成要求まで確認する。"),
    ] = False,
) -> None:
    """ローカルLLMサーバーと公開モデルを確認する。"""
    try:
        client = OpenAiCompatibleGenerationClient(
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
            allow_remote_endpoint=allow_remote_llm,
        )
        health = client.health_check()
        if not health.is_healthy:
            raise GenerationClientError(health.detail)
        typer.echo(f"LLMサーバー: 正常 ({base_url})")
        typer.echo(f"モデル: {model}")
        if generate_smoke_test:
            result = client.generate(
                (
                    ChatMessage(
                        role="system",
                        content="内部思考を出さず、短く日本語で回答してください。",
                    ),
                    ChatMessage(
                        role="user",
                        content="「動作確認済み」とだけ回答してください。",
                    ),
                ),
                generation_config=GenerationConfig(max_tokens=32),
            )
            if "<think>" in result.content.lower():
                raise GenerationClientError("生成結果に<think>が含まれています。")
            typer.echo(f"生成スモークテスト: 正常 ({result.elapsed_seconds:.3f}s)")
    except (GenerationClientError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error


@app.command("build-dense-index")
def build_dense_index(
    chunks: Annotated[
        Path,
        typer.Option("--chunks", help="入力chunks.jsonlへのパス。"),
    ],
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="prepare-embedding-modelで保存したモデルディレクトリ。"),
    ] = Path("artifacts") / "models" / "embeddings" / "bge-m3",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Dense indexの保存先ディレクトリ。"),
    ] = Path("artifacts") / "indexes" / "dense",
    embedding_profile: Annotated[
        str,
        typer.Option("--embedding-profile", help="embedding入力の組み立てprofile。"),
    ] = DEFAULT_EMBEDDING_PROFILE,
    device: Annotated[
        str,
        typer.Option("--device", help="埋め込み実行デバイス。cpu/gpu/autoを指定する。"),
    ] = "auto",
    model_dtype: Annotated[
        str,
        typer.Option("--model-dtype", help="モデルdtype。auto/float32/float16/bfloat16。"),
    ] = "auto",
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="文書embeddingの初期batch size。"),
    ] = 8,
    allow_truncation: Annotated[
        bool,
        typer.Option("--allow-truncation", help="長すぎる入力のモデル側truncateを許可する。"),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存Dense indexを置き換える。"),
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="既存の完了済みDense indexを再利用する。"),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option("--strict/--no-strict", help="vector normなどの検証エラーを失敗扱いにする。"),
    ] = True,
) -> None:
    """chunks.jsonlからFAISS IndexFlatIPのDense indexを構築する。"""
    try:
        if overwrite and resume:
            raise ValueError("--overwriteと--resumeは同時に指定できません。")
        if resume and output_dir.exists():
            loaded_index = load_dense_index(output_dir)
            typer.echo("既存のDense indexを再利用しました")
            typer.echo(f"出力ディレクトリ: {output_dir}")
            typer.echo(f"登録vector数: {loaded_index.index.ntotal:,}")
            return

        typer.echo(f"チャンクを読み込んでいます: {chunks.resolve()}")
        retrieval_chunks = load_retrieval_chunks(chunks)
        typer.echo(f"チャンクを読み込みました: {len(retrieval_chunks):,}件")
        typer.echo("入力ファイルのハッシュを計算しています。")
        source_sha256 = calculate_file_sha256(chunks)
        model_manifest = _load_embedding_model_manifest(model_dir)
        resolved_device = resolve_embedding_device_and_dtype(device=device, model_dtype=model_dtype)
        typer.echo(
            "埋め込みモデルを読み込んでいます: "
            f"device={resolved_device.resolved_device} "
            f"dtype={resolved_device.model_dtype}"
        )
        embedding_model = SentenceTransformerDenseEmbeddingModel(
            EmbeddingModelOptions(
                model_dir=model_dir,
                requested_device=device,
                requested_dtype=model_dtype,
                local_files_only=True,
            )
        )
        typer.echo("埋め込みモデルを読み込みました。")
        dense_index = DenseIndexBuilder(embedding_model).build(
            retrieval_chunks,
            source_sha256=source_sha256,
            model_manifest=model_manifest,
            embedding_profile=embedding_profile,
            batch_size=batch_size,
            allow_truncation=allow_truncation,
            strict=strict,
            resolved_device=resolved_device,
            progress_callback=_DenseBuildProgressReporter(),
        )
        typer.echo(f"インデックス成果物を保存しています: {output_dir.resolve()}")
        save_dense_index(dense_index, output_dir, overwrite=overwrite)
        typer.echo("インデックス成果物を保存しました。")
    except (
        DenseIndexError,
        EmbeddingModelPrepareError,
        RetrievalInputError,
        ValueError,
        FileNotFoundError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo("Dense index構築を完了しました")
    typer.echo(f"入力: {chunks.resolve()}")
    typer.echo(f"チャンク数: {dense_index.summary.chunk_count:,}")
    typer.echo(f"登録vector数: {dense_index.summary.indexed_vectors:,}")
    typer.echo(
        f"索引対象外: {dense_index.summary.chunk_count - dense_index.summary.indexed_vectors:,}"
    )
    typer.echo(f"デバイス: {dense_index.summary.resolved_device}")
    typer.echo(f"dtype: {dense_index.summary.resolved_dtype}")
    typer.echo(f"OOM再試行: {dense_index.summary.oom_retry_count}")
    typer.echo("出力:")
    typer.echo("  manifest.json")
    typer.echo("  index.faiss")
    typer.echo("  payloads.jsonl")
    typer.echo("  summary.json")
    typer.echo("  validation.json")
    typer.echo("  report.md")


@app.command()
def audit(
    documents: Annotated[
        Path,
        typer.Option("--documents", help="抽出済みdocuments.jsonlへのパス。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="監査結果の保存先。"),
    ] = Path("artifacts") / "audit",
    samples_per_parser: Annotated[
        int,
        typer.Option("--samples-per-parser", help="パーサーごとのサンプル文書数。"),
    ] = 3,
    preview_chars: Annotated[
        int,
        typer.Option("--preview-chars", help="サンプル本文プレビューの最大文字数。"),
    ] = 300,
    large_unit_chars: Annotated[
        int,
        typer.Option("--large-unit-chars", help="巨大unitと判定する文字数。"),
    ] = 20_000,
) -> None:
    """抽出済みdocuments.jsonlの品質を監査する。"""
    try:
        audit_documents = load_audit_documents(documents)
        audit_result = AuditService(
            large_unit_chars=large_unit_chars,
            samples_per_parser=samples_per_parser,
            preview_chars=preview_chars,
        ).audit(audit_documents)
    except (AuditInputError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    save_audit_result(audit_result, output_dir)
    summary = audit_result.summary

    typer.echo(f"監査対象: {documents.resolve()}")
    typer.echo(f"文書数: {summary.documents}")
    typer.echo(f"抽出単位数: {summary.total_units:,}")
    typer.echo(f"抽出文字数: {summary.total_characters:,}")
    typer.echo("")
    typer.echo("検出事項:")
    typer.echo(f"  error: {summary.issues_by_severity['error']}")
    typer.echo(f"  warning: {summary.issues_by_severity['warning']}")
    typer.echo(f"  info: {summary.issues_by_severity['info']}")
    typer.echo(f"  合計: {summary.total_issues}")
    typer.echo("")
    typer.echo("主な内訳:")
    for issue_type in ISSUE_TYPES:
        typer.echo(f"  {issue_type}: {summary.issues_by_type[issue_type]}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  summary.json")
    typer.echo("  issues.jsonl")
    typer.echo("  samples.jsonl")
    typer.echo("  report.md")


@app.command()
def chunk(
    documents: Annotated[
        Path,
        typer.Option("--documents", help="抽出済みdocuments.jsonlへのパス。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="検索用チャンクの保存先。"),
    ] = Path("artifacts") / "chunks",
    max_chars: Annotated[
        int,
        typer.Option("--max-chars", help="1チャンクの最大文字数。"),
    ] = 4_000,
    overlap_chars: Annotated[
        int,
        typer.Option("--overlap-chars", help="分割チャンク間の重複文字数。"),
    ] = 200,
    table_max_rows: Annotated[
        int,
        typer.Option("--table-max-rows", help="表チャンクに含める最大データ行数。"),
    ] = 25,
) -> None:
    """抽出済みdocuments.jsonlから検索用チャンクを生成する。"""
    try:
        source_documents = load_chunk_source_documents(documents)
        chunking_result = ChunkingService(
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            table_max_rows=table_max_rows,
        ).chunk(source_documents)
    except (ChunkInputError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    save_chunking_result(chunking_result, output_dir)
    summary = chunking_result.summary
    typer.echo(f"入力: {documents.resolve()}")
    typer.echo(f"元文書数: {summary.source_documents}")
    typer.echo(f"元unit数: {summary.source_units:,}")
    typer.echo(f"元文字数: {summary.source_characters:,}")
    typer.echo("")
    typer.echo(f"生成チャンク数: {summary.generated_chunks:,}")
    typer.echo(f"チャンク文字数: {summary.chunk_characters:,}")
    typer.echo(f"最大チャンク文字数: {summary.maximum_chunk_characters:,}")
    typer.echo(f"文字数削減率: {summary.character_reduction_rate:.2%}")
    typer.echo("")
    typer.echo("issue:")
    typer.echo(f"  error: {summary.issues_by_severity['error']}")
    typer.echo(f"  warning: {summary.issues_by_severity['warning']}")
    typer.echo(f"  info: {summary.issues_by_severity['info']}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  chunks.jsonl")
    typer.echo("  summary.json")
    typer.echo("  issues.jsonl")

    if summary.issues_by_severity["error"] > 0:
        raise typer.Exit(code=1)


@app.command()
def index(
    chunks: Annotated[
        Path,
        typer.Option("--chunks", help="入力chunks.jsonlへのパス。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="BM25インデックスの保存先。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    ngram_min: Annotated[
        int,
        typer.Option("--ngram-min", help="日本語N-gramの最小長。"),
    ] = 2,
    ngram_max: Annotated[
        int,
        typer.Option("--ngram-max", help="日本語N-gramの最大長。"),
    ] = 3,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存インデックスを置き換える。"),
    ] = False,
) -> None:
    """chunks.jsonlからBM25インデックスを構築する。"""
    try:
        retrieval_chunks = load_retrieval_chunks(chunks)
        source_sha256 = calculate_file_sha256(chunks)
        bm25_index = build_bm25_index(
            retrieval_chunks,
            source_sha256=source_sha256,
            ngram_min=ngram_min,
            ngram_max=ngram_max,
        )
        save_bm25_index(bm25_index, output_dir, overwrite=overwrite)
    except (RetrievalInputError, RetrievalIndexError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo(f"入力: {chunks.resolve()}")
    typer.echo(f"チャンク数: {len(retrieval_chunks):,}")
    typer.echo(f"索引対象チャンク数: {len(bm25_index.records):,}")
    typer.echo(f"入力SHA-256: {source_sha256}")
    typer.echo("")
    typer.echo("構築チャネル:")
    for channel_name in SEARCH_CHANNELS:
        typer.echo(f"  {channel_name}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  manifest.json")
    typer.echo("  records.jsonl")
    typer.echo("  content_word/")
    typer.echo("  content_ngram/")
    typer.echo("  context_word/")


@app.command("build-relation-graph")
def build_relation_graph(
    bm25_index_dir: Annotated[
        Path,
        typer.Option("--bm25-index-dir", help="入力BM25インデックスの保存先。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="文書関係グラフの保存先。"),
    ] = Path("artifacts") / "indexes" / "relation-graph",
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存の関係グラフを置き換える。"),
    ] = False,
) -> None:
    """BM25の全recordから文書関係グラフと型付きEvidence Graphを構築する。"""
    try:
        loaded_index = load_bm25_index(bm25_index_dir)
        source_sha256 = _index_source_sha256(loaded_index.manifest)
        graph = build_document_relation_graph(
            loaded_index.records,
            source_sha256=source_sha256,
        )
        save_document_relation_graph(graph, output_dir, overwrite=overwrite)
        evidence_graph = build_evidence_graph(
            loaded_index.records,
            source_sha256=source_sha256,
        )
        save_evidence_graph(
            evidence_graph,
            output_dir / "evidence",
            overwrite=overwrite,
        )
    except (
        EvidenceGraphError,
        RetrievalIndexError,
        RelationGraphError,
        ValueError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo(f"入力: {bm25_index_dir.resolve()}")
    typer.echo(f"文書数: {graph.summary.document_count:,}")
    typer.echo(f"関係数: {graph.summary.edge_count:,}")
    typer.echo(f"原本範囲数: {graph.summary.source_scope_count:,}")
    typer.echo("関係別:")
    for relation_name, count in graph.summary.by_relation.items():
        typer.echo(f"  {relation_name}: {count:,}")
    typer.echo("")
    typer.echo(f"Evidence node数: {evidence_graph.summary.node_count:,}")
    typer.echo(f"Evidence edge数: {evidence_graph.summary.edge_count:,}")
    typer.echo("Evidence node型別:")
    for node_type, count in evidence_graph.summary.by_node_type.items():
        typer.echo(f"  {node_type}: {count:,}")
    typer.echo(f"出力: {output_dir.resolve()}")


@app.command()
def search(
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", help="BM25インデックスの保存先。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    query: Annotated[
        str,
        typer.Option("--query", help="検索クエリ。"),
    ] = "",
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="取得する検索結果数。"),
    ] = 10,
    candidate_multiplier: Annotated[
        int,
        typer.Option("--candidate-multiplier", help="各チャネルで取得する候補倍率。"),
    ] = 5,
    rrf_k: Annotated[
        int,
        typer.Option("--rrf-k", help="RRFの順位緩和パラメータ。"),
    ] = 60,
    preview_chars: Annotated[
        int,
        typer.Option("--preview-chars", help="標準出力に表示する本文プレビュー文字数。"),
    ] = 300,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="検索結果JSONの保存先。"),
    ] = None,
) -> None:
    """保存済みBM25インデックスを検索する。"""
    try:
        if preview_chars < 0:
            raise ValueError("preview_charsは0以上である必要があります。")
        loaded_index = load_bm25_index(index_dir)
        retriever = Bm25Retriever(
            loaded_index,
            candidate_multiplier=candidate_multiplier,
            rrf_k=rrf_k,
        )
        search_results = retriever.search(query, top_k=top_k)
        if output is not None:
            save_search_results(output, query=query, top_k=top_k, results=search_results)
    except (RetrievalIndexError, SearchInputError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo(f"検索語: {query}")
    typer.echo(f"取得件数: {len(search_results)}")
    typer.echo("")
    for result in search_results:
        typer.echo(f"{result.rank}. score={result.score:.6f}")
        _echo_display(f"   file: {result.relative_path}")
        _echo_display(f"   locator: {result.locator}")
        _echo_display(f"   parser: {result.parser_name}")
        _echo_display(f"   unit: {result.unit_type}")
        channels = ", ".join(
            f"{channel_name}={rank}" for channel_name, rank in result.channel_ranks.items()
        )
        _echo_display(f"   channels: {channels}")
        _echo_display(f"   preview: {_preview_text(result.text, preview_chars)}")
        typer.echo("")


@app.command("dense-search")
def dense_search(
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", help="Dense indexの保存先ディレクトリ。"),
    ] = Path("artifacts") / "indexes" / "dense",
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="prepare-embedding-modelで保存したモデルディレクトリ。"),
    ] = Path("artifacts") / "models" / "embeddings" / "bge-m3",
    query: Annotated[
        str,
        typer.Option("--query", help="検索クエリ。"),
    ] = "",
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="取得する検索結果数。"),
    ] = 10,
    device: Annotated[
        str,
        typer.Option("--device", help="埋め込み実行デバイス。cpu/gpu/autoを指定する。"),
    ] = "auto",
    model_dtype: Annotated[
        str,
        typer.Option("--model-dtype", help="モデルdtype。auto/float32/float16/bfloat16。"),
    ] = "auto",
    preview_chars: Annotated[
        int,
        typer.Option("--preview-chars", help="標準出力に表示する本文プレビュー文字数。"),
    ] = 300,
    interactive: Annotated[
        bool,
        typer.Option("--interactive", help="モデルとindexを保持して複数の検索語を受け付ける。"),
    ] = False,
) -> None:
    """保存済みDense indexを検索する。"""
    try:
        if preview_chars < 0:
            raise ValueError("preview_charsは0以上である必要があります。")
        if top_k <= 0:
            raise ValueError("top_kは1以上である必要があります。")
        typer.echo(f"Dense indexを読み込んでいます: {index_dir.resolve()}")
        loaded_index = load_dense_index(index_dir)
        typer.echo(f"Dense indexを読み込みました: {len(loaded_index.payloads):,}件")
        typer.echo(f"埋め込みモデルを読み込んでいます: device={device} dtype={model_dtype}")
        embedding_model = SentenceTransformerDenseEmbeddingModel(
            EmbeddingModelOptions(
                model_dir=model_dir,
                requested_device=device,
                requested_dtype=model_dtype,
                local_files_only=True,
            )
        )
        typer.echo("埋め込みモデルを読み込みました。")
        retriever = DenseRetriever(loaded_index, embedding_model)
        if interactive:
            _run_dense_search_interactive(
                retriever,
                initial_query=query,
                top_k=top_k,
                preview_chars=preview_chars,
            )
            return
        search_results = retriever.search(query, top_k=top_k)
    except (DenseIndexError, SearchInputError, ValueError, FileNotFoundError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    _echo_dense_search_results(
        query,
        search_results,
        timing=retriever.last_timing,
        preview_chars=preview_chars,
    )


@app.command("hybrid-search")
def hybrid_search(
    dense_index_dir: Annotated[
        Path,
        typer.Option("--dense-index-dir", help="Dense indexの保存先。"),
    ] = Path("artifacts") / "indexes" / "dense",
    bm25_index_dir: Annotated[
        Path,
        typer.Option("--bm25-index-dir", help="BM25 indexの保存先。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    relation_graph_dir: Annotated[
        Path | None,
        typer.Option("--relation-graph-dir", help="文書関係グラフの保存先。"),
    ] = None,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="ローカル埋め込みモデル。"),
    ] = Path("artifacts") / "models" / "embeddings" / "bge-m3",
    query: Annotated[str, typer.Option("--query", help="検索クエリ。")] = "",
    top_k: Annotated[int, typer.Option("--top-k")] = 10,
    candidate_multiplier: Annotated[int, typer.Option("--candidate-multiplier")] = 5,
    rrf_k: Annotated[int, typer.Option("--rrf-k")] = 60,
    device: Annotated[str, typer.Option("--device")] = "auto",
    model_dtype: Annotated[str, typer.Option("--model-dtype")] = "auto",
    rerank: Annotated[
        bool,
        typer.Option("--rerank/--no-rerank", help="Cross-Encoder再ランキングを適用する。"),
    ] = False,
    reranker_model_dir: Annotated[
        Path,
        typer.Option("--reranker-model-dir", help="ローカルCross-Encoderモデル。"),
    ] = Path("artifacts") / "models" / "rerankers" / "bge-reranker-v2-m3",
    reranker_device: Annotated[
        str,
        typer.Option("--reranker-device", help="Cross-Encoderのcpu/gpu/auto。"),
    ] = "cpu",
    reranker_model_dtype: Annotated[
        str,
        typer.Option("--reranker-model-dtype", help="Cross-Encoderのモデルdtype。"),
    ] = "auto",
    reranker_batch_size: Annotated[
        int,
        typer.Option("--reranker-batch-size", help="Cross-Encoder推論batch size。"),
    ] = DEFAULT_RERANKER_BATCH_SIZE,
    reranker_max_length: Annotated[
        int,
        typer.Option("--reranker-max-length", help="Cross-Encoder最大token長。"),
    ] = DEFAULT_RERANKER_MAX_LENGTH,
    rerank_candidate_multiplier: Annotated[
        int,
        typer.Option("--rerank-candidate-multiplier", help="最終件数に対する再採点候補倍率。"),
    ] = DEFAULT_RERANK_CANDIDATE_MULTIPLIER,
    preview_chars: Annotated[int, typer.Option("--preview-chars")] = 300,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """同一コーパスのDense・BM25・明示ファイル名一致を統合して検索する。"""
    try:
        if preview_chars < 0:
            raise ValueError("preview_charsは0以上である必要があります。")
        loaded_dense_index = load_dense_index(dense_index_dir)
        loaded_bm25_index = load_bm25_index(bm25_index_dir)
        source_sha256 = _hybrid_index_source_sha256(
            loaded_dense_index.manifest,
            loaded_bm25_index.manifest,
        )
        relation_graph, evidence_graph = _load_optional_relation_graphs(
            relation_graph_dir,
            expected_source_sha256=source_sha256,
        )
        embedding_model = SentenceTransformerDenseEmbeddingModel(
            EmbeddingModelOptions(
                model_dir=model_dir,
                requested_device=device,
                requested_dtype=model_dtype,
                local_files_only=True,
            )
        )
        candidate_retriever = HybridRetriever(
            DenseRetriever(loaded_dense_index, embedding_model),
            Bm25Retriever(
                loaded_bm25_index,
                candidate_multiplier=candidate_multiplier,
                rrf_k=rrf_k,
            ),
            source_records=loaded_bm25_index.records,
            relation_graph=relation_graph,
            evidence_graph=evidence_graph,
            candidate_multiplier=candidate_multiplier,
            rrf_k=rrf_k,
        )
        retriever: Retriever = candidate_retriever
        if rerank:
            retriever = _create_reranking_retriever(
                candidate_retriever,
                model_dir=reranker_model_dir,
                device=reranker_device,
                model_dtype=reranker_model_dtype,
                batch_size=reranker_batch_size,
                max_length=reranker_max_length,
                candidate_multiplier=rerank_candidate_multiplier,
            )
        search_results = retriever.search(query, top_k=top_k)
        if output is not None:
            save_search_results(output, query=query, top_k=top_k, results=search_results)
    except (
        DenseIndexError,
        RelationGraphError,
        RetrievalIndexError,
        RerankingError,
        SearchInputError,
        ValueError,
        FileNotFoundError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    typer.echo(f"検索語: {query}")
    typer.echo(f"再ランキング: {'有効' if rerank else '無効'}")
    typer.echo(f"取得件数: {len(search_results)}")
    typer.echo("")
    for result in search_results:
        channels = ", ".join(
            f"{channel_name}={rank}" for channel_name, rank in result.channel_ranks.items()
        )
        typer.echo(f"{result.rank}. score={result.score:.6f}")
        _echo_display(f"   file: {result.relative_path}")
        _echo_display(f"   locator: {result.locator}")
        _echo_display(f"   channels: {channels}")
        _echo_display(f"   preview: {_preview_text(result.text, preview_chars)}")
        typer.echo("")


def _run_dense_search_interactive(
    retriever: DenseRetriever,
    *,
    initial_query: str,
    top_k: int,
    preview_chars: int,
) -> None:
    """ロード済みモデルを保持し、終了指示まで検索を繰り返す。"""
    typer.echo("対話検索を開始します。空行、:quit、:exitのいずれかで終了します。")
    if initial_query.strip() != "":
        _search_and_echo_dense_results(
            retriever,
            initial_query,
            top_k=top_k,
            preview_chars=preview_chars,
        )
    while True:
        query = typer.prompt("質問", default="", show_default=False)
        if query.strip().lower() in {"", ":quit", ":exit"}:
            typer.echo("対話検索を終了しました。")
            return
        _search_and_echo_dense_results(
            retriever,
            query,
            top_k=top_k,
            preview_chars=preview_chars,
        )


def _search_and_echo_dense_results(
    retriever: DenseRetriever,
    query: str,
    *,
    top_k: int,
    preview_chars: int,
) -> None:
    try:
        search_results = retriever.search(query, top_k=top_k)
    except (SearchInputError, ValueError) as error:
        typer.echo(str(error), err=True)
        return
    _echo_dense_search_results(
        query,
        search_results,
        timing=retriever.last_timing,
        preview_chars=preview_chars,
    )


def _echo_dense_search_results(
    query: str,
    search_results: Sequence[SearchResult],
    *,
    timing: DenseSearchTiming | None,
    preview_chars: int,
) -> None:
    typer.echo(f"検索語: {query}")
    typer.echo(f"取得件数: {len(search_results)}")
    if timing is not None:
        typer.echo(f"検索時間: {timing.total_seconds:.4f}s")
    typer.echo("")
    for result in search_results:
        typer.echo(f"{result.rank}. dense_score={result.score:.6f}")
        _echo_display(f"   file: {result.relative_path}")
        _echo_display(f"   locator: {result.locator}")
        _echo_display(f"   parser: {result.parser_name}")
        _echo_display(f"   unit: {result.unit_type}")
        _echo_display(f"   preview: {_preview_text(result.text, preview_chars)}")
        typer.echo("")


def _echo_display(text: str) -> None:
    """Windows端末でも分解済み日本語で落ちにくい表示に寄せる。"""
    typer.echo(unicodedata.normalize("NFC", text))


def _preview_text(text: str, preview_chars: int) -> str:
    """標準出力へ本文全体を出さないためのプレビューを作る。"""
    if preview_chars == 0:
        return ""
    normalized = unicodedata.normalize("NFC", text.replace("\n", " "))
    if len(normalized) <= preview_chars:
        return normalized
    return normalized[:preview_chars] + "..."


@app.command()
def answer(
    query: Annotated[str, typer.Option("--query", help="回答する質問。")],
    retriever_name: Annotated[
        str,
        typer.Option("--retriever", help="使用する検索器。bm25/dense/hybrid/hybrid-rerank。"),
    ] = "dense",
    index_dir: Annotated[
        Path, typer.Option("--index-dir", help="検索インデックスの保存先。")
    ] = Path("artifacts") / "indexes" / "dense",
    bm25_index_dir: Annotated[
        Path,
        typer.Option("--bm25-index-dir", help="hybrid用BM25インデックス。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    relation_graph_dir: Annotated[
        Path | None,
        typer.Option("--relation-graph-dir", help="hybrid用文書関係グラフ。"),
    ] = None,
    embedding_model_dir: Annotated[
        Path, typer.Option("--embedding-model-dir", help="Dense検索用モデル。")
    ] = Path("artifacts") / "models" / "embeddings" / "bge-m3",
    embedding_device: Annotated[
        str, typer.Option("--embedding-device", help="Dense query埋め込みのデバイス。")
    ] = "cpu",
    llm_tokenizer_dir: Annotated[
        Path, typer.Option("--llm-tokenizer-dir", help="ローカルLLM tokenizer。")
    ] = Path("artifacts") / "models" / "llm" / "qwen3-8b-awq" / "model",
    llm_base_url: Annotated[
        str, typer.Option("--llm-base-url", help="vLLM OpenAI互換API。")
    ] = "http://127.0.0.1:8000/v1",
    llm_model: Annotated[
        str, typer.Option("--llm-model", help="vLLMのserved model名。")
    ] = DEFAULT_SERVED_MODEL_NAME,
    top_k: Annotated[int, typer.Option("--top-k")] = 10,
    hybrid_candidate_multiplier: Annotated[
        int,
        typer.Option("--hybrid-candidate-multiplier"),
    ] = 5,
    hybrid_rrf_k: Annotated[int, typer.Option("--hybrid-rrf-k")] = 60,
    reranker_model_dir: Annotated[
        Path, typer.Option("--reranker-model-dir", help="hybrid-rerank用モデル。")
    ] = Path("artifacts") / "models" / "rerankers" / "bge-reranker-v2-m3",
    reranker_device: Annotated[str, typer.Option("--reranker-device")] = "cpu",
    reranker_model_dtype: Annotated[str, typer.Option("--reranker-model-dtype")] = "auto",
    reranker_batch_size: Annotated[int, typer.Option("--reranker-batch-size")] = (
        DEFAULT_RERANKER_BATCH_SIZE
    ),
    reranker_max_length: Annotated[int, typer.Option("--reranker-max-length")] = (
        DEFAULT_RERANKER_MAX_LENGTH
    ),
    rerank_candidate_multiplier: Annotated[
        int, typer.Option("--rerank-candidate-multiplier")
    ] = DEFAULT_RERANK_CANDIDATE_MULTIPLIER,
    max_contexts: Annotated[int, typer.Option("--max-contexts")] = 6,
    max_contexts_per_document: Annotated[int, typer.Option("--max-contexts-per-document")] = 3,
    context_token_budget: Annotated[int, typer.Option("--context-token-budget")] = 2800,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 512,
    timeout_seconds: Annotated[float, typer.Option("--timeout-seconds")] = 120.0,
    allow_remote_llm: Annotated[bool, typer.Option("--allow-remote-llm")] = False,
    evidence_completeness_threshold: Annotated[
        float,
        typer.Option(
            "--evidence-completeness-threshold",
            help="具体回答を採用する根拠完全性の下限。0で抑制を無効化する。",
        ),
    ] = 0.0,
    output: Annotated[Path, typer.Option("--output", help="回答JSONの保存先。")] = Path("artifacts")
    / "answers"
    / "answer.json",
) -> None:
    """BM25またはDense検索から根拠付き回答を生成する。"""
    try:
        service, _ = _create_rag_runtime(
            retriever_name=retriever_name,
            index_dir=index_dir,
            bm25_index_dir=bm25_index_dir,
            relation_graph_dir=relation_graph_dir,
            embedding_model_dir=embedding_model_dir,
            embedding_device=embedding_device,
            llm_tokenizer_dir=llm_tokenizer_dir,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            timeout_seconds=timeout_seconds,
            allow_remote_llm=allow_remote_llm,
            hybrid_candidate_multiplier=hybrid_candidate_multiplier,
            hybrid_rrf_k=hybrid_rrf_k,
            reranker_model_dir=reranker_model_dir,
            reranker_device=reranker_device,
            reranker_model_dtype=reranker_model_dtype,
            reranker_batch_size=reranker_batch_size,
            reranker_max_length=reranker_max_length,
            rerank_candidate_multiplier=rerank_candidate_multiplier,
            evidence_completeness_threshold=evidence_completeness_threshold,
        )
        rag_answer = service.answer(
            query,
            top_k=top_k,
            context_config=RagContextConfig(
                max_contexts=max_contexts,
                max_contexts_per_document=max_contexts_per_document,
                context_token_budget=context_token_budget,
            ),
            generation_config=GenerationConfig(max_tokens=max_tokens),
        )
        save_rag_answer(rag_answer, output)
    except (
        DenseIndexError,
        RetrievalIndexError,
        RerankingError,
        SearchInputError,
        GenerationClientError,
        ValueError,
        FileNotFoundError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    typer.echo(f"質問: {rag_answer.query}")
    typer.echo(f"Retriever: {rag_answer.retriever_name}")
    typer.echo(f"回答: {rag_answer.answer or '(生成失敗)'}")
    typer.echo(f"信頼度: {rag_answer.evidence_assessment.confidence_level}")
    if rag_answer.evidence_assessment.completeness_score is not None:
        typer.echo(f"根拠完全性: {rag_answer.evidence_assessment.completeness_score:.3f}")
    if rag_answer.answer_verification is not None:
        typer.echo(f"追加検証: {rag_answer.answer_verification.verdict or '失敗'}")
    typer.echo("引用:")
    if rag_answer.citations:
        for citation in rag_answer.citations:
            _echo_display(f"  [{citation.source_id}] {citation.relative_path} {citation.locator}")
    else:
        typer.echo("  なし")
    typer.echo(f"検索時間: {rag_answer.timing.retrieval_seconds:.4f}s")
    typer.echo(f"生成時間: {rag_answer.timing.generation_seconds:.4f}s")
    typer.echo(f"合計時間: {rag_answer.timing.total_seconds:.4f}s")
    typer.echo(f"出力: {output.resolve()}")


@app.command("evaluate-rag")
def evaluate_rag(
    queries: Annotated[Path, typer.Option("--queries", help="質問JSONL。")],
    retriever_name: Annotated[str, typer.Option("--retriever")] = "dense",
    index_dir: Annotated[Path, typer.Option("--index-dir")] = Path("artifacts")
    / "indexes"
    / "dense",
    bm25_index_dir: Annotated[
        Path,
        typer.Option("--bm25-index-dir", help="hybrid用BM25インデックス。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    relation_graph_dir: Annotated[
        Path | None,
        typer.Option("--relation-graph-dir", help="hybrid用文書関係グラフ。"),
    ] = None,
    embedding_model_dir: Annotated[Path, typer.Option("--embedding-model-dir")] = Path("artifacts")
    / "models"
    / "embeddings"
    / "bge-m3",
    embedding_device: Annotated[str, typer.Option("--embedding-device")] = "cpu",
    llm_tokenizer_dir: Annotated[Path, typer.Option("--llm-tokenizer-dir")] = Path("artifacts")
    / "models"
    / "llm"
    / "qwen3-8b-awq"
    / "model",
    llm_base_url: Annotated[str, typer.Option("--llm-base-url")] = ("http://127.0.0.1:8000/v1"),
    llm_model: Annotated[str, typer.Option("--llm-model")] = DEFAULT_SERVED_MODEL_NAME,
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("artifacts")
    / "evaluation"
    / "rag-qwen3",
    top_k: Annotated[int, typer.Option("--top-k")] = 10,
    hybrid_candidate_multiplier: Annotated[
        int,
        typer.Option("--hybrid-candidate-multiplier"),
    ] = 5,
    hybrid_rrf_k: Annotated[int, typer.Option("--hybrid-rrf-k")] = 60,
    reranker_model_dir: Annotated[
        Path, typer.Option("--reranker-model-dir", help="hybrid-rerank用モデル。")
    ] = Path("artifacts") / "models" / "rerankers" / "bge-reranker-v2-m3",
    reranker_device: Annotated[str, typer.Option("--reranker-device")] = "cpu",
    reranker_model_dtype: Annotated[str, typer.Option("--reranker-model-dtype")] = "auto",
    reranker_batch_size: Annotated[int, typer.Option("--reranker-batch-size")] = (
        DEFAULT_RERANKER_BATCH_SIZE
    ),
    reranker_max_length: Annotated[int, typer.Option("--reranker-max-length")] = (
        DEFAULT_RERANKER_MAX_LENGTH
    ),
    rerank_candidate_multiplier: Annotated[
        int, typer.Option("--rerank-candidate-multiplier")
    ] = DEFAULT_RERANK_CANDIDATE_MULTIPLIER,
    max_contexts: Annotated[int, typer.Option("--max-contexts")] = 6,
    max_contexts_per_document: Annotated[int, typer.Option("--max-contexts-per-document")] = 3,
    context_token_budget: Annotated[int, typer.Option("--context-token-budget")] = 2800,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 512,
    timeout_seconds: Annotated[float, typer.Option("--timeout-seconds")] = 120.0,
    allow_remote_llm: Annotated[bool, typer.Option("--allow-remote-llm")] = False,
    evidence_completeness_threshold: Annotated[
        float,
        typer.Option("--evidence-completeness-threshold"),
    ] = 0.0,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
) -> None:
    """質問を順番にRAG回答し、目視評価成果物を保存する。"""
    try:
        service, client = _create_rag_runtime(
            retriever_name=retriever_name,
            index_dir=index_dir,
            bm25_index_dir=bm25_index_dir,
            relation_graph_dir=relation_graph_dir,
            embedding_model_dir=embedding_model_dir,
            embedding_device=embedding_device,
            llm_tokenizer_dir=llm_tokenizer_dir,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            timeout_seconds=timeout_seconds,
            allow_remote_llm=allow_remote_llm,
            hybrid_candidate_multiplier=hybrid_candidate_multiplier,
            hybrid_rrf_k=hybrid_rrf_k,
            reranker_model_dir=reranker_model_dir,
            reranker_device=reranker_device,
            reranker_model_dtype=reranker_model_dtype,
            reranker_batch_size=reranker_batch_size,
            reranker_max_length=reranker_max_length,
            rerank_candidate_multiplier=rerank_candidate_multiplier,
            evidence_completeness_threshold=evidence_completeness_threshold,
        )
        health = client.health_check()
        if not health.is_healthy:
            raise GenerationClientError(health.detail)
        evaluation_queries = load_search_evaluation_queries(queries)
        prompt_builder = RagPromptBuilder()
        evaluation_result = RagEvaluationService(service).evaluate(
            evaluation_queries,
            top_k=top_k,
            context_config=RagContextConfig(
                max_contexts=max_contexts,
                max_contexts_per_document=max_contexts_per_document,
                context_token_budget=context_token_budget,
            ),
            generation_config=GenerationConfig(max_tokens=max_tokens),
            manifest={
                "schema_version": 1,
                "retriever": retriever_name.lower(),
                "index_dir": index_dir.as_posix(),
                "bm25_index_dir": (
                    bm25_index_dir.as_posix()
                    if retriever_name.lower() in {"hybrid", "hybrid-rerank"}
                    else None
                ),
                "relation_graph_dir": (
                    relation_graph_dir.as_posix()
                    if relation_graph_dir is not None
                    and retriever_name.lower() in {"hybrid", "hybrid-rerank"}
                    else None
                ),
                "reranker_model_dir": (
                    reranker_model_dir.as_posix()
                    if retriever_name.lower() == "hybrid-rerank"
                    else None
                ),
                "llm_model": llm_model,
                "llm_base_url": llm_base_url,
                "query_file_sha256": calculate_query_file_sha256(queries),
                "prompt_id": prompt_builder.prompt_id,
                "prompt_sha256": prompt_builder.prompt_sha256,
                "evidence_confidence_policy": EVIDENCE_CONFIDENCE_POLICY_ID,
                "evidence_completeness_policy": EVIDENCE_COMPLETENESS_POLICY_ID,
                "answer_verifier_prompt_id": ANSWER_VERIFIER_PROMPT_ID,
                "answer_verifier_prompt_sha256": RagAnswerVerifier().prompt_sha256,
                "parameters": {
                    "top_k": top_k,
                    "hybrid_candidate_multiplier": hybrid_candidate_multiplier,
                    "hybrid_rrf_k": hybrid_rrf_k,
                    "reranker_device": reranker_device,
                    "reranker_model_dtype": reranker_model_dtype,
                    "reranker_batch_size": reranker_batch_size,
                    "reranker_max_length": reranker_max_length,
                    "rerank_candidate_multiplier": rerank_candidate_multiplier,
                    "max_contexts": max_contexts,
                    "max_contexts_per_document": max_contexts_per_document,
                    "context_token_budget": context_token_budget,
                    "max_tokens": max_tokens,
                    "evidence_completeness_threshold": evidence_completeness_threshold,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": 42,
                },
            },
        )
        save_rag_evaluation(evaluation_result, output_dir, overwrite=overwrite)
    except (
        DenseIndexError,
        RetrievalIndexError,
        RerankingError,
        SearchEvaluationInputError,
        GenerationClientError,
        ValueError,
        FileNotFoundError,
        FileExistsError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    summary = evaluation_result.summary
    typer.echo(f"質問数: {summary.query_count}")
    typer.echo(f"生成成功: {summary.generation_success_count}")
    typer.echo(f"生成失敗: {summary.generation_failed_count}")
    typer.echo(f"コンテキストなし: {summary.no_context_count}")
    typer.echo(f"信頼度判定による棄権: {summary.low_confidence_abstention_count}")
    typer.echo(f"中信頼回答の追加検証: {summary.answer_verification_attempt_count}")
    typer.echo(f"追加検証による修正: {summary.answer_verification_revised_count}")
    typer.echo(f"引用あり: {summary.answers_with_citations}")
    typer.echo(f"架空引用あり: {summary.answers_with_unknown_citations}")
    typer.echo(f"出力先: {output_dir.resolve()}")


@app.command("evaluate-submission")
def evaluate_submission(
    references: Annotated[
        Path,
        typer.Option("--references", help="index・question・answer列を持つvalid正解CSV。"),
    ],
    predictions: Annotated[
        Path,
        typer.Option("--predictions", help="評価するヘッダーなし提出CSV。"),
    ],
    answers_jsonl: Annotated[
        Path | None,
        typer.Option("--answers-jsonl", help="submitが生成した監査answers.jsonl。"),
    ] = None,
    chunks: Annotated[
        Path | None,
        typer.Option("--chunks", help="前後関係を診断する検索用chunks.jsonl。"),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="評価成果物の保存先。"),
    ] = Path("artifacts") / "evaluation" / "submission-valid",
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
    threshold_step: Annotated[
        float,
        typer.Option(
            "--threshold-step",
            help="根拠完全性の閾値探索間隔。",
        ),
    ] = 0.05,
) -> None:
    """生成済み提出回答をvalid正解と照合し、決定的な代理評価を保存する。"""
    try:
        reference_answers = load_reference_answers(references)
        prediction_answers = load_prediction_answers(predictions)
        audits = None if answers_jsonl is None else load_submission_audits(answers_jsonl)
        if chunks is not None and audits is None:
            raise AnswerEvaluationInputError(
                "--chunksを使用する場合は--answers-jsonlも指定してください。"
            )
        evaluation_result = AnswerEvaluationService().evaluate(
            reference_answers,
            prediction_answers,
            audits=audits,
            reference_file_sha256=calculate_evaluation_file_sha256(references),
            predictions_file_sha256=calculate_evaluation_file_sha256(predictions),
            answers_jsonl_sha256=(
                None if answers_jsonl is None else calculate_evaluation_file_sha256(answers_jsonl)
            ),
        )
        chunk_diagnostics = (
            None
            if chunks is None or audits is None
            else ChunkDiagnosticService().diagnose(audits, chunks)
        )
        generalization_result = (
            None
            if audits is None
            else GeneralizationEvaluationService(threshold_step=threshold_step).evaluate(
                evaluation_result,
                audits,
            )
        )
        save_answer_evaluation(
            evaluation_result,
            output_dir,
            overwrite=overwrite,
            chunk_diagnostics=chunk_diagnostics,
            generalization=generalization_result,
        )
    except (AnswerEvaluationInputError, FileExistsError, OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    summary = evaluation_result.summary
    typer.echo("提出回答評価を完了しました")
    typer.echo("")
    typer.echo(f"質問数: {summary.question_count}")
    typer.echo(f"完全一致: {summary.exact_count}")
    typer.echo(f"部分一致: {summary.partial_count}")
    typer.echo(f"Missing: {summary.missing_count}")
    typer.echo(f"不一致: {summary.mismatch_count}")
    typer.echo(f"具体回答率: {summary.coverage:.2%}")
    typer.echo(f"具体回答中の完全一致率: {summary.exact_precision:.2%}")
    typer.echo(f"high完全一致率: {summary.high_confidence_exact_precision:.2%}")
    typer.echo(f"根拠取得済みで未正解: {summary.reference_fully_in_context_non_exact_count}")
    typer.echo(f"厳格代理スコア: {summary.strict_proxy_score:.6f}")
    typer.echo(f"楽観代理スコア: {summary.optimistic_proxy_score:.6f}")
    if chunk_diagnostics is not None:
        typer.echo(
            "チャンク診断: "
            f"{chunk_diagnostics.summary.chunks_found}/"
            f"{chunk_diagnostics.summary.selected_context_count}件照合"
        )
    if generalization_result is not None:
        generalization_summary = generalization_result.summary
        typer.echo(f"推奨根拠完全性閾値: {generalization_summary.recommended_threshold:.3f}")
        typer.echo(
            "組織ホールドアウト厳格代理スコア: "
            f"{generalization_summary.mean_holdout_strict_proxy_score:.6f}"
        )
    typer.echo("")
    typer.echo(f"出力先: {output_dir.resolve()}")


@app.command("audit-corpus-coverage")
def audit_corpus_coverage(
    references: Annotated[
        Path,
        typer.Option("--references", help="index・question・answerを持つvalid正解CSV。"),
    ],
    documents: Annotated[
        Path,
        typer.Option("--documents", help="監査するdocuments.jsonl。"),
    ],
    chunks: Annotated[
        Path,
        typer.Option("--chunks", help="監査するchunks.jsonl。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="正解根拠保存監査の出力先。"),
    ] = Path("artifacts") / "evaluation" / "corpus-coverage",
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存の監査成果物を置き換える。"),
    ] = False,
) -> None:
    """正解根拠が抽出・チャンク成果物へ保存された範囲を監査する。"""
    try:
        reference_answers = load_reference_answers(references)
        result = CorpusCoverageService().audit(
            reference_answers,
            documents_path=documents,
            chunks_path=chunks,
            references_path=references,
        )
        save_corpus_coverage_result(result, output_dir, overwrite=overwrite)
    except (AnswerEvaluationInputError, FileExistsError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    summary = result.summary
    typer.echo("コーパス正解根拠監査を完了しました")
    typer.echo(f"質問数: {summary.question_count}")
    typer.echo(f"単一チャンクに直接保存: {summary.direct_chunk_count}")
    typer.echo(f"同一原本内に分散保存: {summary.same_document_count}")
    typer.echo(f"複数原本に分散保存: {summary.distributed_documents_count}")
    typer.echo(f"一部だけ保存: {summary.partial_evidence_count}")
    typer.echo(f"決定的な導出が必要: {summary.derivation_required_count}")
    typer.echo(f"視覚関係の抽出が必要: {summary.visual_relation_required_count}")
    typer.echo(f"正解表現を未検出: {summary.not_found_count}")
    typer.echo(f"質問と原本パスが一致する直接根拠: {summary.source_aligned_direct_count}")
    typer.echo("")
    typer.echo(f"出力先: {output_dir.resolve()}")
    typer.echo("  summary.json")
    typer.echo("  question_coverage.jsonl")
    typer.echo("  report.md")


@app.command()
def submit(
    questions: Annotated[
        Path,
        typer.Option("--questions", help="コンペ質問CSV。"),
    ],
    retriever_name: Annotated[
        str,
        typer.Option("--retriever", help="使用する検索器。bm25/dense/hybrid/hybrid-rerank。"),
    ] = "dense",
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", help="検索インデックスの保存先。"),
    ] = Path("artifacts") / "indexes" / "dense",
    bm25_index_dir: Annotated[
        Path,
        typer.Option("--bm25-index-dir", help="hybrid用BM25インデックス。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    relation_graph_dir: Annotated[
        Path | None,
        typer.Option("--relation-graph-dir", help="hybrid用文書関係グラフ。"),
    ] = None,
    embedding_model_dir: Annotated[
        Path,
        typer.Option("--embedding-model-dir", help="Dense検索用モデル。"),
    ] = Path("artifacts") / "models" / "embeddings" / "bge-m3",
    embedding_device: Annotated[
        str,
        typer.Option("--embedding-device", help="Dense query埋め込みのデバイス。"),
    ] = "cpu",
    llm_tokenizer_dir: Annotated[
        Path,
        typer.Option("--llm-tokenizer-dir", help="ローカルLLM tokenizer。"),
    ] = Path("artifacts") / "models" / "llm" / "qwen3-8b-awq" / "model",
    llm_base_url: Annotated[
        str,
        typer.Option("--llm-base-url", help="vLLM OpenAI互換API。"),
    ] = "http://127.0.0.1:8000/v1",
    llm_model: Annotated[
        str,
        typer.Option("--llm-model", help="vLLMのserved model名。"),
    ] = DEFAULT_SERVED_MODEL_NAME,
    output: Annotated[
        Path,
        typer.Option("--output", help="ヘッダーなし提出CSV。"),
    ] = Path("predictions.csv"),
    zip_output: Annotated[
        Path,
        typer.Option("--zip-output", help="提出用zip。"),
    ] = Path("submission.zip"),
    run_dir: Annotated[
        Path,
        typer.Option("--run-dir", help="回答根拠と実行条件の保存先。"),
    ] = Path("artifacts") / "runs" / "submission",
    top_k: Annotated[int, typer.Option("--top-k")] = 10,
    hybrid_candidate_multiplier: Annotated[
        int,
        typer.Option("--hybrid-candidate-multiplier"),
    ] = 5,
    hybrid_rrf_k: Annotated[int, typer.Option("--hybrid-rrf-k")] = 60,
    reranker_model_dir: Annotated[
        Path, typer.Option("--reranker-model-dir", help="hybrid-rerank用モデル。")
    ] = Path("artifacts") / "models" / "rerankers" / "bge-reranker-v2-m3",
    reranker_device: Annotated[str, typer.Option("--reranker-device")] = "cpu",
    reranker_model_dtype: Annotated[str, typer.Option("--reranker-model-dtype")] = "auto",
    reranker_batch_size: Annotated[int, typer.Option("--reranker-batch-size")] = (
        DEFAULT_RERANKER_BATCH_SIZE
    ),
    reranker_max_length: Annotated[int, typer.Option("--reranker-max-length")] = (
        DEFAULT_RERANKER_MAX_LENGTH
    ),
    rerank_candidate_multiplier: Annotated[
        int, typer.Option("--rerank-candidate-multiplier")
    ] = DEFAULT_RERANK_CANDIDATE_MULTIPLIER,
    max_contexts: Annotated[int, typer.Option("--max-contexts")] = 6,
    max_contexts_per_document: Annotated[int, typer.Option("--max-contexts-per-document")] = 3,
    context_token_budget: Annotated[int, typer.Option("--context-token-budget")] = 2800,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 256,
    max_answer_tokens: Annotated[
        int,
        typer.Option("--max-answer-tokens", help="評価token数の保守的な安全上限。"),
    ] = 1000,
    timeout_seconds: Annotated[float, typer.Option("--timeout-seconds")] = 180.0,
    allow_remote_llm: Annotated[bool, typer.Option("--allow-remote-llm")] = False,
    evidence_completeness_threshold: Annotated[
        float,
        typer.Option("--evidence-completeness-threshold"),
    ] = 0.0,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
) -> None:
    """質問CSVへ一括回答し、コンペ提出CSVとzipを生成する。"""
    try:
        if not 1 <= max_answer_tokens <= 1000:
            raise ValueError("max_answer_tokensは1以上1000以下である必要があります。")
        competition_questions = load_competition_questions(questions)
        prompt_builder = RagPromptBuilder(
            COMPETITION_PROMPT_PATH,
            prompt_id=COMPETITION_PROMPT_ID,
        )
        token_counter = LocalLlmTokenCounter(llm_tokenizer_dir)
        service, client = _create_rag_runtime(
            retriever_name=retriever_name,
            index_dir=index_dir,
            bm25_index_dir=bm25_index_dir,
            relation_graph_dir=relation_graph_dir,
            embedding_model_dir=embedding_model_dir,
            embedding_device=embedding_device,
            llm_tokenizer_dir=llm_tokenizer_dir,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            timeout_seconds=timeout_seconds,
            allow_remote_llm=allow_remote_llm,
            prompt_builder=prompt_builder,
            token_counter=token_counter,
            hybrid_candidate_multiplier=hybrid_candidate_multiplier,
            hybrid_rrf_k=hybrid_rrf_k,
            reranker_model_dir=reranker_model_dir,
            reranker_device=reranker_device,
            reranker_model_dtype=reranker_model_dtype,
            reranker_batch_size=reranker_batch_size,
            reranker_max_length=reranker_max_length,
            rerank_candidate_multiplier=rerank_candidate_multiplier,
            evidence_completeness_threshold=evidence_completeness_threshold,
        )
        health = client.health_check()
        if not health.is_healthy:
            raise GenerationClientError(health.detail)
        submission_result = SubmissionService(
            service,
            CompetitionAnswerFormatter(
                max_tokens=max_answer_tokens,
                token_counter=token_counter,
            ),
        ).generate(
            competition_questions,
            top_k=top_k,
            context_config=RagContextConfig(
                max_contexts=max_contexts,
                max_contexts_per_document=max_contexts_per_document,
                context_token_budget=context_token_budget,
            ),
            generation_config=GenerationConfig(max_tokens=max_tokens),
            progress_callback=_echo_submission_progress,
        )
        normalized_retriever = retriever_name.lower()
        save_submission_result(
            submission_result,
            output_csv=output,
            zip_output=zip_output,
            run_dir=run_dir,
            overwrite=overwrite,
            manifest={
                "schema_version": 1,
                "questions_sha256": calculate_questions_sha256(questions),
                "retriever": normalized_retriever,
                "index_dir": index_dir.as_posix(),
                "bm25_index_dir": (
                    bm25_index_dir.as_posix()
                    if normalized_retriever in {"hybrid", "hybrid-rerank"}
                    else None
                ),
                "relation_graph_dir": (
                    relation_graph_dir.as_posix()
                    if relation_graph_dir is not None
                    and normalized_retriever in {"hybrid", "hybrid-rerank"}
                    else None
                ),
                "reranker_model_dir": (
                    reranker_model_dir.as_posix()
                    if normalized_retriever == "hybrid-rerank"
                    else None
                ),
                "llm_model": llm_model,
                "llm_base_url": llm_base_url,
                "prompt_id": prompt_builder.prompt_id,
                "prompt_sha256": prompt_builder.prompt_sha256,
                "evidence_confidence_policy": EVIDENCE_CONFIDENCE_POLICY_ID,
                "evidence_completeness_policy": EVIDENCE_COMPLETENESS_POLICY_ID,
                "answer_verifier_prompt_id": ANSWER_VERIFIER_PROMPT_ID,
                "answer_verifier_prompt_sha256": RagAnswerVerifier().prompt_sha256,
                "answer_token_upper_bound": "llm-tokenizer",
                "parameters": {
                    "top_k": top_k,
                    "hybrid_candidate_multiplier": hybrid_candidate_multiplier,
                    "hybrid_rrf_k": hybrid_rrf_k,
                    "reranker_device": reranker_device,
                    "reranker_model_dtype": reranker_model_dtype,
                    "reranker_batch_size": reranker_batch_size,
                    "reranker_max_length": reranker_max_length,
                    "rerank_candidate_multiplier": rerank_candidate_multiplier,
                    "max_contexts": max_contexts,
                    "max_contexts_per_document": max_contexts_per_document,
                    "context_token_budget": context_token_budget,
                    "max_tokens": max_tokens,
                    "max_answer_tokens": max_answer_tokens,
                    "evidence_completeness_threshold": evidence_completeness_threshold,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": 42,
                },
            },
        )
    except (
        DenseIndexError,
        RetrievalIndexError,
        RerankingError,
        SubmissionInputError,
        SubmissionOutputError,
        GenerationClientError,
        ValueError,
        FileNotFoundError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    summary = submission_result.summary
    typer.echo("")
    typer.echo(f"質問数: {summary.question_count}")
    typer.echo(f"生成成功: {summary.generation_succeeded_count}")
    typer.echo(f"生成失敗: {summary.generation_failed_count}")
    typer.echo(f"フォールバック回答: {summary.fallback_answer_count}")
    typer.echo(f"信頼度判定による棄権: {summary.low_confidence_abstention_count}")
    typer.echo(f"中信頼回答の追加検証: {summary.answer_verification_attempt_count}")
    typer.echo(f"追加検証による修正: {summary.answer_verification_revised_count}")
    typer.echo(f"上限による切り詰め: {summary.truncated_answer_count}")
    typer.echo(f"最大回答token上限: {summary.maximum_answer_token_upper_bound:,}")
    typer.echo(f"処理時間: {summary.elapsed_seconds:.2f}s")
    typer.echo("")
    typer.echo(f"提出CSV: {output.resolve()}")
    typer.echo(f"提出zip: {zip_output.resolve()}")
    typer.echo(f"監査成果物: {run_dir.resolve()}")


def _echo_submission_progress(
    position: int,
    total: int,
    item: SubmissionItem,
) -> None:
    """コンペ一括回答の進捗と失敗有無を1質問1行で表示する。"""
    status = "成功" if item.error_type is None else f"失敗({item.error_type})"
    typer.echo(
        f"回答生成: {position:,}/{total:,} index={item.index} "
        f"{status} answer_token_upper_bound={item.answer_token_upper_bound:,}"
    )


def _create_rag_runtime(
    *,
    retriever_name: str,
    index_dir: Path,
    bm25_index_dir: Path,
    relation_graph_dir: Path | None,
    embedding_model_dir: Path,
    embedding_device: str,
    llm_tokenizer_dir: Path,
    llm_base_url: str,
    llm_model: str,
    timeout_seconds: float,
    allow_remote_llm: bool,
    hybrid_candidate_multiplier: int,
    hybrid_rrf_k: int,
    reranker_model_dir: Path,
    reranker_device: str,
    reranker_model_dtype: str,
    reranker_batch_size: int,
    reranker_max_length: int,
    rerank_candidate_multiplier: int,
    evidence_completeness_threshold: float = 0.0,
    prompt_builder: RagPromptBuilder | None = None,
    token_counter: TokenCounter | None = None,
) -> tuple[RagAnswerService, OpenAiCompatibleGenerationClient]:
    normalized_retriever = retriever_name.lower()
    if normalized_retriever == "bm25":
        retriever: Retriever = Bm25Retriever(
            load_bm25_index(index_dir),
            candidate_multiplier=hybrid_candidate_multiplier,
            rrf_k=hybrid_rrf_k,
        )
    elif normalized_retriever in {"dense", "hybrid", "hybrid-rerank"}:
        embedding_model = SentenceTransformerDenseEmbeddingModel(
            EmbeddingModelOptions(
                model_dir=embedding_model_dir,
                requested_device=embedding_device,
                requested_dtype="auto",
                local_files_only=True,
            )
        )
        loaded_dense_index = load_dense_index(index_dir)
        dense_retriever = DenseRetriever(loaded_dense_index, embedding_model)
        if normalized_retriever == "dense":
            retriever = dense_retriever
        else:
            loaded_bm25_index = load_bm25_index(bm25_index_dir)
            source_sha256 = _hybrid_index_source_sha256(
                loaded_dense_index.manifest,
                loaded_bm25_index.manifest,
            )
            relation_graph, evidence_graph = _load_optional_relation_graphs(
                relation_graph_dir,
                expected_source_sha256=source_sha256,
            )
            hybrid_retriever = HybridRetriever(
                dense_retriever,
                Bm25Retriever(
                    loaded_bm25_index,
                    candidate_multiplier=hybrid_candidate_multiplier,
                    rrf_k=hybrid_rrf_k,
                ),
                source_records=loaded_bm25_index.records,
                relation_graph=relation_graph,
                evidence_graph=evidence_graph,
                candidate_multiplier=hybrid_candidate_multiplier,
                rrf_k=hybrid_rrf_k,
            )
            retriever = (
                _create_reranking_retriever(
                    hybrid_retriever,
                    model_dir=reranker_model_dir,
                    device=reranker_device,
                    model_dtype=reranker_model_dtype,
                    batch_size=reranker_batch_size,
                    max_length=reranker_max_length,
                    candidate_multiplier=rerank_candidate_multiplier,
                )
                if normalized_retriever == "hybrid-rerank"
                else hybrid_retriever
            )
    else:
        raise ValueError(
            "retrieverはbm25、dense、hybrid、hybrid-rerankのいずれかを指定してください。"
        )
    generation_client = OpenAiCompatibleGenerationClient(
        base_url=llm_base_url,
        model=llm_model,
        timeout_seconds=timeout_seconds,
        api_key=os.getenv("LLM_API_KEY", "EMPTY"),
        allow_remote_endpoint=allow_remote_llm,
    )
    return (
        RagAnswerService(
            retriever=retriever,
            retriever_name=normalized_retriever,
            context_builder=RagContextBuilder(
                token_counter or LocalLlmTokenCounter(llm_tokenizer_dir)
            ),
            prompt_builder=prompt_builder or RagPromptBuilder(),
            generation_client=generation_client,
            citation_validator=CitationValidator(),
            generation_model=llm_model,
            evidence_completeness_threshold=evidence_completeness_threshold,
        ),
        generation_client,
    )


def _create_reranking_retriever(
    candidate_retriever: Retriever,
    *,
    model_dir: Path,
    device: str,
    model_dtype: str,
    batch_size: int,
    max_length: int,
    candidate_multiplier: int,
) -> RerankingRetriever:
    """ローカルCross-Encoderを1回ロードして候補生成器へ接続する。"""
    model = SentenceTransformerCrossEncoderModel(
        RerankerModelOptions(
            model_dir=model_dir,
            requested_device=device,
            requested_dtype=model_dtype,
            max_length=max_length,
            local_files_only=True,
        )
    )
    return RerankingRetriever(
        candidate_retriever,
        CrossEncoderReranker(model, batch_size=batch_size),
        candidate_multiplier=candidate_multiplier,
    )


@app.command()
def evaluate_search(
    queries: Annotated[
        Path,
        typer.Option("--queries", help="検索評価用JSONLへのパス。"),
    ],
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", help="検索インデックスの保存先。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    bm25_index_dir: Annotated[
        Path,
        typer.Option("--bm25-index-dir", help="hybrid用BM25インデックス。"),
    ] = Path("artifacts") / "indexes" / "bm25",
    relation_graph_dir: Annotated[
        Path | None,
        typer.Option("--relation-graph-dir", help="hybrid用文書関係グラフ。"),
    ] = None,
    retriever: Annotated[
        str,
        typer.Option("--retriever", help="評価する検索器。bm25/dense/hybrid/hybrid-rerank。"),
    ] = "bm25",
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Dense評価で使用する埋め込みモデルディレクトリ。"),
    ] = Path("artifacts") / "models" / "embeddings" / "bge-m3",
    device: Annotated[
        str,
        typer.Option("--device", help="Dense評価の埋め込み実行デバイス。"),
    ] = "auto",
    model_dtype: Annotated[
        str,
        typer.Option("--model-dtype", help="Dense評価のモデルdtype。"),
    ] = "auto",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="検索評価結果の保存先。"),
    ] = Path("artifacts") / "search_evaluation",
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="質問ごとに取得する検索結果数。"),
    ] = 10,
    candidate_multiplier: Annotated[
        int,
        typer.Option("--candidate-multiplier", help="各チャネルで取得する候補倍率。"),
    ] = 5,
    rrf_k: Annotated[
        int,
        typer.Option("--rrf-k", help="RRFの順位緩和パラメータ。"),
    ] = 60,
    reranker_model_dir: Annotated[
        Path, typer.Option("--reranker-model-dir", help="hybrid-rerank用モデル。")
    ] = Path("artifacts") / "models" / "rerankers" / "bge-reranker-v2-m3",
    reranker_device: Annotated[str, typer.Option("--reranker-device")] = "cpu",
    reranker_model_dtype: Annotated[str, typer.Option("--reranker-model-dtype")] = "auto",
    reranker_batch_size: Annotated[int, typer.Option("--reranker-batch-size")] = (
        DEFAULT_RERANKER_BATCH_SIZE
    ),
    reranker_max_length: Annotated[int, typer.Option("--reranker-max-length")] = (
        DEFAULT_RERANKER_MAX_LENGTH
    ),
    rerank_candidate_multiplier: Annotated[
        int, typer.Option("--rerank-candidate-multiplier")
    ] = DEFAULT_RERANK_CANDIDATE_MULTIPLIER,
    preview_chars: Annotated[
        int,
        typer.Option("--preview-chars", help="レビュー用プレビュー文字数。"),
    ] = 300,
    report_results_per_query: Annotated[
        int,
        typer.Option("--report-results-per-query", help="report.mdに表示する質問ごとの結果数。"),
    ] = 5,
) -> None:
    """BM25検索を複数質問で一括評価する。"""
    try:
        _validate_evaluate_search_options(
            top_k=top_k,
            candidate_multiplier=candidate_multiplier,
            rrf_k=rrf_k,
            preview_chars=preview_chars,
            report_results_per_query=report_results_per_query,
        )
        evaluation_queries = load_search_evaluation_queries(queries)
        query_file_sha256 = calculate_query_file_sha256(queries)
        normalized_retriever = retriever.lower()
        search_retriever: Retriever
        if normalized_retriever == "bm25":
            loaded_index = load_bm25_index(index_dir)
            index_source_sha256 = _index_source_sha256(loaded_index.manifest)
            search_retriever = Bm25Retriever(
                loaded_index,
                candidate_multiplier=candidate_multiplier,
                rrf_k=rrf_k,
            )
        elif normalized_retriever == "dense":
            loaded_dense_index = load_dense_index(index_dir)
            index_source_sha256 = _dense_index_source_sha256(loaded_dense_index.manifest)
            embedding_model = SentenceTransformerDenseEmbeddingModel(
                EmbeddingModelOptions(
                    model_dir=model_dir,
                    requested_device=device,
                    requested_dtype=model_dtype,
                    local_files_only=True,
                )
            )
            search_retriever = DenseRetriever(loaded_dense_index, embedding_model)
        elif normalized_retriever in {"hybrid", "hybrid-rerank"}:
            loaded_dense_index = load_dense_index(index_dir)
            loaded_bm25_index = load_bm25_index(bm25_index_dir)
            index_source_sha256 = _hybrid_index_source_sha256(
                loaded_dense_index.manifest,
                loaded_bm25_index.manifest,
            )
            relation_graph, evidence_graph = _load_optional_relation_graphs(
                relation_graph_dir,
                expected_source_sha256=index_source_sha256,
            )
            embedding_model = SentenceTransformerDenseEmbeddingModel(
                EmbeddingModelOptions(
                    model_dir=model_dir,
                    requested_device=device,
                    requested_dtype=model_dtype,
                    local_files_only=True,
                )
            )
            hybrid_retriever = HybridRetriever(
                DenseRetriever(loaded_dense_index, embedding_model),
                Bm25Retriever(
                    loaded_bm25_index,
                    candidate_multiplier=candidate_multiplier,
                    rrf_k=rrf_k,
                ),
                source_records=loaded_bm25_index.records,
                relation_graph=relation_graph,
                evidence_graph=evidence_graph,
                candidate_multiplier=candidate_multiplier,
                rrf_k=rrf_k,
            )
            search_retriever = (
                _create_reranking_retriever(
                    hybrid_retriever,
                    model_dir=reranker_model_dir,
                    device=reranker_device,
                    model_dtype=reranker_model_dtype,
                    batch_size=reranker_batch_size,
                    max_length=reranker_max_length,
                    candidate_multiplier=rerank_candidate_multiplier,
                )
                if normalized_retriever == "hybrid-rerank"
                else hybrid_retriever
            )
        else:
            raise ValueError(
                "--retrieverはbm25、dense、hybrid、hybrid-rerankのいずれかを指定してください。"
            )

        evaluation_result = SearchEvaluationService(search_retriever).evaluate(
            evaluation_queries,
            top_k=top_k,
            index_source_sha256=index_source_sha256,
            query_file_sha256=query_file_sha256,
            candidate_multiplier=candidate_multiplier,
            rrf_k=rrf_k,
            preview_chars=preview_chars,
            report_results_per_query=report_results_per_query,
            retriever_name=normalized_retriever,
        )
        save_search_evaluation_result(evaluation_result, output_dir)
    except (
        RetrievalIndexError,
        DenseIndexError,
        RerankingError,
        SearchEvaluationInputError,
        SearchInputError,
        ValueError,
        FileNotFoundError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    summary = evaluation_result.summary
    typer.echo("検索評価を完了しました")
    typer.echo("")
    typer.echo(f"質問数: {summary.total_queries}")
    typer.echo(f"自動評価対象: {summary.auto_evaluated_queries}")
    typer.echo(f"目視確認対象: {summary.manual_review_queries}")
    typer.echo("")
    typer.echo(
        f"Hit@1: {summary.hit_at_1_count}/{summary.auto_evaluated_queries} "
        f"({summary.hit_at_1_rate:.2%})"
    )
    typer.echo(
        f"Hit@3: {summary.hit_at_3_count}/{summary.auto_evaluated_queries} "
        f"({summary.hit_at_3_rate:.2%})"
    )
    typer.echo(
        f"Hit@5: {summary.hit_at_5_count}/{summary.auto_evaluated_queries} "
        f"({summary.hit_at_5_rate:.2%})"
    )
    typer.echo(
        f"Hit@10: {summary.hit_at_10_count}/{summary.auto_evaluated_queries} "
        f"({summary.hit_at_10_rate:.2%})"
    )
    typer.echo(f"MRR: {summary.mean_reciprocal_rank:.4f}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  summary.json")
    typer.echo("  query_results.jsonl")
    typer.echo("  review.csv")
    typer.echo("  report.md")


def _validate_evaluate_search_options(
    *,
    top_k: int,
    candidate_multiplier: int,
    rrf_k: int,
    preview_chars: int,
    report_results_per_query: int,
) -> None:
    """検索評価CLIの数値オプションを検証する。"""
    if top_k <= 0:
        raise ValueError("top_kは1以上である必要があります。")
    if candidate_multiplier <= 0:
        raise ValueError("candidate_multiplierは1以上である必要があります。")
    if rrf_k <= 0:
        raise ValueError("rrf_kは1以上である必要があります。")
    if preview_chars < 0:
        raise ValueError("preview_charsは0以上である必要があります。")
    if report_results_per_query < 0:
        raise ValueError("report_results_per_queryは0以上である必要があります。")
    if report_results_per_query > top_k:
        raise ValueError("report_results_per_queryはtop_k以下である必要があります。")


def _index_source_sha256(manifest: Mapping[str, object]) -> str:
    """BM25 manifestから入力chunks.jsonlのSHA-256を取得する。"""
    value = manifest.get("source_sha256")
    if not isinstance(value, str):
        raise ValueError("manifest.source_sha256が文字列ではありません。")
    return value


def _dense_index_source_sha256(manifest: Mapping[str, object]) -> str:
    """Dense manifestから入力chunks.jsonlのSHA-256を取得する。"""
    source = manifest.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("manifest.sourceがオブジェクトではありません。")
    value = source.get("chunks_sha256")
    if not isinstance(value, str):
        raise ValueError("manifest.source.chunks_sha256が文字列ではありません。")
    return value


def _load_optional_relation_graphs(
    relation_graph_dir: Path | None,
    *,
    expected_source_sha256: str,
) -> tuple[DocumentRelationGraph | None, EvidenceGraph | None]:
    """旧成果物との互換性を保ち、存在する場合だけ型付きグラフを追加読込する。"""
    if relation_graph_dir is None:
        return None, None
    relation_graph = load_document_relation_graph(
        relation_graph_dir,
        expected_source_sha256=expected_source_sha256,
    )
    evidence_dir = relation_graph_dir / "evidence"
    evidence_graph = (
        load_evidence_graph(
            evidence_dir,
            expected_source_sha256=expected_source_sha256,
        )
        if evidence_dir.is_dir()
        else None
    )
    return relation_graph, evidence_graph


def _hybrid_index_source_sha256(
    dense_manifest: Mapping[str, object],
    bm25_manifest: Mapping[str, object],
) -> str:
    """DenseとBM25が同一chunksから構築されていることを確認する。"""
    dense_sha256 = _dense_index_source_sha256(dense_manifest)
    bm25_sha256 = _index_source_sha256(bm25_manifest)
    if dense_sha256 != bm25_sha256:
        raise ValueError(
            "Dense indexとBM25 indexの入力chunks SHA-256が一致しません: "
            f"dense={dense_sha256} bm25={bm25_sha256}"
        )
    return dense_sha256


def _load_embedding_model_manifest(model_dir: Path) -> dict[str, object]:
    """モデル準備時のmanifestを読み、通常処理ではHugging Faceへ問い合わせない。"""
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"埋め込みモデルmanifestが存在しません: {manifest_path}")
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("埋め込みモデルmanifestはJSONオブジェクトである必要があります。")
    return value


@app.command("compare-retrievers")
def compare_retrievers(
    baseline: Annotated[
        Path,
        typer.Option("--baseline", help="BM25などbaseline評価結果ディレクトリ。"),
    ],
    candidate: Annotated[
        Path,
        typer.Option("--candidate", help="Denseなどcandidate評価結果ディレクトリ。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="比較結果の保存先ディレクトリ。"),
    ] = Path("artifacts") / "retriever_comparison",
) -> None:
    """2つの検索評価結果をquery単位で比較する。"""
    try:
        comparison = compare_retriever_evaluations(
            baseline_dir=baseline,
            candidate_dir=candidate,
        )
        save_retriever_comparison(comparison, output_dir)
    except RetrieverComparisonInputError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    summary = comparison.summary
    typer.echo("検索評価比較を完了しました")
    typer.echo(f"比較質問数: {summary.compared_queries}")
    typer.echo(f"Top1一致: {summary.top1_same_count}/{summary.compared_queries}")
    typer.echo(f"Top5 overlap平均: {summary.mean_top5_overlap_count:.2f}")
    typer.echo(f"Top5 Jaccard平均: {summary.mean_top5_jaccard:.4f}")
    typer.echo("出力:")
    typer.echo("  summary.json")
    typer.echo("  query_diff.jsonl")
    typer.echo("  report.md")


@app.command()
def diagnose_documents(
    source: Annotated[
        Path,
        typer.Option("--source", help="診断対象の共有ドライブルートディレクトリ。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="文書診断成果物の保存先。"),
    ] = Path("artifacts") / "document_diagnostics",
    formats: Annotated[
        str,
        typer.Option("--formats", help="診断対象形式のカンマ区切り指定。"),
    ] = "pdf",
    sample_pages: Annotated[
        int,
        typer.Option("--sample-pages", help="pypdfでテキスト抽出を試す最大ページ数。"),
    ] = 3,
    try_docling: Annotated[
        bool,
        typer.Option("--try-docling", help="PDF診断時にDocling default_localを試行する。"),
    ] = False,
    diagnose_ocr: Annotated[
        bool,
        typer.Option("--diagnose-ocr/--no-diagnose-ocr", help="Tesseract OCR環境を診断する。"),
    ] = True,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存の診断出力を置き換える。"),
    ] = False,
) -> None:
    """文書入力とローカル変換環境を診断する。"""
    try:
        parsed_formats = parse_diagnostic_formats(formats)
        diagnostic_report = DocumentDiagnosticService(
            docling_adapter_factory=create_docling_conversion_adapter,
        ).diagnose(
            source,
            formats=parsed_formats,
            sample_pages=sample_pages,
            try_docling=try_docling,
            diagnose_ocr=diagnose_ocr,
        )
        save_document_diagnostic_report(diagnostic_report, output_dir, overwrite=overwrite)
    except (
        DoclingConfigurationError,
        DocumentDiagnosticInputError,
        DocumentDiagnosticOutputError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    summary = diagnostic_report.summary
    typer.echo("文書入力・環境診断を完了しました")
    typer.echo("")
    typer.echo(f"探索ルート: {source.resolve()}")
    typer.echo(f"PDF候補数: {summary.candidate_files}")
    typer.echo(f"PDF診断数: {summary.diagnosed_files}")
    typer.echo(f"Office一時ファイル除外数: {summary.ignored_files}")
    typer.echo(f"pypdf読取可能: {summary.pypdf_readable}")
    typer.echo(f"pypdf読取不可: {summary.pypdf_unreadable}")
    typer.echo(f"Docling試行: {summary.docling_attempted}")
    typer.echo(f"Docling成功: {summary.docling_success}")
    typer.echo(f"Docling失敗: {summary.docling_failed}")
    typer.echo(f"OCR診断: {summary.ocr_diagnosis or '未実行'}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  manifest.json")
    typer.echo("  pdf_results.jsonl")
    typer.echo("  ocr_environment.json")
    typer.echo("  ignored.jsonl")
    typer.echo("  summary.json")
    typer.echo("  report.md")


@app.command()
def docling_poc(
    source: Annotated[
        Path,
        typer.Option("--source", help="共有ドライブのルートディレクトリ。"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Docling PoC成果物の保存先。"),
    ] = Path("artifacts") / "docling_poc",
    formats: Annotated[
        str,
        typer.Option("--formats", help="対象形式のカンマ区切り指定。"),
    ] = "docx,pptx,pdf,xlsx,png",
    samples_per_format: Annotated[
        int,
        typer.Option("--samples-per-format", help="形式ごとの代表サンプル数。"),
    ] = 5,
    profiles: Annotated[
        str,
        typer.Option("--profiles", help="変換profileのカンマ区切り指定。"),
    ] = "default_local,japanese_ocr",
    timeout_seconds: Annotated[
        int,
        typer.Option("--timeout-seconds", help="Doclingの文書タイムアウト秒数。"),
    ] = 180,
    preview_chars: Annotated[
        int,
        typer.Option("--preview-chars", help="レビュー用プレビュー文字数。"),
    ] = 300,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="既存PoC出力を置き換える。"),
    ] = False,
) -> None:
    """未対応形式に対するDocling適用可否を形式別に評価する。"""
    try:
        parsed_formats = parse_formats(formats)
        parsed_profiles = parse_profiles(profiles)
        adapter = create_docling_conversion_adapter()
        poc_run = DoclingPocService(adapter).run_from_root(
            source,
            formats=parsed_formats,
            samples_per_format=samples_per_format,
            profiles=parsed_profiles,
            timeout_seconds=timeout_seconds,
            preview_chars=preview_chars,
        )
        save_docling_poc_run(poc_run, output_dir, overwrite=overwrite)
    except (
        DoclingConfigurationError,
        DoclingPocInputError,
        DoclingPocOutputError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error

    summary = poc_run.summary
    typer.echo("Docling形式別PoCを完了しました")
    typer.echo("")
    typer.echo("候補ファイル:")
    for suffix, count in summary.candidate_counts_by_suffix.items():
        typer.echo(f"  {suffix.upper().lstrip('.')}: {count}")
    typer.echo("")
    typer.echo("選択ファイル:")
    for suffix, count in summary.selected_counts_by_suffix.items():
        typer.echo(f"  {suffix.upper().lstrip('.')}: {count}")
    typer.echo("")
    typer.echo(f"変換実行数: {summary.executed_conversions}")
    typer.echo(f"成功: {summary.status_counts.get('success', 0)}")
    typer.echo(f"部分成功: {summary.status_counts.get('partial_success', 0)}")
    typer.echo(f"失敗: {summary.status_counts.get('failed', 0)}")
    typer.echo(f"タイムアウト: {summary.status_counts.get('timeout', 0)}")
    typer.echo(f"スキップ: {summary.status_counts.get('skipped', 0)}")
    typer.echo("")
    typer.echo("出力:")
    typer.echo("  manifest.json")
    typer.echo("  selection.jsonl")
    typer.echo("  results.jsonl")
    typer.echo("  errors.jsonl")
    typer.echo("  summary.json")
    typer.echo("  review.csv")
    typer.echo("  report.md")
    typer.echo("  converted/")


def create_docling_conversion_adapter() -> DoclingConversionAdapter:
    """CLIから使うDoclingアダプターを作成する。"""
    return DoclingConversionAdapter()
