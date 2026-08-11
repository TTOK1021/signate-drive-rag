"""コンペ提出回答をvalid正解で評価する。"""

from signate_drive_rag.answer_evaluation.chunk_diagnostics import (
    ChunkDiagnosticResult,
    ChunkDiagnosticService,
    ChunkDiagnosticSummary,
    NeighborChunkDiagnostic,
    QuestionChunkDiagnostic,
    SelectedChunkDiagnostic,
)
from signate_drive_rag.answer_evaluation.coverage_models import (
    CorpusCoverageHit,
    CorpusCoverageItem,
    CorpusCoverageResult,
    CorpusCoverageSummary,
    CoverageStatus,
)
from signate_drive_rag.answer_evaluation.coverage_serializer import (
    save_corpus_coverage_result,
)
from signate_drive_rag.answer_evaluation.coverage_service import CorpusCoverageService
from signate_drive_rag.answer_evaluation.generalization_models import (
    CompletenessThresholdPoint,
    EvaluationSlice,
    GeneralizationEvaluationItem,
    GeneralizationEvaluationResult,
    GeneralizationEvaluationSummary,
    OrganizationHoldoutFold,
)
from signate_drive_rag.answer_evaluation.generalization_service import (
    GeneralizationEvaluationService,
)
from signate_drive_rag.answer_evaluation.loader import (
    AnswerEvaluationInputError,
    calculate_evaluation_file_sha256,
    load_prediction_answers,
    load_reference_answers,
    load_submission_audits,
)
from signate_drive_rag.answer_evaluation.matcher import (
    compare_answers,
    is_missing_answer,
    normalize_answer,
    proxy_scores,
    question_tags,
    reference_coverage,
)
from signate_drive_rag.answer_evaluation.models import (
    AnswerEvaluationItem,
    AnswerEvaluationResult,
    AnswerEvaluationSummary,
    AnswerMatch,
    AuditContext,
    ConversionOutcome,
    PredictionAnswer,
    ReferenceAnswer,
    RiskCoveragePoint,
    SubmissionAudit,
)
from signate_drive_rag.answer_evaluation.serializer import save_answer_evaluation
from signate_drive_rag.answer_evaluation.service import AnswerEvaluationService

__all__ = [
    "AnswerEvaluationInputError",
    "AnswerEvaluationItem",
    "AnswerEvaluationResult",
    "AnswerEvaluationService",
    "AnswerEvaluationSummary",
    "AnswerMatch",
    "AuditContext",
    "ChunkDiagnosticResult",
    "ChunkDiagnosticService",
    "ChunkDiagnosticSummary",
    "CompletenessThresholdPoint",
    "ConversionOutcome",
    "CorpusCoverageHit",
    "CorpusCoverageItem",
    "CorpusCoverageResult",
    "CorpusCoverageService",
    "CorpusCoverageSummary",
    "CoverageStatus",
    "EvaluationSlice",
    "GeneralizationEvaluationItem",
    "GeneralizationEvaluationResult",
    "GeneralizationEvaluationService",
    "GeneralizationEvaluationSummary",
    "NeighborChunkDiagnostic",
    "OrganizationHoldoutFold",
    "PredictionAnswer",
    "QuestionChunkDiagnostic",
    "ReferenceAnswer",
    "RiskCoveragePoint",
    "SelectedChunkDiagnostic",
    "SubmissionAudit",
    "calculate_evaluation_file_sha256",
    "compare_answers",
    "is_missing_answer",
    "load_prediction_answers",
    "load_reference_answers",
    "load_submission_audits",
    "normalize_answer",
    "proxy_scores",
    "question_tags",
    "reference_coverage",
    "save_answer_evaluation",
    "save_corpus_coverage_result",
]
