from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.schemas.model_comparison import ComparisonModel
from app.schemas.recommendation_api import (
    RecommendationCandidateItem,
    RecommendedModel,
    SelectionItem,
)


class DashboardExperiment(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    experiment_id: UUID
    name: str | None
    dataset_filename: str | None
    target_column: str
    task_type: str
    use_case: str | None
    status: str
    approval_status: str
    execution_status: str
    current_plan_version: int | None
    created_at: datetime
    completed_at: datetime | None


class DashboardDataset(BaseModel):
    rows: int | None = None
    columns: int | None = None
    numerical_columns: list[str] | None = None
    categorical_columns: list[str] | None = None
    numerical_features: dict | None = None
    categorical_features: dict | None = None
    missing_values: dict | None = None
    missing_target_values: int | None = None


class DashboardPlan(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    plan_id: UUID
    version: int
    plan_data: dict
    created_by: str
    source_plan_id: UUID | None
    created_at: datetime


class DashboardFinalRun(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    run_id: UUID
    status: str
    model_name: str
    model_key: str
    started_at: datetime | None
    completed_at: datetime | None
    error_code: str | None
    error_message: str | None


class DashboardExecutionOverview(BaseModel):
    total_candidate_runs: int
    successful_runs: int
    failed_runs: int
    running_runs: int
    pending_runs: int
    status_counts: dict[str, int]


class DashboardArtifact(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    artifact_id: UUID
    final_run_id: UUID
    selection_id: UUID
    artifact_type: str
    file_name: str | None
    file_format: str
    size_bytes: int | None
    checksum_sha256: str
    status: str
    created_at: datetime


class DashboardRecommendation(BaseModel):
    recommendation_id: UUID
    status: str
    recommended_run_id: UUID | None
    recommended_model: RecommendedModel | None
    reasoning_summary: str | None
    candidates: list[RecommendationCandidateItem]


class ExperimentDashboardResponse(BaseModel):
    experiment: DashboardExperiment
    dataset: DashboardDataset | None
    plan_approval_status: str | None
    plan_history: list[DashboardPlan]
    execution_overview: DashboardExecutionOverview
    final_retraining_run: DashboardFinalRun | None
    model_performance: list[ComparisonModel]
    recommendation: DashboardRecommendation | None
    current_selection: SelectionItem | None
    selection_history: list[SelectionItem]
    artifacts: list[DashboardArtifact]
    generated_at: datetime
