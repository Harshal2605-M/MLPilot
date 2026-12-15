from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ComparisonMetric(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    metric_name: str
    metric_value: float
    metric_scope: str
    metric_details: dict | None


class ComparisonModel(BaseModel):
    run_id: UUID
    plan_id: UUID
    model_name: str
    model_key: str
    run_status: str
    run_type: str
    training_scope: str
    metrics: list[ComparisonMetric]
    failure_information: dict | None
    rank_position: int | None


class ComparisonCandidate(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    run_id: UUID
    rank_position: int
    metric_snapshot: dict
    llm_explanation: str | None


class ComparisonRecommendation(BaseModel):
    recommendation_id: UUID
    plan_id: UUID
    status: str
    recommended_run_id: UUID | None
    reasoning_summary: str | None
    created_at: datetime
    candidates: list[ComparisonCandidate]


class ComparisonExperiment(BaseModel):
    experiment_id: UUID
    name: str | None
    task_type: str
    target_column: str


class ExperimentComparisonResponse(BaseModel):
    experiment: ComparisonExperiment
    comparison_status: str
    models: list[ComparisonModel]
    recommendation: ComparisonRecommendation | None
    generated_at: datetime
