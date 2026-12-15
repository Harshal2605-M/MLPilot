from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class RecommendationHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    recommendation_id: UUID
    experiment_id: UUID
    plan_id: UUID
    status: str
    provider: str
    llm_model: str
    recommended_run_id: UUID | None
    reasoning_summary: str | None
    created_at: datetime
    completed_at: datetime | None


class RecommendationHistoryResponse(BaseModel):
    items: list[RecommendationHistoryItem]
    total: int
    limit: int
    offset: int


class RecommendationCandidateItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    candidate_id: UUID
    run_id: UUID
    rank_position: int
    metric_snapshot: dict
    llm_explanation: str | None
    created_at: datetime


class RecommendedModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    run_id: UUID
    model_name: str
    model_key: str
    status: str


class RecommendationDetailResponse(RecommendationHistoryItem):
    recommended_model: RecommendedModel | None
    response_payload: dict | None
    candidates: list[RecommendationCandidateItem]
    prompt_version: str
    output_schema_version: int
    evidence_snapshot: dict | None = None
    advisor_error: str | None = None


class SelectionRequest(BaseModel):
    selected_run_id: UUID
    recommendation_id: UUID | None = None
    selection_source: Literal["user", "manual"]
    selection_note: str | None = Field(default=None, max_length=2000)


class SelectionItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    selection_id: UUID
    experiment_id: UUID
    recommendation_id: UUID | None
    selected_run_id: UUID
    selection_source: str
    selection_note: str | None
    selected_at: datetime
    is_current: bool


class SelectionHistoryResponse(BaseModel):
    items: list[SelectionItem]
    total: int
    limit: int
    offset: int
