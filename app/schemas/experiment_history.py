from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ExperimentHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    experiment_id: UUID
    name: str | None
    dataset_filename: str | None
    target_column: str
    task_type: str
    status: str
    approval_status: str
    execution_status: str
    current_plan_version: int | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class ExperimentHistoryResponse(BaseModel):
    items: list[ExperimentHistoryItem]
    total: int
    limit: int
    offset: int


class ExperimentPlanHistoryItem(BaseModel):
    plan_id: UUID
    experiment_id: UUID
    version: int
    plan_data: dict
    created_by: str
    source_plan_id: UUID | None
    created_at: datetime


class ExperimentPlanHistoryResponse(BaseModel):
    experiment_id: UUID
    current_plan_version: int | None
    items: list[ExperimentPlanHistoryItem]
