from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ModelRunHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    run_id: UUID
    experiment_id: UUID
    plan_id: UUID
    parent_run_id: UUID | None
    run_type: str
    training_scope: str
    model_name: str
    model_key: str
    status: str
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    error_code: str | None
    error_message: str | None


class ModelRunHistoryResponse(BaseModel):
    items: list[ModelRunHistoryItem]
    total: int
    limit: int
    offset: int
