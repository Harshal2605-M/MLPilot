from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class ArtifactStatusResponse(BaseModel):
    experiment_id: UUID
    status: str
    artifact_id: UUID | None = None
    final_run_id: UUID | None = None
    selection_id: UUID | None = None
    artifact_type: str | None = None
    file_name: str | None = None
    file_format: str | None = None
    size_bytes: int | None = None
    checksum_sha256: str | None = None
    created_at: datetime | None = None
    error: str | None = None
