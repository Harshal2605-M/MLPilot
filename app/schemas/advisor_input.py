from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AdvisorMetricEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_id: UUID
    metric_name: str = Field(min_length=1, max_length=60)
    metric_value: float = Field(allow_inf_nan=False)
    metric_scope: Literal["test"]
    metric_details: dict[str, Any] | None = None


class AdvisorCandidateEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: UUID
    model_id: str = Field(min_length=1, max_length=120)
    model_name: str = Field(min_length=1, max_length=120)
    experiment_id: UUID
    plan_id: UUID
    status: Literal["completed"]
    rank_position: int = Field(ge=1, le=3)
    primary_metric_name: str
    primary_metric_value: float = Field(allow_inf_nan=False)
    secondary_metric_name: str | None = None
    secondary_metric_value: float | None = Field(default=None, allow_inf_nan=False)
    evaluation_metrics: list[AdvisorMetricEvidence] = Field(min_length=1)
    evidence_references: list[str] = Field(min_length=1)


class AdvisorEvidenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    experiment_id: UUID
    plan_id: UUID
    plan_version: int = Field(ge=1)
    task_type: Literal["classification", "regression"]
    target_column: str = Field(min_length=1, max_length=255)
    business_use_case: str | None = Field(default=None, max_length=4000)
    prediction_objective: str | None = Field(default=None, max_length=4000)
    approved_candidate_models: list[str] = Field(min_length=1)
    primary_metric: str = Field(min_length=1)
    secondary_metric: str | None = None
    primary_metric_direction: Literal["maximize", "minimize"]
    secondary_metric_direction: Literal["maximize", "minimize"] | None = None
    dataset_profile: dict[str, Any]
    candidates: list[AdvisorCandidateEvidence] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def validate_candidate_order(self):
        run_ids = [candidate.run_id for candidate in self.candidates]
        ranks = [candidate.rank_position for candidate in self.candidates]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("Candidate run IDs must be unique.")
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError("Candidate ranks must be contiguous and ordered.")
        if any(candidate.experiment_id != self.experiment_id for candidate in self.candidates):
            raise ValueError("Candidate experiment IDs must match the evidence experiment.")
        if any(candidate.plan_id != self.plan_id for candidate in self.candidates):
            raise ValueError("Candidate plan IDs must match the evidence plan.")
        if any(candidate.model_id not in self.approved_candidate_models for candidate in self.candidates):
            raise ValueError("Candidates must belong to the approved model list.")
        return self

    def reference_set(self) -> set[str]:
        return {
            reference
            for candidate in self.candidates
            for reference in candidate.evidence_references
        }
