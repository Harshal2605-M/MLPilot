from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class EvidenceObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=8, max_length=1200)
    evidence_references: list[str] = Field(min_length=1, max_length=12)


class AdvisorHypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["hypothesis"]
    statement: str = Field(min_length=8, max_length=1200)
    evidence_references: list[str] = Field(default_factory=list, max_length=12)


class CandidateAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: UUID
    strengths: list[EvidenceObservation] = Field(max_length=8)
    weaknesses: list[EvidenceObservation] = Field(max_length=8)
    hypotheses: list[AdvisorHypothesis] = Field(max_length=8)


class AdvisorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_schema_version: Literal[1]
    recommended_run_id: UUID
    executive_summary: EvidenceObservation
    candidate_analyses: list[CandidateAnalysis] = Field(min_length=1, max_length=3)
    recommendation_rationale: list[EvidenceObservation] = Field(min_length=1, max_length=8)
    limitations: list[str] = Field(min_length=1, max_length=8)
