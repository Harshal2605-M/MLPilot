from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.advisor_input import (
    AdvisorCandidateEvidence,
    AdvisorEvidenceInput,
    AdvisorMetricEvidence,
)
from app.schemas.advisor_response import (
    AdvisorResponse,
    CandidateAnalysis,
    EvidenceObservation,
)
from app.services import recommendation_service
from app.services.advisor_evidence_service import validate_advisor_response


def _evidence():
    experiment_id, plan_id, run_id, metric_id = (uuid4() for _ in range(4))
    metric = AdvisorMetricEvidence(
        metric_id=metric_id,
        metric_name="accuracy",
        metric_value=0.9,
        metric_scope="test",
        metric_details=None,
    )
    reference = f"{metric_id}#/metric_value"
    candidate = AdvisorCandidateEvidence(
        run_id=run_id,
        model_id="Logistic Regression",
        model_name="Logistic Regression",
        experiment_id=experiment_id,
        plan_id=plan_id,
        status="completed",
        rank_position=1,
        primary_metric_name="accuracy",
        primary_metric_value=0.9,
        evaluation_metrics=[metric],
        evidence_references=[reference],
    )
    evidence = AdvisorEvidenceInput(
        experiment_id=experiment_id,
        plan_id=plan_id,
        plan_version=1,
        task_type="classification",
        target_column="outcome",
        business_use_case="Predict the outcome",
        prediction_objective="Predict the outcome",
        approved_candidate_models=["Logistic Regression"],
        primary_metric="accuracy",
        primary_metric_direction="maximize",
        dataset_profile={"dataset_overview": {"rows": 20}},
        candidates=[candidate],
    )
    return evidence, reference, run_id


def test_response_requires_recommendation_and_exact_candidate_analysis():
    evidence, reference, run_id = _evidence()
    response = AdvisorResponse(
        output_schema_version=1,
        recommended_run_id=run_id,
        executive_summary=EvidenceObservation(
            statement="The candidate fits the stated objective.",
            evidence_references=[reference],
        ),
        candidate_analyses=[
            CandidateAnalysis(
                run_id=run_id,
                strengths=[EvidenceObservation(
                    statement="Accuracy is 0.9 on the test data.",
                    evidence_references=[reference],
                )],
                weaknesses=[],
                hypotheses=[],
            )
        ],
        recommendation_rationale=[EvidenceObservation(
            statement="The measured accuracy is 0.9.",
            evidence_references=[reference],
        )],
        limitations=["Only one eligible candidate was available."],
    )

    validate_advisor_response(evidence, response)


def test_response_rejects_invented_numeric_claim():
    evidence, reference, run_id = _evidence()
    response = AdvisorResponse(
        output_schema_version=1,
        recommended_run_id=run_id,
        executive_summary=EvidenceObservation(
            statement="The candidate fits the stated objective.",
            evidence_references=[reference],
        ),
        candidate_analyses=[CandidateAnalysis(
            run_id=run_id,
            strengths=[EvidenceObservation(
                statement="The accuracy is 0.95.",
                evidence_references=[reference],
            )],
            weaknesses=[],
            hypotheses=[],
        )],
        recommendation_rationale=[EvidenceObservation(
            statement="The measured accuracy is strong.",
            evidence_references=[reference],
        )],
        limitations=["Only one eligible candidate was available."],
    )

    with pytest.raises(ValueError, match="numeric claim"):
        validate_advisor_response(evidence, response)


def test_response_rejects_unknown_run_and_evidence_reference():
    evidence, reference, run_id = _evidence()
    invalid = AdvisorResponse(
        output_schema_version=1,
        recommended_run_id=uuid4(),
        executive_summary=EvidenceObservation(
            statement="The candidate fits the stated objective.",
            evidence_references=[reference],
        ),
        candidate_analyses=[CandidateAnalysis(
            run_id=run_id,
            strengths=[EvidenceObservation(
                statement="The candidate has a measured strength.",
                evidence_references=["unknown#/metric_value"],
            )],
            weaknesses=[],
            hypotheses=[],
        )],
        recommendation_rationale=[EvidenceObservation(
            statement="The candidate fits the objective.",
            evidence_references=[reference],
        )],
        limitations=["The evidence is limited."],
    )

    with pytest.raises(ValueError, match="outside the eligible top three"):
        validate_advisor_response(evidence, invalid)

    valid_id_invalid_ref = invalid.model_copy(update={"recommended_run_id": run_id})
    with pytest.raises(ValueError, match="unresolved evidence"):
        validate_advisor_response(evidence, valid_id_invalid_ref)


def test_input_rejects_unordered_or_unapproved_candidates():
    evidence, _, _ = _evidence()
    candidate = evidence.candidates[0].model_dump()
    candidate["rank_position"] = 2
    with pytest.raises(ValidationError, match="contiguous and ordered"):
        AdvisorEvidenceInput.model_validate({
            **evidence.model_dump(), "candidates": [candidate]
        })

    candidate = evidence.candidates[0].model_dump()
    candidate["model_id"] = "Unknown"
    with pytest.raises(ValidationError, match="approved model list"):
        AdvisorEvidenceInput.model_validate({
            **evidence.model_dump(),
            "candidates": [candidate],
        })


def test_recommendation_identity_changes_with_evidence_and_versions(monkeypatch):
    evidence, _, _ = _evidence()
    initial_id, _ = recommendation_service.recommendation_identity(evidence)
    changed_evidence = evidence.model_copy(update={
        "dataset_profile": {"dataset_overview": {"rows": 21}}
    })
    assert recommendation_service.recommendation_identity(changed_evidence)[0] != initial_id

    monkeypatch.setattr(recommendation_service, "PROMPT_VERSION", "m5.8.4-next")
    assert recommendation_service.recommendation_identity(evidence)[0] != initial_id
