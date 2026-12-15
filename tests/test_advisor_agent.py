from uuid import uuid4

from app.agent import experiment_advisor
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


def test_classification_prompt_is_task_aware_and_uses_structured_output(monkeypatch):
    experiment_id, plan_id, run_id, metric_id = (uuid4() for _ in range(4))
    evidence = AdvisorEvidenceInput(
        experiment_id=experiment_id,
        plan_id=plan_id,
        plan_version=1,
        task_type="classification",
        target_column="label",
        business_use_case="Identify a positive case",
        prediction_objective="Identify a positive case",
        approved_candidate_models=["Logistic Regression"],
        primary_metric="recall",
        primary_metric_direction="maximize",
        dataset_profile={"warnings": []},
        candidates=[AdvisorCandidateEvidence(
            run_id=run_id,
            model_id="Logistic Regression",
            model_name="Logistic Regression",
            experiment_id=experiment_id,
            plan_id=plan_id,
            status="completed",
            rank_position=1,
            primary_metric_name="recall_weighted",
            primary_metric_value=0.8,
            evaluation_metrics=[AdvisorMetricEvidence(
                metric_id=metric_id,
                metric_name="recall_weighted",
                metric_value=0.8,
                metric_scope="test",
            )],
            evidence_references=[f"{metric_id}#/metric_value"],
        )],
    )
    response = AdvisorResponse(
        output_schema_version=1,
        recommended_run_id=run_id,
        executive_summary=EvidenceObservation(
            statement="Recommendation based on supplied results.",
            evidence_references=[f"{metric_id}#/metric_value"],
        ),
        candidate_analyses=[CandidateAnalysis(
            run_id=run_id, strengths=[], weaknesses=[], hypotheses=[]
        )],
        recommendation_rationale=[EvidenceObservation(
            statement="The candidate meets the stated objective.",
            evidence_references=[f"{metric_id}#/metric_value"],
        )],
        limitations=["Insufficient candidates."],
    )
    calls = {}

    class FakeLLM:
        def with_structured_output(self, schema, method):
            calls["schema"] = schema
            calls["method"] = method
            return self

        def invoke(self, prompt):
            calls["prompt"] = prompt
            return response

    monkeypatch.setattr(experiment_advisor, "get_llm", lambda: FakeLLM())
    result = experiment_advisor.advise_experiment(evidence)

    assert result is response
    assert calls["schema"] is AdvisorResponse
    assert calls["method"] == "json_mode"
    assert "weighted versus macro" in calls["prompt"]
    assert "change, or describe a new rank" in calls["prompt"]
