import pytest
from pydantic import ValidationError

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse


def test_valid_clarification_response():

    response = PlannerResponse(
        status="needs_clarification",
        clarification_question="What is the main objective of your classification model?",
        plan=None
    )

    assert response.status == "needs_clarification"
    assert response.clarification_question is not None
    assert response.plan is None


def test_valid_generated_plan_response():

    plan = ExperimentPlan(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="recall",
        secondary_metric="precision",
        reasoning="Recall is important for identifying fraudulent transactions."
    )

    response = PlannerResponse(
        status="plan_generated",
        clarification_question=None,
        plan=plan
    )

    assert response.status == "plan_generated"
    assert response.plan.primary_metric == "recall"
    assert response.plan.candidate_models == ["Logistic Regression"]
    assert response.clarification_question is None


def test_clarification_without_question():

    with pytest.raises(ValidationError):
        PlannerResponse(
            status="needs_clarification",
            clarification_question=None,
            plan=None
        )


def test_generated_plan_without_plan():

    with pytest.raises(ValidationError):
        PlannerResponse(
            status="plan_generated",
            clarification_question=None,
            plan=None
        )


def test_generated_plan_without_candidate_models():
    plan = ExperimentPlan(
        task_type="classification",
        primary_metric="recall",
        reasoning="Recall prioritizes detecting the positive class.",
    )
    with pytest.raises(ValidationError, match="candidate models"):
        PlannerResponse(status="plan_generated", plan=plan)
